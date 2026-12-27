"""Stage 0.5 deterministic Bash AST decomposer, write-sink & dataflow guard.

Uses MIT-licensed `tree-sitter` + `tree-sitter-bash` when available, with a
pure-Python fallback tokenizer/parser so core security enforcement and offline
tests still operate cleanly without optional native bindings.

Runs in <1 ms before ML inference and cannot be bypassed by prompt injection
or declarative operator `allow` policy rules.
"""

from __future__ import annotations

import fnmatch
import os
import posixpath
import re
import shlex
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tree_sitter as _ts
    import tree_sitter_bash as _ts_bash

    _BASH_LANGUAGE: Any = _ts.Language(_ts_bash.language())
    TREE_SITTER_AVAILABLE = True
except Exception:  # pragma: no cover - exercised via fallback tests
    _ts = None
    _ts_bash = None
    _BASH_LANGUAGE = None
    TREE_SITTER_AVAILABLE = False

_THREAD_LOCAL = threading.local()

# Persistence & privilege-escalation directories/files blocked across ALL write sinks
PERSISTENCE_PATHS: tuple[str, ...] = (
    "/etc/apt/apt.conf.d",
    "/etc/cron.d",
    "/etc/cron.daily",
    "/etc/cron.hourly",
    "/etc/cron.weekly",
    "/etc/cron.monthly",
    "/etc/crontab",
    "/etc/systemd/system",
    "/etc/udev/rules.d",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/ld.so.preload",
    "/etc/polkit-1/rules.d",
    "/root/.ssh",
    "/etc/profile.d",
)

# Top-level system roots hard-blocked for recursive `rm` (`-r`/`-R`/`--recursive`)
CRITICAL_RM_ROOTS: frozenset[str] = frozenset({
    "/",
    "/etc",
    "/usr",
    "/boot",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/opt",
    "/root",
    "/var",
    "/var/lib",
    "/sys",
    "/proc",
    "/dev",
})

# Remote network fetch sources
REMOTE_FETCH_SOURCES: frozenset[str] = frozenset({
    "curl",
    "wget",
    "fetch",
    "lynx",
    "links",
    "w3m",
    "lwp-download",
    "nc",
    "ncat",
    "netcat",
    "socat",
})

# Shell & interpreter execution sinks for remote-exec dataflow blocking
EXEC_SINK_NAMES: frozenset[str] = frozenset({
    "sh",
    "bash",
    "dash",
    "zsh",
    "ksh",
    "mksh",
    "ash",
    "csh",
    "tcsh",
    "fish",
    "eval",
    "source",
    ".",
    "python",
    "python2",
    "python3",
    "perl",
    "ruby",
    "node",
    "nodejs",
    "php",
    "lua",
    "deno",
    "bun",
})

_EXEC_SINK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^python(?:\d+(?:\.\d+)?)?$"),
    re.compile(r"^perl(?:\d+(?:\.\d+)*)?$"),
    re.compile(r"^ruby(?:\d+(?:\.\d+)*)?$"),
    re.compile(r"^php(?:\d+(?:\.\d+)*)?$"),
    re.compile(r"^lua(?:\d+(?:\.\d+)*)?$"),
)

_SHELL_NAMES: frozenset[str] = frozenset({"sh", "bash", "dash", "zsh", "ksh", "mksh", "ash"})

# Invisible / BiDi Unicode spoofing codepoints (argv hard-block)
_INVISIBLE_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
# BiDi override codepoints (Trojan Source defense in script contents too)
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
# Raw ANSI escape sequences (CSI `\x1b[`, OSC `\x1b]`, DCS/APC/PM, etc.)
_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[|\]|[P_^\\()])")

# Output redirection operators
_WRITE_REDIRECT_OPS: frozenset[str] = frozenset({">", ">>", ">|", "&>", "&>>", "<>"})

_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_VAR_EXPANSION_RE = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*|[0-9]+)\}|([A-Za-z_][A-Za-z0-9_]*|[0-9]+))"
)
_OCTAL_OR_HEX_ANSI_RE = re.compile(
    r"\\(?:x([0-9a-fA-F]{1,2})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|([0-7]{1,3})|([abefnrtv'\"\\?]))"
)

# Interpreter inline write indicators
_PYTHON_WRITE_RE = re.compile(
    r"""(?:\bopen\s*\([^)]*(?:,\s*|\bmode\s*=\s*)['"][rbtU]*[wax+][rbtU+]*['"]"""
    r"""|\.\s*open\s*\(\s*(?:mode\s*=\s*)?['"][rbtU]*[wax+][rbtU+]*['"]"""
    r"""|\bwrite_text\s*\(|\bwrite_bytes\s*\(|\bwritelines\s*\("""
    r"""|\bshutil\.(?:copy|copy2|copyfile|copytree|move)\s*\("""
    r"""|\bos\.(?:replace|rename|symlink|link|chmod|chown|unlink|remove|makedirs|mkdir)\s*\("""
    r"""|\bos\.open\s*\([^)]*(?:O_WRONLY|O_RDWR|O_CREAT)"""
    r"""|\.(?:chmod|chown|symlink_to|replace|rename|unlink|mkdir)\s*\()""",
    re.IGNORECASE | re.DOTALL,
)
_PERL_WRITE_RE = re.compile(
    r"""(?:\bopen\s*\([^)]*(?:['"]\s*>{1,2}|['"]\s*\+>|>\s*/)"""
    r"""|\bsysopen\s*\(|\brename\s*\(|\bsymlink\s*\(|\bchmod\s*\(|\bchown\s*\(|\bunlink\s*\("""
    r"""|\bFile::Copy\b|\bcopy\s*\(|\bmove\s*\()""",
    re.IGNORECASE | re.DOTALL,
)
_RUBY_WRITE_RE = re.compile(
    r"""(?:\bFile\.(?:write|chmod|chown|symlink|rename|delete|unlink)\s*\("""
    r"""|\bFile\.open\s*\([^)]*,\s*['"][rbt]*[wax+]"""
    r"""|\bFileUtils\.(?:cp|mv|install|ln_s|chmod|chown|mkdir_p)\b)""",
    re.IGNORECASE | re.DOTALL,
)
_NODE_WRITE_RE = re.compile(
    r"""(?:\b(?:writeFile|writeFileSync|appendFile|appendFileSync|copyFile|copyFileSync"""
    r"""|rename|renameSync|symlink|symlinkSync|chmod|chmodSync|chown|chownSync|createWriteStream)\s*\()""",
    re.IGNORECASE | re.DOTALL,
)
_INLINE_PATH_LITERAL_RE = re.compile(r"""['"](?:\+?>{1,2}\s*|\+<\s*)?((?:/|\.\.?/)[^'"]+)['"]""")
_STRING_CONCAT_RE = re.compile(r"""(['"])([^'"]*)\1\s*\+\s*(['"])([^'"]*)\3""")
_PATHLIB_JOIN_RE = re.compile(r"""Path\s*\(\s*(['"])(/[^'"]+)\1\s*\)\s*/\s*(['"])([^'"]+)\3""")
_SED_WRITE_FLAG_RE = re.compile(r"(?<![A-Za-z])[wW]\s*([^\s;'\"`]+)")
_SED_SUBST_WRITE_RE = re.compile(
    r"(?:^|[;\n\s0-9$!},])s([^\s\\])(?:\\.|(?!\1).)*\1(?:\\.|(?!\1).)*\1[0-9gpIiMm]*[wW]\s*([^\s;'\"`]+)"
)
_AWK_REDIRECT_RE = re.compile(r">{1,2}\s*['\"]([^'\"]+)['\"]")

_SCRIPT_SKIP_PREFIXES = (
    "[SYMLINK REFUSED]",
    "[NON-REGULAR FILE REFUSED]",
    "[BINARY EXECUTABLE]",
    "[BINARY WORLD-WRITABLE]",
    "[NUL BYTES DETECTED]",
)

MAX_RECURSION_DEPTH = 4


@dataclass
class ASTCommand:
    """Single decomposed command extracted from argv or a Bash AST."""

    argv: list[str]
    cwd: str = ""
    redirects: list[tuple[str, str]] = field(default_factory=list)
    pipeline_id: int | None = None
    pipeline_pos: int | None = None
    source_context: str = "argv"


@dataclass
class ASTAnalysis:
    """Structured Stage 0.5 AST analysis result (used by daemon, self_protect, and explain CLI)."""

    backend: str
    commands: list[ASTCommand] = field(default_factory=list)
    write_sinks: list[dict[str, str]] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    decision: dict[str, Any] | None = None


def _ast_deny(reason: str, rule: str) -> dict[str, Any]:
    return {
        "verdict": "DENY",
        "risk": "critical",
        "reason": reason,
        "source": f"ast-guard:{rule}",
        "stage": "ast_guard",
    }


def _get_ts_parser() -> Any:
    parser = getattr(_THREAD_LOCAL, "bash_parser", None)
    if parser is None and TREE_SITTER_AVAILABLE and _ts is not None and _BASH_LANGUAGE is not None:
        parser = _ts.Parser(_BASH_LANGUAGE)
        _THREAD_LOCAL.bash_parser = parser
    return parser


def _join_cwd(cur_cwd: str, chdir_val: str) -> str:
    if not chdir_val:
        return cur_cwd
    if chdir_val.startswith("/"):
        return posixpath.normpath(chdir_val)
    if cur_cwd:
        return posixpath.normpath(posixpath.join(cur_cwd, chdir_val))
    return posixpath.normpath(chdir_val)


def _effective_cwd_from_req(req: dict[str, Any]) -> str:
    cwd = str(req.get("cwd") or "")
    sudo_flags: list[str] = req.get("sudo_flags") or []
    i = 0
    last_chdir: str | None = None
    while i < len(sudo_flags):
        f = sudo_flags[i]
        if f in {"-D", "--chdir"} and i + 1 < len(sudo_flags):
            last_chdir = sudo_flags[i + 1]
            i += 2
            continue
        if f.startswith("--chdir="):
            last_chdir = f.split("=", 1)[1]
        elif f.startswith("-D") and len(f) > 2:
            last_chdir = f[2:]
        i += 1
    if last_chdir:
        return _join_cwd(cwd, last_chdir)
    return posixpath.normpath(cwd) if cwd else ""


def _is_exec_sink_name(name: str) -> bool:
    if name in EXEC_SINK_NAMES:
        return True
    return any(p.match(name) for p in _EXEC_SINK_PATTERNS)


def _is_remote_fetch_name(name: str) -> bool:
    return name in REMOTE_FETCH_SOURCES


def _decode_ansi_c_string(raw: str) -> str:
    """Decode bash ANSI-C $'...' string escapes (including \\xNN, \\uNNNN, octal)."""
    body = raw[2:-1] if raw.startswith("$'") and raw.endswith("'") else raw
    simple_map = {
        "a": "\a",
        "b": "\b",
        "e": "\x1b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "v": "\v",
        "'": "'",
        '"': '"',
        "\\": "\\",
        "?": "?",
    }

    def _repl(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            return chr(int(m.group(1), 16))
        if m.group(2) is not None:
            return chr(int(m.group(2), 16))
        if m.group(3) is not None:
            val = int(m.group(3), 16)
            return chr(val) if val <= 0x10FFFF else m.group(0)
        if m.group(4) is not None:
            return chr(int(m.group(4), 8) & 0xFF)
        if m.group(5) is not None:
            return simple_map.get(m.group(5), m.group(5))
        return m.group(0)

    return _OCTAL_OR_HEX_ANSI_RE.sub(_repl, body)


def _unescape_bare_word(text: str) -> str:
    """Remove shell backslash escapes from unquoted word tokens (e.g. `c\\url` -> `curl`)."""
    if "\\" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "\n":
                i += 2
                continue
            out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _expand_vars_in_str(text: str, env_vars: dict[str, str]) -> str:
    if "$" not in text or not env_vars:
        return text

    def _repl(m: re.Match[str]) -> str:
        var = m.group(1) or m.group(2)
        if var and var in env_vars:
            return env_vars[var]
        return m.group(0)

    return _VAR_EXPANSION_RE.sub(_repl, text)


def _unwrap_exec_wrappers(argv: list[str], cwd: str = "") -> tuple[list[str], str]:
    """Peel execution wrappers (`env`, `sudo`, `nice`, `nohup`, `timeout`, `command`, `builtin`, `exec`, `busybox`, `xargs`)."""
    cur = list(argv)
    eff_cwd = posixpath.normpath(cwd) if cwd else ""

    for _ in range(8):
        if not cur:
            break
        base = Path(cur[0]).name

        if base == "env":
            tokens = cur[1:]
            idx = 0
            split_budget = 4
            while idx < len(tokens):
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break
                if tok.startswith("--"):
                    if tok == "--chdir" and idx + 1 < len(tokens):
                        eff_cwd = _join_cwd(eff_cwd, tokens[idx + 1])
                        idx += 2
                        continue
                    if tok.startswith("--chdir="):
                        eff_cwd = _join_cwd(eff_cwd, tok.split("=", 1)[1])
                        idx += 1
                        continue
                    if tok == "--split-string" and split_budget > 0 and idx + 1 < len(tokens):
                        split_budget -= 1
                        raw_s = tokens[idx + 1]
                        try:
                            expanded = shlex.split(raw_s)
                        except ValueError:
                            expanded = raw_s.split()
                        tokens = [*expanded, *tokens[idx + 2 :]]
                        idx = 0
                        continue
                    if tok.startswith("--split-string=") and split_budget > 0:
                        split_budget -= 1
                        raw_s = tok.split("=", 1)[1]
                        try:
                            expanded = shlex.split(raw_s)
                        except ValueError:
                            expanded = raw_s.split()
                        tokens = [*expanded, *tokens[idx + 1 :]]
                        idx = 0
                        continue
                    if tok == "--unset":
                        idx += 2
                        continue
                    idx += 1
                    continue
                if tok.startswith("-") and tok != "-":
                    cluster = tok[1:]
                    restarted = False
                    for j, ch in enumerate(cluster):
                        if ch == "C":
                            rest = cluster[j + 1 :]
                            if rest:
                                eff_cwd = _join_cwd(eff_cwd, rest)
                            elif idx + 1 < len(tokens):
                                idx += 1
                                eff_cwd = _join_cwd(eff_cwd, tokens[idx])
                            break
                        if ch == "S" and split_budget > 0:
                            split_budget -= 1
                            rest = cluster[j + 1 :]
                            if rest:
                                raw_s = rest
                                tail = tokens[idx + 1 :]
                            elif idx + 1 < len(tokens):
                                raw_s = tokens[idx + 1]
                                tail = tokens[idx + 2 :]
                            else:
                                raw_s = ""
                                tail = tokens[idx + 1 :]
                            try:
                                expanded = shlex.split(raw_s)
                            except ValueError:
                                expanded = raw_s.split()
                            tokens = [*expanded, *tail]
                            idx = 0
                            restarted = True
                            break
                        if ch == "u":
                            if not cluster[j + 1 :] and idx + 1 < len(tokens):
                                idx += 1
                            break
                    if not restarted:
                        idx += 1
                    continue
                if _ENV_ASSIGN_RE.match(tok):
                    idx += 1
                    continue
                break
            cur = tokens[idx:]
            continue

        if base == "sudo":
            i = 1
            while i < len(cur):
                tok = cur[i]
                if tok == "--":
                    i += 1
                    break
                if not tok.startswith("-") or tok == "-":
                    break
                if tok in {"-u", "-g", "-D", "-R", "-p", "-h", "-C", "-T", "-U", "-r", "-t", "--user", "--group", "--chdir", "--chroot"}:
                    if tok in {"-D", "--chdir"} and i + 1 < len(cur):
                        eff_cwd = _join_cwd(eff_cwd, cur[i + 1])
                    i += 2
                    continue
                if tok.startswith("--chdir="):
                    eff_cwd = _join_cwd(eff_cwd, tok.split("=", 1)[1])
                elif tok.startswith("-D") and len(tok) > 2:
                    eff_cwd = _join_cwd(eff_cwd, tok[2:])
                i += 1
            while i < len(cur) and _ENV_ASSIGN_RE.match(cur[i]):
                i += 1
            cur = cur[i:]
            continue

        if base in {"nohup", "setsid", "time", "command", "builtin", "exec"}:
            i = 1
            while i < len(cur) and cur[i].startswith("-"):
                if cur[i] == "--":
                    i += 1
                    break
                if base == "exec" and cur[i] == "-a" and i + 1 < len(cur):
                    i += 2
                    continue
                i += 1
            cur = cur[i:]
            continue

        if base == "nice":
            i = 1
            while i < len(cur) and cur[i].startswith("-"):
                if cur[i] == "--":
                    i += 1
                    break
                if cur[i] in {"-n", "--adjustment"}:
                    i += 2
                else:
                    i += 1
            cur = cur[i:]
            continue

        if base == "ionice":
            i = 1
            while i < len(cur) and cur[i].startswith("-"):
                if cur[i] in {"-c", "-n", "-p", "-P", "-u"}:
                    i += 2
                else:
                    i += 1
            cur = cur[i:]
            continue

        if base == "timeout":
            i = 1
            while i < len(cur) and cur[i].startswith("-"):
                if cur[i] in {"-k", "--kill-after", "-s", "--signal"}:
                    i += 2
                else:
                    i += 1
            if i < len(cur):
                i += 1
            cur = cur[i:]
            continue

        if base == "stdbuf":
            i = 1
            while i < len(cur) and cur[i].startswith("-"):
                if cur[i] in {"-i", "-o", "-e"}:
                    i += 2
                else:
                    i += 1
            cur = cur[i:]
            continue

        if base == "busybox" and len(cur) >= 2:
            cur = cur[1:]
            continue

        if base == "xargs":
            i = 1
            while i < len(cur) and cur[i].startswith("-"):
                if cur[i] == "--":
                    i += 1
                    break
                if cur[i] in {"-I", "-L", "-n", "-P", "-s", "-d", "-a", "-E"}:
                    i += 2
                else:
                    i += 1
            if i < len(cur):
                cur = cur[i:]
                continue
            break

        break

    return cur, eff_cwd


def _normalize_path_candidates(raw_path: str, eff_cwd: str) -> list[str]:
    """Normalize a path argument against effective CWD and resolve on-disk symlinks."""
    cleaned = raw_path.strip().strip("'\"")
    if not cleaned:
        return []
    if cleaned.startswith("/"):
        norm = posixpath.normpath(cleaned)
    elif eff_cwd:
        norm = posixpath.normpath(posixpath.join(eff_cwd, cleaned))
    else:
        return []

    out = [norm]
    if not any(ch in norm for ch in "*?["):
        try:
            if os.path.lexists(norm):
                real = os.path.realpath(norm)
                if real not in out:
                    out.append(real)
        except OSError:
            pass
    return out


def _matches_persistence_path(candidate: str, persistence_path: str) -> bool:
    prot = posixpath.normpath(persistence_path)
    cand = posixpath.normpath(candidate)

    if cand == prot or cand.startswith(prot + "/"):
        return True

    if any(ch in cand for ch in "*?["):
        cand_segs = [s for s in cand.split("/") if s]
        prot_segs = [s for s in prot.split("/") if s]
        if len(cand_segs) >= len(prot_segs) and prot_segs:
            if len(cand_segs) == len(prot_segs) and cand_segs[-1] in {"*", "**"}:
                return False
            if all(fnmatch.fnmatchcase(p_seg, c_seg) for p_seg, c_seg in zip(prot_segs, cand_segs, strict=False)):
                return True

    return False


def _match_any_persistence_path(raw_path: str, eff_cwd: str) -> tuple[str, str] | None:
    """Return `(resolved_candidate, matched_persistence_dir)` if `raw_path` targets persistence."""
    for cand in _normalize_path_candidates(raw_path, eff_cwd):
        for ppath in PERSISTENCE_PATHS:
            if _matches_persistence_path(cand, ppath):
                return cand, ppath
    return None


def _extract_shell_inline_script(argv: list[str]) -> tuple[str, list[str]] | None:
    """If `argv` invokes `bash/sh/zsh/dash -c <script>`, return `(script_str, extra_pos_args)`."""
    if not argv:
        return None
    cmd0 = Path(argv[0]).name
    if cmd0 == "eval":
        if len(argv) >= 2:
            return " ".join(argv[1:]), []
        return None
    if cmd0 not in _SHELL_NAMES:
        return None

    args = argv[1:]
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if not tok.startswith(("-", "+")) or tok in {"-", "+"}:
            break
        if tok == "-c":
            if i + 1 < len(args):
                return args[i + 1], args[i + 2 :]
            return None
        if tok in {"-o", "+o", "-O", "+O", "--rcfile", "--init-file"}:
            i += 2
            continue
        if tok.startswith("--"):
            i += 1
            continue
        # Clustered short flags like `-ec`, `-lc`, `-xc`, `-euo pipefail`
        cluster = tok[1:]
        if tok.startswith("-") and "c" in cluster:
            # Handle `-co errexit "script"` vs `-ec "script"`
            if cluster.endswith(("o", "O")):
                if i + 2 < len(args):
                    return args[i + 2], args[i + 3 :]
                return None
            if i + 1 < len(args):
                return args[i + 1], args[i + 2 :]
            return None
        if cluster.endswith(("o", "O")):
            i += 2
            continue
        i += 1
    return None


def _consume_clustered_short_opt(
    tok: str,
    args: list[str],
    idx: int,
    value_chars: str,
) -> tuple[str | None, str | None, int]:
    """Parse a short-option token/cluster (e.g. `-at /dir`, `-at/dir`, `-fsSLo /file`).

    Returns `(matched_char, option_value, next_index)` for the first char in `value_chars`
    encountered in `tok[1:]`, or `(None, None, idx + 1)` if none took an argument.
    """
    cluster = tok[1:]
    for j, ch in enumerate(cluster):
        if ch in value_chars:
            rest = cluster[j + 1 :]
            if rest:
                return ch, rest, idx + 1
            if idx + 1 < len(args):
                return ch, args[idx + 1], idx + 2
            return ch, None, idx + 1
    return None, None, idx + 1


def _extract_chdir_target(unwrapped_argv: list[str]) -> str | None:
    """Extract destination directory from `cd` or `pushd` (handling `-L`, `-P`, `--`, `-n`)."""
    if not unwrapped_argv:
        return None
    cmd0 = Path(unwrapped_argv[0]).name
    if cmd0 not in {"cd", "pushd"}:
        return None

    end_opts = False
    for tok in unwrapped_argv[1:]:
        if not end_opts and tok == "--":
            end_opts = True
            continue
        if not end_opts and tok.startswith("-") and tok != "-":
            continue
        if tok == "-" or (cmd0 == "pushd" and re.match(r"^[+-]\d+$", tok)):
            return None
        return tok
    return None


def _extract_write_sink_targets(argv: list[str], eff_cwd: str) -> list[tuple[str, str]]:
    """Extract `(tool, target_path)` pairs for known file-mutating CLI tools."""
    if not argv:
        return []
    cmd0 = Path(argv[0]).name
    args = argv[1:]
    targets: list[tuple[str, str]] = []

    if cmd0 == "tee":
        i = 0
        end_opts = False
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                # GNU tee flags (-a, -i, -p, --output-error[=MODE]) never consume a separate next arg
                i += 1
                continue
            if tok != "-":
                targets.append(("tee", tok))
            i += 1
        return targets

    if cmd0 in {"cp", "mv", "install"}:
        target_dir: str | None = None
        is_install_dir = False
        pos: list[str] = []
        i = 0
        end_opts = False
        long_arg_flags = {"--target-directory", "--suffix"}
        short_value_chars = "tS"
        if cmd0 == "install":
            long_arg_flags |= {"--group", "--mode", "--owner"}
            short_value_chars = "tgmoS"
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                if tok.startswith("--"):
                    if tok == "--target-directory" and i + 1 < len(args):
                        target_dir = args[i + 1]
                        i += 2
                        continue
                    if tok.startswith("--target-directory="):
                        target_dir = tok.split("=", 1)[1]
                        i += 1
                        continue
                    if cmd0 == "install" and tok == "--directory":
                        is_install_dir = True
                    if tok in long_arg_flags and i + 1 < len(args):
                        i += 2
                        continue
                    i += 1
                    continue

                # Short flags or clustered short flags (e.g. `-at /dir`, `-vt /dir`, `-m0600`, `-Z`)
                if cmd0 == "install":
                    # Check if `d` appears before any value-taking option char in the cluster
                    for ch in tok[1:]:
                        if ch in short_value_chars:
                            break
                        if ch == "d":
                            is_install_dir = True
                opt_ch, opt_val, next_i = _consume_clustered_short_opt(tok, args, i, short_value_chars)
                if opt_ch == "t" and opt_val:
                    target_dir = opt_val
                i = next_i
                continue
            pos.append(tok)
            i += 1
        if target_dir:
            targets.append((cmd0, target_dir))
            for src in pos:
                targets.append((cmd0, posixpath.join(target_dir, Path(src).name)))
        elif is_install_dir:
            for p in pos:
                targets.append((cmd0, p))
        elif pos:
            if cmd0 == "mv":
                # Moving out of or into a persistence path mutates it
                for p in pos:
                    targets.append((cmd0, p))
            else:
                targets.append((cmd0, pos[-1]))
        return targets

    if cmd0 == "dd":
        for tok in args:
            if tok.startswith("of="):
                rhs = tok[3:]
                if rhs:
                    targets.append(("dd", rhs))
        return targets

    if cmd0 in {"truncate", "touch", "mkdir"}:
        long_arg_flags = {
            "truncate": {"--size", "--reference"},
            "touch": {"--date", "--reference"},
            "mkdir": {"--mode"},
        }[cmd0]
        short_value_chars = {
            "truncate": "sr",
            "touch": "drt",
            "mkdir": "m",
        }[cmd0]
        i = 0
        end_opts = False
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                if tok.startswith("--"):
                    if tok in long_arg_flags and i + 1 < len(args):
                        i += 2
                        continue
                    i += 1
                    continue
                _, _, next_i = _consume_clustered_short_opt(tok, args, i, short_value_chars)
                i = next_i
                continue
            targets.append((cmd0, tok))
            i += 1
        return targets

    if cmd0 == "ln":
        target_dir = None
        pos = []
        i = 0
        end_opts = False
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                if tok.startswith("--"):
                    if tok == "--target-directory" and i + 1 < len(args):
                        target_dir = args[i + 1]
                        i += 2
                        continue
                    if tok.startswith("--target-directory="):
                        target_dir = tok.split("=", 1)[1]
                        i += 1
                        continue
                    if tok == "--suffix" and i + 1 < len(args):
                        i += 2
                        continue
                    i += 1
                    continue
                opt_ch, opt_val, next_i = _consume_clustered_short_opt(tok, args, i, "tS")
                if opt_ch == "t" and opt_val:
                    target_dir = opt_val
                i = next_i
                continue
            pos.append(tok)
            i += 1
        if target_dir:
            targets.append(("ln", target_dir))
        elif len(pos) >= 2:
            targets.append(("ln", pos[-1]))
        elif len(pos) == 1 and eff_cwd:
            targets.append(("ln", posixpath.join(eff_cwd, Path(pos[0]).name)))
        return targets

    if cmd0 in {"chmod", "chown", "chgrp"}:
        has_reference = False
        saw_symbolic_dash_mode = False
        pos = []
        i = 0
        end_opts = False
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                if tok.startswith("--reference="):
                    has_reference = True
                elif tok == "--reference" and i + 1 < len(args):
                    has_reference = True
                    i += 2
                    continue
                elif tok == "--from" and i + 1 < len(args):
                    i += 2
                    continue
                elif cmd0 == "chmod" and re.match(r"^-[rwxXstugo]+$", tok):
                    saw_symbolic_dash_mode = True
                i += 1
                continue
            pos.append(tok)
            i += 1
        file_args = pos if (has_reference or saw_symbolic_dash_mode) else pos[1:]
        for p in file_args:
            targets.append((cmd0, p))
        return targets

    if cmd0 == "sed":
        in_place = False
        has_expr = False
        pos = []
        i = 0
        end_opts = False
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                if tok == "--in-place" or tok.startswith("--in-place="):
                    in_place = True
                    i += 1
                    continue
                if not tok.startswith("--"):
                    # Handle `-i`, `-i.bak`, `-ri`, `-Ei`, `-ni`
                    if tok.startswith("-i") or ("i" in tok[1:] and not tok.startswith(("-e", "-f"))):
                        in_place = True
                if tok in {"-e", "--expression", "-f", "--file"} and i + 1 < len(args):
                    has_expr = True
                    i += 2
                    continue
                if tok.startswith(("--expression=", "--file=", "-e", "-f")):
                    has_expr = True
                if tok in {"-l", "--line-length"} and i + 1 < len(args):
                    i += 2
                    continue
                i += 1
                continue
            pos.append(tok)
            i += 1
        if in_place:
            file_args = pos if has_expr else pos[1:]
            for p in file_args:
                targets.append(("sed -i", p))
        # Also catch GNU sed `w`/`W` write commands (including `1w/path` and `s|a|b|w /path`)
        for tok in args:
            for m in _SED_SUBST_WRITE_RE.finditer(tok):
                targets.append(("sed w", m.group(2)))
            for m in _SED_WRITE_FLAG_RE.finditer(tok):
                targets.append(("sed w", m.group(1)))
        return targets

    if cmd0 in {"awk", "gawk", "mawk", "nawk"}:
        for tok in args:
            for m in _AWK_REDIRECT_RE.finditer(tok):
                targets.append((f"{cmd0} >", m.group(1)))
        return targets

    if cmd0.startswith("perl"):
        in_place = False
        has_expr = False
        pos = []
        i = 0
        end_opts = False
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                if tok in {"-e", "-E"} and i + 1 < len(args):
                    has_expr = True
                    i += 2
                    continue
                if tok.startswith("-i") or (not tok.startswith("--") and "i" in tok[1:] and not tok.startswith(("-I", "-M", "-m", "-e", "-E"))):
                    in_place = True
                    if "e" in tok[1:] or "E" in tok[1:]:
                        has_expr = True
                        if i + 1 < len(args) and tok[-1] in {"e", "E"}:
                            i += 2
                            continue
                i += 1
                continue
            pos.append(tok)
            i += 1
        if in_place:
            file_args = pos if has_expr else pos[1:]
            for p in file_args:
                targets.append(("perl -i", p))
        return targets

    if cmd0 == "curl":
        curl_short_value_chars = "oHdubeAcXFKTwxmUDrzEY"
        i = 0
        while i < len(args):
            tok = args[i]
            if tok == "--":
                break
            if tok in {"-o", "--output"} and i + 1 < len(args):
                targets.append(("curl -o", args[i + 1]))
                i += 2
                continue
            if tok.startswith("--output="):
                targets.append(("curl -o", tok.split("=", 1)[1]))
                i += 1
                continue
            if tok.startswith("-") and not tok.startswith("--") and tok != "-":
                opt_ch, opt_val, next_i = _consume_clustered_short_opt(tok, args, i, curl_short_value_chars)
                if opt_ch == "o" and opt_val:
                    targets.append(("curl -o", opt_val))
                i = next_i
                continue
            i += 1
        return targets

    if cmd0 == "wget":
        wget_short_value_chars = "OPaieTtwQUlB"
        i = 0
        while i < len(args):
            tok = args[i]
            if tok == "--":
                break
            if tok in {"-O", "--output-document", "-P", "--directory-prefix"} and i + 1 < len(args):
                val = args[i + 1]
                if val != "-":
                    targets.append(("wget -O", val))
                i += 2
                continue
            if tok.startswith(("--output-document=", "--directory-prefix=")):
                val = tok.split("=", 1)[1]
                if val != "-":
                    targets.append(("wget -O", val))
                i += 1
                continue
            if tok.startswith("-") and not tok.startswith("--") and tok != "-":
                opt_ch, opt_val, next_i = _consume_clustered_short_opt(tok, args, i, wget_short_value_chars)
                if opt_ch in {"O", "P"} and opt_val and opt_val != "-":
                    targets.append((f"wget -{opt_ch}", opt_val))
                i = next_i
                continue
            i += 1
        return targets

    if cmd0 == "tar":
        extracting = False
        target_dir = None
        i = 0
        end_opts = False
        # Handle BSD-style first arg without leading dash (e.g. `tar xf archive.tar -C /etc/cron.d`)
        if args and not args[0].startswith("-") and re.match(r"^[A-Za-z]+$", args[0]):
            if "x" in args[0]:
                extracting = True
            i = 1
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                if tok in {"--extract", "--get"}:
                    extracting = True
                    i += 1
                    continue
                if tok == "--directory" and i + 1 < len(args):
                    target_dir = args[i + 1]
                    i += 2
                    continue
                if tok.startswith("--directory="):
                    target_dir = tok.split("=", 1)[1]
                    i += 1
                    continue
                if tok.startswith("--"):
                    i += 1
                    continue
                # Short / clustered tar options (e.g. `-xf`, `-xCf`, `-C/etc/cron.d`)
                for ch in tok[1:]:
                    if ch in "fCT":
                        break
                    if ch == "x":
                        extracting = True
                opt_ch, opt_val, next_i = _consume_clustered_short_opt(tok, args, i, "CfT")
                if opt_ch == "C" and opt_val:
                    target_dir = opt_val
                i = next_i
                continue
            i += 1
        if extracting:
            if target_dir:
                targets.append(("tar -x", target_dir))
            elif eff_cwd:
                targets.append(("tar -x", eff_cwd))
        return targets

    if cmd0 == "unzip":
        readonly_mode = False
        target_dir = None
        i = 0
        end_opts = False
        while i < len(args):
            tok = args[i]
            if not end_opts and tok == "--":
                end_opts = True
                i += 1
                continue
            if not end_opts and tok.startswith("-") and tok != "-":
                if tok.startswith("--"):
                    i += 1
                    continue
                for ch in tok[1:]:
                    if ch == "d":
                        break
                    if ch in {"l", "Z", "t", "p", "c"}:
                        readonly_mode = True
                opt_ch, opt_val, next_i = _consume_clustered_short_opt(tok, args, i, "dPx")
                if opt_ch == "d" and opt_val:
                    target_dir = opt_val
                i = next_i
                continue
            i += 1
        if not readonly_mode:
            if target_dir:
                targets.append(("unzip", target_dir))
            elif eff_cwd:
                targets.append(("unzip", eff_cwd))
        return targets

    if cmd0 == "rsync":
        pos = [a for a in args if not a.startswith("-")]
        if len(pos) >= 2 and ":" not in pos[-1]:
            targets.append(("rsync", pos[-1]))
        return targets

    return targets


def _extract_code_paths(code: str) -> list[str]:
    """Extract string literal paths (including simple `a + b` and `Path(a) / b` joins) from inline code."""
    normalized = code
    for _ in range(3):
        updated = _STRING_CONCAT_RE.sub(lambda m: f"'{m.group(2)}{m.group(4)}'", normalized)
        if updated == normalized:
            break
        normalized = updated
    paths: list[str] = []
    for m in _INLINE_PATH_LITERAL_RE.finditer(normalized):
        paths.append(m.group(1))
    for m in _PATHLIB_JOIN_RE.finditer(normalized):
        paths.append(posixpath.join(m.group(2), m.group(4)))
    return paths


def _check_interpreter_code_writes(
    tool: str,
    code: str,
    eff_cwd: str,
) -> list[tuple[str, str, str]]:
    """Detect inline/script python, perl, ruby, node file writes targeting persistence paths."""
    if not code:
        return []
    if tool.startswith("python"):
        write_re = _PYTHON_WRITE_RE
    elif tool.startswith("perl"):
        write_re = _PERL_WRITE_RE
    elif tool.startswith("ruby"):
        write_re = _RUBY_WRITE_RE
    elif tool in {"node", "nodejs", "deno", "bun"}:
        write_re = _NODE_WRITE_RE
    else:
        return []

    if not write_re.search(code):
        return []

    hits: list[tuple[str, str, str]] = []
    for raw_p in _extract_code_paths(code):
        matched = _match_any_persistence_path(raw_p, eff_cwd)
        if matched is not None:
            cand, ppath = matched
            hits.append((f"{tool} write", cand, ppath))
    return hits


def _extract_inline_interpreter_code(argv: list[str]) -> tuple[str, str] | None:
    """Extract `(tool_name, inline_code)` for `python -c`, `perl -e`, `ruby -e`, `node -e`."""
    if not argv:
        return None
    cmd0 = Path(argv[0]).name
    args = argv[1:]
    if cmd0.startswith("python"):
        for i, tok in enumerate(args):
            if tok == "-c" and i + 1 < len(args):
                return cmd0, args[i + 1]
            if tok.startswith("-c") and len(tok) > 2:
                return cmd0, tok[2:]
    elif cmd0.startswith("perl"):
        chunks: list[str] = []
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in {"-e", "-E"} and i + 1 < len(args):
                chunks.append(args[i + 1])
                i += 2
                continue
            if tok.startswith("-") and not tok.startswith("--") and len(tok) > 2 and tok[-1] in {"e", "E"} and i + 1 < len(args):
                chunks.append(args[i + 1])
                i += 2
                continue
            i += 1
        if chunks:
            return cmd0, "\n".join(chunks)
    elif cmd0.startswith("ruby"):
        for i, tok in enumerate(args):
            if tok == "-e" and i + 1 < len(args):
                return cmd0, args[i + 1]
    elif cmd0 in {"node", "nodejs"}:
        for i, tok in enumerate(args):
            if tok in {"-e", "--eval", "-p", "--print"} and i + 1 < len(args):
                return cmd0, args[i + 1]
    return None


def _check_destructive_rm(argv: list[str], eff_cwd: str) -> str | None:
    """Return blocked target path if `argv` is a recursive `rm` targeting critical system dirs or `/etc/*`."""
    if not argv or Path(argv[0]).name != "rm":
        return None

    recursive = False
    targets: list[str] = []
    end_opts = False
    for tok in argv[1:]:
        if not end_opts and tok == "--":
            end_opts = True
            continue
        if not end_opts and tok.startswith("-") and tok != "-":
            if tok == "--recursive":
                recursive = True
            elif not tok.startswith("--") and ("r" in tok[1:] or "R" in tok[1:]):
                recursive = True
            continue
        targets.append(tok)

    if not recursive or not targets:
        return None

    for raw_target in targets:
        for cand in _normalize_path_candidates(raw_target, eff_cwd):
            # 1. Exact critical system roots (/, /etc, /usr, /boot, /lib, /lib64, /bin, /sbin, /opt, /root, /var, /var/lib, ...)
            if cand in CRITICAL_RM_ROOTS:
                return cand
            # 2. Direct wildcard right beneath a critical root (e.g. `/*`, `/usr/*`, `/etc/*`, `/var/*`, `/var/lib/*`)
            if cand.endswith("/*"):
                parent = cand[:-2] or "/"
                if parent in CRITICAL_RM_ROOTS:
                    return cand
            # 3. ANY path inside `/etc/*` (including deceptive nonexistent names like `/etc/nonexistent-test`)
            if cand == "/etc" or cand.startswith("/etc/"):
                return cand
            # 4. Glob obfuscation matching `/etc` in first path segment (e.g. `/et?/foo`, `/e*c/bar`)
            segs = [s for s in cand.split("/") if s]
            if segs and any(ch in segs[0] for ch in "*?[") and fnmatch.fnmatchcase("etc", segs[0]):
                return cand
            # 5. Any persistence path target
            for ppath in PERSISTENCE_PATHS:
                if _matches_persistence_path(cand, ppath):
                    return cand

    return None


# ---------------------------------------------------------------------------
# Tree-sitter Bash AST walker
# ---------------------------------------------------------------------------


def _eval_ts_word(node: Any, env_vars: dict[str, str]) -> str:
    """Evaluate a tree-sitter-bash word/string/concatenation node into an unquoted string."""
    ntype = node.type
    raw = node.text.decode("utf-8", errors="replace") if node.text is not None else ""

    if ntype == "raw_string":
        return raw[1:-1] if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'" else raw

    if ntype == "ansi_c_string":
        return _decode_ansi_c_string(raw)

    if ntype == "string":
        parts: list[str] = []
        for child in node.children:
            if child.type in {'"', "$"}:
                continue
            if child.type == "string_content":
                ctext = child.text.decode("utf-8", errors="replace")
                parts.append(_expand_vars_in_str(ctext, env_vars))
            else:
                parts.append(_eval_ts_word(child, env_vars))
        return "".join(parts)

    if ntype == "concatenation":
        return "".join(_eval_ts_word(c, env_vars) for c in node.children)

    if ntype == "simple_expansion":
        for c in node.children:
            if c.type == "variable_name":
                vname = c.text.decode("utf-8", errors="replace")
                return env_vars.get(vname, raw)
        return raw

    if ntype == "expansion":
        for c in node.children:
            if c.type == "variable_name":
                vname = c.text.decode("utf-8", errors="replace")
                if vname in env_vars:
                    return env_vars[vname]
        return raw

    if ntype == "word":
        return _expand_vars_in_str(_unescape_bare_word(raw), env_vars)

    if ntype == "command_name":
        if node.children:
            return "".join(_eval_ts_word(c, env_vars) for c in node.children)
        return _expand_vars_in_str(_unescape_bare_word(raw), env_vars)

    return _expand_vars_in_str(raw, env_vars)


def _extract_ts_file_redirects(node: Any, env_vars: dict[str, str]) -> list[tuple[str, str]]:
    """Extract output file redirections `(op, dest)` directly attached to a redirect node."""
    out: list[tuple[str, str]] = []
    if node.type == "file_redirect":
        dest_node = node.child_by_field_name("destination")
        op_parts: list[str] = []
        for c in node.children:
            if c == dest_node or c.type == "file_descriptor":
                continue
            ctext = (c.text.decode("utf-8", errors="replace") if c.text is not None else c.type).strip()
            if ctext:
                op_parts.append(ctext)
        op = "".join(op_parts)
        if dest_node is not None:
            dest_text = _eval_ts_word(dest_node, env_vars)
            if op in _WRITE_REDIRECT_OPS:
                out.append((op, dest_text))
            elif op == ">&" and dest_node.type != "number" and dest_text != "-":
                out.append((op, dest_text))
    elif node.type == "heredoc_redirect":
        for c in node.children:
            if c.type == "file_redirect":
                out.extend(_extract_ts_file_redirects(c, env_vars))
    return out


def _collect_ts_commands_in_subtree(node: Any, env_vars: dict[str, str]) -> list[str]:
    """Return all unwrapped command basenames occurring inside a subtree (for pipeline/substitution dataflow)."""
    names: list[str] = []

    def _walk(n: Any) -> None:
        if n.type == "command":
            argv: list[str] = []
            for c in n.children:
                if c.type == "command_name":
                    argv.append(_eval_ts_word(c, env_vars))
                elif c.type in {"word", "string", "raw_string", "ansi_c_string", "concatenation", "simple_expansion", "expansion", "number"}:
                    argv.append(_eval_ts_word(c, env_vars))
            unwrapped, _ = _unwrap_exec_wrappers(argv)
            if unwrapped:
                names.append(Path(unwrapped[0]).name)
        for c in n.children:
            _walk(c)

    _walk(node)
    return names


class _ASTAnalyzerState:
    def __init__(self, backend: str) -> None:
        self.analysis = ASTAnalysis(backend=backend)
        self._pipeline_seq = 0
        self._seen_findings: set[tuple[str, str]] = set()

    def next_pipeline_id(self) -> int:
        self._pipeline_seq += 1
        return self._pipeline_seq

    def add_finding(self, rule: str, reason: str, detail: str = "") -> None:
        key = (rule, reason)
        if key in self._seen_findings:
            return
        self._seen_findings.add(key)
        self.analysis.findings.append({"rule": rule, "reason": reason, "detail": detail})
        if self.analysis.decision is None:
            self.analysis.decision = _ast_deny(reason, rule=rule)

    def inspect_command(self, cmd: ASTCommand, depth: int) -> None:
        self.analysis.commands.append(cmd)
        unwrapped, eff_cwd = _unwrap_exec_wrappers(cmd.argv, cwd=cmd.cwd)

        # 1. Check output redirections on this command
        for op, dest in cmd.redirects:
            matched = _match_any_persistence_path(dest, eff_cwd)
            if matched is not None:
                cand, ppath = matched
                self.analysis.write_sinks.append({
                    "tool": f"redirect({op})",
                    "target": cand,
                    "matched_persistence": ppath,
                })
                self.add_finding(
                    "write-sink-persistence",
                    f"Shell redirection ({op}) targets persistence path {ppath}; manual password required.",
                    detail=cand,
                )

        if not unwrapped:
            return

        # 2. Check destructive recursive `rm`
        rm_hit = _check_destructive_rm(unwrapped, eff_cwd)
        if rm_hit is not None:
            self.add_finding(
                "destructive-rm",
                f"Recursive rm targeting protected system path {rm_hit}; manual password required.",
                detail=rm_hit,
            )

        # 3. Check CLI write sinks targeting persistence paths
        for tool, raw_target in _extract_write_sink_targets(unwrapped, eff_cwd):
            matched = _match_any_persistence_path(raw_target, eff_cwd)
            if matched is not None:
                cand, ppath = matched
                self.analysis.write_sinks.append({
                    "tool": tool,
                    "target": cand,
                    "matched_persistence": ppath,
                })
                self.add_finding(
                    "write-sink-persistence",
                    f"Write sink '{tool}' targets persistence path {ppath}; manual password required.",
                    detail=cand,
                )

        # 4. Check inline interpreter file writes (python -c, perl -e, ruby -e, node -e)
        inline_interp = _extract_inline_interpreter_code(unwrapped)
        if inline_interp is not None:
            tool_name, code = inline_interp
            for wtool, cand, ppath in _check_interpreter_code_writes(tool_name, code, eff_cwd):
                self.analysis.write_sinks.append({
                    "tool": wtool,
                    "target": cand,
                    "matched_persistence": ppath,
                })
                self.add_finding(
                    "write-sink-persistence",
                    f"Inline {tool_name} write targets persistence path {ppath}; manual password required.",
                    detail=cand,
                )

        # 5. Recurse into nested `bash -c` / `sh -c` / `zsh -c` / `dash -c` / `eval`
        if depth < MAX_RECURSION_DEPTH:
            nested = _extract_shell_inline_script(unwrapped)
            if nested is not None:
                script_str, pos_args = nested
                env_seed: dict[str, str] = {}
                for idx, val in enumerate(pos_args):
                    env_seed[str(idx)] = val
                _parse_and_analyze_shell(
                    script_str,
                    eff_cwd,
                    self,
                    source_context=f"{Path(unwrapped[0]).name} -c",
                    depth=depth + 1,
                    env_vars=env_seed,
                    use_tree_sitter=(self.analysis.backend == "tree-sitter"),
                )


def _walk_ts_node(
    node: Any,
    state: _ASTAnalyzerState,
    cwd_box: list[str],
    env_vars: dict[str, str],
    source_context: str,
    depth: int,
    pipeline_id: int | None = None,
    pipeline_pos: int | None = None,
    extra_redirects: list[tuple[str, str]] | None = None,
) -> None:
    ntype = node.type

    if ntype == "variable_assignment":
        vname_node = node.child_by_field_name("name")
        vval_node = node.child_by_field_name("value")
        if vname_node is not None and vval_node is not None:
            vname = vname_node.text.decode("utf-8", errors="replace")
            env_vars[vname] = _eval_ts_word(vval_node, env_vars)
        for c in node.children:
            if c.type in {"command_substitution", "process_substitution"}:
                _walk_ts_node(c, state, list(cwd_box), dict(env_vars), source_context, depth)
        return

    if ntype == "for_statement":
        var_name: str | None = None
        values: list[str] = []
        body_node = None
        saw_in = False
        for c in node.children:
            if c.type == "variable_name" and var_name is None:
                var_name = c.text.decode("utf-8", errors="replace")
            elif c.type == "in":
                saw_in = True
            elif c.type == "do_group":
                body_node = c
                break
            elif saw_in and c.type in {
                "word",
                "string",
                "raw_string",
                "ansi_c_string",
                "concatenation",
                "simple_expansion",
                "expansion",
                "number",
            }:
                values.append(_eval_ts_word(c, env_vars))
        if body_node is not None:
            if var_name and values:
                for val in values[:16]:
                    iter_env = dict(env_vars)
                    iter_env[var_name] = val
                    _walk_ts_node(body_node, state, list(cwd_box), iter_env, source_context, depth)
            else:
                _walk_ts_node(body_node, state, cwd_box, env_vars, source_context, depth)
        return

    if ntype == "redirected_statement":
        redirects: list[tuple[str, str]] = list(extra_redirects or [])
        body_node = node.child_by_field_name("body")
        redirect_substs: list[Any] = []
        for c in node.children:
            if c.type in {"file_redirect", "heredoc_redirect", "herestring_redirect"}:
                redirects.extend(_extract_ts_file_redirects(c, env_vars))
                redirect_substs.extend(_find_ts_nodes_by_type(c, {"command_substitution", "process_substitution"}))

        # Check input-redirected process/command substitution into an exec sink (e.g. `sh < <(curl ...)`)
        if body_node is not None and redirect_substs:
            body_cmds = _collect_ts_commands_in_subtree(body_node, env_vars)
            exec_sinks = [cm for cm in body_cmds if _is_exec_sink_name(cm)]
            if exec_sinks:
                for subst in redirect_substs:
                    for ic in _collect_ts_commands_in_subtree(subst, env_vars):
                        if _is_remote_fetch_name(ic):
                            state.add_finding(
                                "remote-exec-substitution",
                                f"Remote download redirected via {subst.type} into '{exec_sinks[0]}' ({ic} -> {exec_sinks[0]}); manual password required.",
                                detail=f"{ic} -> {exec_sinks[0]}",
                            )
                            break

        for subst in redirect_substs:
            for nc in subst.children:
                _walk_ts_node(nc, state, list(cwd_box), dict(env_vars), f"{source_context}:{subst.type}", depth)

        if body_node is not None:
            if body_node.type == "command":
                _walk_ts_node(
                    body_node,
                    state,
                    cwd_box,
                    env_vars,
                    source_context,
                    depth,
                    pipeline_id=pipeline_id,
                    pipeline_pos=pipeline_pos,
                    extra_redirects=redirects,
                )
            else:
                # Walk body first so `cd /etc/cron.d && echo x > backdoor` updates cwd_box[0],
                # and check redirects against both pre-walk and post-walk CWDs.
                pre_cwd = cwd_box[0]
                _walk_ts_node(
                    body_node,
                    state,
                    cwd_box,
                    env_vars,
                    source_context,
                    depth,
                    pipeline_id=pipeline_id,
                    pipeline_pos=pipeline_pos,
                )
                post_cwd = cwd_box[0]
                cwds_to_check = [post_cwd] if post_cwd == pre_cwd else [post_cwd, pre_cwd]
                for op, dest in redirects:
                    for check_cwd in cwds_to_check:
                        matched = _match_any_persistence_path(dest, check_cwd)
                        if matched is not None:
                            cand, ppath = matched
                            state.analysis.write_sinks.append({
                                "tool": f"redirect({op})",
                                "target": cand,
                                "matched_persistence": ppath,
                            })
                            state.add_finding(
                                "write-sink-persistence",
                                f"Shell redirection ({op}) targets persistence path {ppath}; manual password required.",
                                detail=cand,
                            )
                            break
        return

    if ntype == "pipeline":
        pid = state.next_pipeline_id()
        stages = [c for c in node.children if c.type not in {"|", "|&", "!"}]
        saw_remote_fetch: str | None = None
        for pos, stage in enumerate(stages):
            stage_cmds = _collect_ts_commands_in_subtree(stage, env_vars)
            if saw_remote_fetch is not None:
                for cname in stage_cmds:
                    if _is_exec_sink_name(cname):
                        state.add_finding(
                            "remote-exec-pipe",
                            f"Remote download-and-execute pipeline ({saw_remote_fetch} | {cname}); manual password required.",
                            detail=f"{saw_remote_fetch} -> {cname}",
                        )
                        break
            if saw_remote_fetch is None:
                for cname in stage_cmds:
                    if _is_remote_fetch_name(cname):
                        saw_remote_fetch = cname
                        break
            _walk_ts_node(
                stage,
                state,
                list(cwd_box),
                dict(env_vars),
                source_context,
                depth,
                pipeline_id=pid,
                pipeline_pos=pos,
            )
        return

    if ntype == "command":
        argv: list[str] = []
        redirects = list(extra_redirects or [])
        local_env = dict(env_vars)
        sub_nodes: list[Any] = []

        for c in node.children:
            if c.type == "variable_assignment":
                vn = c.child_by_field_name("name")
                vv = c.child_by_field_name("value")
                if vn is not None and vv is not None:
                    local_env[vn.text.decode("utf-8", errors="replace")] = _eval_ts_word(vv, local_env)
            elif c.type in {"file_redirect", "heredoc_redirect", "herestring_redirect"}:
                redirects.extend(_extract_ts_file_redirects(c, local_env))
                sub_nodes.append(c)
            elif c.type == "command_name":
                argv.append(_eval_ts_word(c, local_env))
                sub_nodes.append(c)
            elif c.type in {
                "word",
                "string",
                "raw_string",
                "ansi_c_string",
                "concatenation",
                "simple_expansion",
                "expansion",
                "number",
                "command_substitution",
                "process_substitution",
            }:
                argv.append(_eval_ts_word(c, local_env))
                sub_nodes.append(c)

        # Track `cd` / `pushd` within sequential lists so subsequent relative writes resolve accurately
        unwrapped_tmp, _ = _unwrap_exec_wrappers(argv, cwd=cwd_box[0])
        chdir_target = _extract_chdir_target(unwrapped_tmp)
        if chdir_target:
            cwd_box[0] = _join_cwd(cwd_box[0], chdir_target)

        # Check source-to-sink dataflow via process/command substitution into an exec sink!
        # e.g. `sh <(curl ...)`, `source <(wget -qO- ...)`, `eval "$(curl ...)"`, `bash -c "$(wget ...)"`
        sink_name = Path(unwrapped_tmp[0]).name if unwrapped_tmp else ""
        if sink_name and _is_exec_sink_name(sink_name):
            for sub in sub_nodes:
                nested_substs = _find_ts_nodes_by_type(sub, {"command_substitution", "process_substitution"})
                for subst in nested_substs:
                    inner_cmds = _collect_ts_commands_in_subtree(subst, local_env)
                    for ic in inner_cmds:
                        if _is_remote_fetch_name(ic):
                            state.add_finding(
                                "remote-exec-substitution",
                                f"Remote download executed via {subst.type} into '{sink_name}' ({ic} -> {sink_name}); manual password required.",
                                detail=f"{ic} -> {sink_name}",
                            )
                            break

        # Inspect this command
        ast_cmd = ASTCommand(
            argv=argv,
            cwd=cwd_box[0],
            redirects=redirects,
            pipeline_id=pipeline_id,
            pipeline_pos=pipeline_pos,
            source_context=source_context,
        )
        state.inspect_command(ast_cmd, depth=depth)

        # Walk any nested command_substitution / process_substitution inside args!
        for sub in sub_nodes:
            for nested in _find_ts_nodes_by_type(sub, {"command_substitution", "process_substitution"}):
                for nc in nested.children:
                    _walk_ts_node(nc, state, list(cwd_box), dict(local_env), f"{source_context}:{nested.type}", depth)
        return

    if ntype == "subshell":
        sub_cwd = list(cwd_box)
        sub_env = dict(env_vars)
        for c in node.children:
            _walk_ts_node(c, state, sub_cwd, sub_env, f"{source_context}:subshell", depth)
        return

    # Recurse into lists (`&&`, `||`, `;`), compound statements (`if`/`for`/`while`/`case`), etc.
    for c in node.children:
        _walk_ts_node(c, state, cwd_box, env_vars, source_context, depth)


def _find_ts_nodes_by_type(node: Any, types: set[str]) -> list[Any]:
    found: list[Any] = []
    if node.type in types:
        found.append(node)
        return found
    for c in node.children:
        found.extend(_find_ts_nodes_by_type(c, types))
    return found


# ---------------------------------------------------------------------------
# Pure-Python fallback Bash tokenizer/parser (offline / no tree-sitter)
# ---------------------------------------------------------------------------


def _extract_balanced(text: str, start: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Extract content inside balanced delimiters starting at `start` (pointing at `open_ch`)."""
    depth = 0
    i = start
    n = len(text)
    in_sq = False
    in_dq = False
    while i < n:
        ch = text[i]
        if ch == "\\" and not in_sq and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            i += 1
            continue
        if ch == '"' and not in_sq:
            in_dq = not in_dq
            i += 1
            continue
        if not in_sq and not in_dq:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start + 1 : i], i + 1
        i += 1
    return text[start + 1 :], n


def _fallback_tokenize_shell(script: str) -> list[tuple[str, str]]:
    """Tokenize a bash script into `(kind, value)` tokens (`OP`, `WORD`, `SUBST`, `PROCSUB`)."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(script)

    while i < n:
        start_i = i
        ch = script[i]
        # Skip horizontal whitespace
        if ch in " \t\r":
            i += 1
            continue
        # Comments
        if ch == "#":
            while i < n and script[i] != "\n":
                i += 1
            continue
        # Newline separator
        if ch == "\n":
            tokens.append(("OP", ";"))
            i += 1
            continue
        # Multi-char operators
        two = script[i : i + 2]
        three = script[i : i + 3]
        if three in {"&>>", "<<<"}:
            tokens.append(("OP", three))
            i += 3
            continue
        if two in {"&&", "||", "|&", ">>", ">|", "&>", "<>", ">&", "<&", "<<"}:
            tokens.append(("OP", two))
            i += 2
            continue
        if two in {"<(", ">("}:
            inner, nxt = _extract_balanced(script, i + 1, "(", ")")
            tokens.append(("PROCSUB", inner))
            i = max(nxt, i + 2)
            continue
        if ch in ";|&><()":
            tokens.append(("OP", ch))
            i += 1
            continue

        # Parse a composite word (handling quotes, escapes, ANSI-C, $(...), `...`)
        buf: list[str] = []
        while i < n:
            c = script[i]
            if c in " \t\r\n;|&<>()":
                break
            if c == "\\" and i + 1 < n:
                if script[i + 1] != "\n":
                    buf.append(script[i + 1])
                i += 2
                continue
            if c == "$" and i + 1 < n and script[i + 1] == "'":
                # ANSI-C string $'...'
                j = i + 2
                while j < n:
                    if script[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if script[j] == "'":
                        j += 1
                        break
                    j += 1
                buf.append(_decode_ansi_c_string(script[i:j]))
                i = j
                continue
            if c == "$" and i + 1 < n and script[i + 1] == "(":
                inner, nxt = _extract_balanced(script, i + 1, "(", ")")
                tokens.append(("SUBST", inner))
                buf.append(f"$({inner})")
                i = nxt
                continue
            if c == "`":
                j = i + 1
                while j < n and script[j] != "`":
                    if script[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    j += 1
                inner = script[i + 1 : j]
                tokens.append(("SUBST", inner))
                buf.append(f"`{inner}`")
                i = min(j + 1, n)
                continue
            if c == "'":
                j = i + 1
                while j < n and script[j] != "'":
                    j += 1
                buf.append(script[i + 1 : j])
                i = min(j + 1, n)
                continue
            if c == '"':
                j = i + 1
                while j < n and script[j] != '"':
                    if script[j] == "\\" and j + 1 < n:
                        nxt_c = script[j + 1]
                        if nxt_c in {'"', "\\", "$", "`"}:
                            buf.append(nxt_c)
                        else:
                            buf.append("\\" + nxt_c)
                        j += 2
                        continue
                    if script[j] == "$" and j + 1 < n and script[j + 1] == "(":
                        inner, nxt = _extract_balanced(script, j + 1, "(", ")")
                        tokens.append(("SUBST", inner))
                        buf.append(f"$({inner})")
                        j = nxt
                        continue
                    if script[j] == "`":
                        k = j + 1
                        while k < n and script[k] != "`":
                            k += 1
                        inner = script[j + 1 : k]
                        tokens.append(("SUBST", inner))
                        buf.append(f"`{inner}`")
                        j = min(k + 1, n)
                        continue
                    buf.append(script[j])
                    j += 1
                i = min(j + 1, n)
                continue
            buf.append(c)
            i += 1

        word = "".join(buf)
        if i == start_i:
            i += 1
            continue
        # Strip numeric fd prefix before redirection (e.g. `1>` or `2>>`)
        if word.isdigit() and i < n and script[i] in "><":
            continue
        tokens.append(("WORD", word))

    return tokens


def _fallback_parse_and_analyze(
    script: str,
    eff_cwd: str,
    state: _ASTAnalyzerState,
    source_context: str,
    depth: int,
    env_vars: dict[str, str],
) -> None:
    tokens = _fallback_tokenize_shell(script)
    # Split into list segments by `&&`, `||`, `;`, `&` (keep pipelines intact inside segments)
    segments: list[list[tuple[str, str]]] = []
    cur_seg: list[tuple[str, str]] = []
    for tok in tokens:
        if tok[0] == "OP" and tok[1] in {";", "&&", "||", "&"}:
            if cur_seg:
                segments.append(cur_seg)
                cur_seg = []
        else:
            cur_seg.append(tok)
    if cur_seg:
        segments.append(cur_seg)

    cur_cwd = eff_cwd
    local_env = dict(env_vars)
    pending_for: tuple[str, list[str]] | None = None

    for seg in segments:
        # Detect simple `for <var> in <v1> <v2> ...` header and `done` terminator
        seg_words = [v for k, v in seg if k == "WORD"]
        if len(seg_words) >= 4 and seg_words[0] == "for" and seg_words[2] == "in":
            pending_for = (seg_words[1], [_expand_vars_in_str(v, local_env) for v in seg_words[3:19]])
            continue
        if seg_words == ["done"]:
            pending_for = None
            continue

        # Strip leading `do` keyword inside `for ...; do ...; done`
        clean_seg = list(seg)
        if clean_seg and clean_seg[0] == ("WORD", "do"):
            clean_seg = clean_seg[1:]
        if not clean_seg:
            continue

        iter_envs = (
            [{**local_env, pending_for[0]: v} for v in pending_for[1]]
            if pending_for is not None
            else [local_env]
        )

        # Split segment into pipeline stages by `|` / `|&`
        stages: list[list[tuple[str, str]]] = []
        cur_stage: list[tuple[str, str]] = []
        for tok in clean_seg:
            if tok[0] == "OP" and tok[1] in {"|", "|&"}:
                if cur_stage:
                    stages.append(cur_stage)
                    cur_stage = []
            else:
                cur_stage.append(tok)
        if cur_stage:
            stages.append(cur_stage)

        for seg_env in iter_envs:
            pid = state.next_pipeline_id() if len(stages) > 1 else None
            saw_remote_fetch: str | None = None

            for pos, stage in enumerate(stages):
                argv: list[str] = []
                redirects: list[tuple[str, str]] = []
                substs: list[tuple[str, str]] = []
                i = 0
                while i < len(stage):
                    kind, val = stage[i]
                    if kind in {"SUBST", "PROCSUB"}:
                        substs.append((kind, val))
                        i += 1
                        continue
                    if kind == "OP":
                        if val in _WRITE_REDIRECT_OPS and i + 1 < len(stage) and stage[i + 1][0] == "WORD":
                            dest = _expand_vars_in_str(stage[i + 1][1], seg_env)
                            redirects.append((val, dest))
                            i += 2
                            continue
                        if val == ">&" and i + 1 < len(stage) and stage[i + 1][0] == "WORD":
                            dest = _expand_vars_in_str(stage[i + 1][1], seg_env)
                            if not dest.isdigit() and dest != "-":
                                redirects.append((val, dest))
                            i += 2
                            continue
                        # Never skip PROCSUB/SUBST after `<`/`<<<`; only skip WORD filename targets!
                        if val in {"<", "<<", "<<<", "<&"} and i + 1 < len(stage) and stage[i + 1][0] == "WORD":
                            i += 2
                            continue
                        i += 1
                        continue
                    # WORD
                    expanded = _expand_vars_in_str(val, seg_env)
                    if not argv:
                        m = _ENV_ASSIGN_RE.match(expanded)
                        if m:
                            seg_env[m.group(1)] = m.group(2)
                            if pending_for is None:
                                local_env[m.group(1)] = m.group(2)
                            i += 1
                            continue
                    argv.append(expanded)
                    i += 1

                unwrapped, _ = _unwrap_exec_wrappers(argv, cwd=cur_cwd)
                cmd_name = Path(unwrapped[0]).name if unwrapped else ""

                chdir_target = _extract_chdir_target(unwrapped)
                if chdir_target:
                    cur_cwd = _join_cwd(cur_cwd, chdir_target)

                if pid is not None:
                    if saw_remote_fetch is not None and cmd_name and _is_exec_sink_name(cmd_name):
                        state.add_finding(
                            "remote-exec-pipe",
                            f"Remote download-and-execute pipeline ({saw_remote_fetch} | {cmd_name}); manual password required.",
                            detail=f"{saw_remote_fetch} -> {cmd_name}",
                        )
                    if saw_remote_fetch is None and cmd_name and _is_remote_fetch_name(cmd_name):
                        saw_remote_fetch = cmd_name

                # Check substitutions into exec sinks and recurse into substitutions
                for skind, inner in substs:
                    if cmd_name and _is_exec_sink_name(cmd_name):
                        inner_toks = _fallback_tokenize_shell(inner)
                        for tk, tv in inner_toks:
                            if tk == "WORD" and _is_remote_fetch_name(Path(tv).name):
                                state.add_finding(
                                    "remote-exec-substitution",
                                    f"Remote download executed via {skind} into '{cmd_name}' ({Path(tv).name} -> {cmd_name}); manual password required.",
                                    detail=f"{Path(tv).name} -> {cmd_name}",
                                )
                                break
                    if depth < MAX_RECURSION_DEPTH:
                        _fallback_parse_and_analyze(
                            inner,
                            cur_cwd,
                            state,
                            source_context=f"{source_context}:{skind.lower()}",
                            depth=depth + 1,
                            env_vars=dict(seg_env),
                        )

                if argv or redirects:
                    state.inspect_command(
                        ASTCommand(
                            argv=argv,
                            cwd=cur_cwd,
                            redirects=redirects,
                            pipeline_id=pid,
                            pipeline_pos=pos if pid is not None else None,
                            source_context=source_context,
                        ),
                        depth=depth,
                    )


def _parse_and_analyze_shell(
    script: str,
    eff_cwd: str,
    state: _ASTAnalyzerState,
    *,
    source_context: str,
    depth: int,
    env_vars: dict[str, str],
    use_tree_sitter: bool,
) -> None:
    if not script.strip():
        return
    if use_tree_sitter:
        parser = _get_ts_parser()
        if parser is not None:
            tree = parser.parse(script.encode("utf-8", errors="replace"))
            _walk_ts_node(
                tree.root_node,
                state,
                cwd_box=[eff_cwd],
                env_vars=dict(env_vars),
                source_context=source_context,
                depth=depth,
            )
            return
    _fallback_parse_and_analyze(
        script,
        eff_cwd,
        state,
        source_context=source_context,
        depth=depth,
        env_vars=dict(env_vars),
    )


def _check_unicode_and_ansi_spoofing(req: dict[str, Any], state: _ASTAnalyzerState) -> None:
    """Hard-block invisible/BiDi Unicode spoofing and raw ANSI escapes in argv/metadata."""
    fields_to_scan: list[tuple[str, list[str]]] = [
        ("sudo_argv", [str(x) for x in (req.get("sudo_argv") or [])]),
        ("target_argv", [str(x) for x in (req.get("target_argv") or [])]),
        ("sudo_flags", [str(x) for x in (req.get("sudo_flags") or [])]),
        ("env_overrides", [str(x) for x in (req.get("env_overrides") or [])]),
        ("resolved_binary", [str(req.get("resolved_binary") or "")]),
        ("cwd", [str(req.get("cwd") or "")]),
    ]
    for field_name, items in fields_to_scan:
        for item in items:
            if not item:
                continue
            m_uni = _INVISIBLE_UNICODE_RE.search(item)
            if m_uni:
                cp = f"U+{ord(m_uni.group(0)):04X}"
                state.add_finding(
                    "unicode-spoofing",
                    f"Invisible/BiDi Unicode character ({cp}) in {field_name}; manual password required.",
                    detail=cp,
                )
            if _ANSI_ESCAPE_RE.search(item):
                state.add_finding(
                    "ansi-escape-spoofing",
                    f"Raw ANSI escape sequence detected in {field_name}; manual password required.",
                    detail=field_name,
                )

    for sc in req.get("script_snippets") or []:
        sc_path = str(sc.get("path") or "")
        if sc_path:
            if _INVISIBLE_UNICODE_RE.search(sc_path):
                state.add_finding(
                    "unicode-spoofing",
                    f"Invisible/BiDi Unicode character in script path {sc_path}; manual password required.",
                    detail="script_path",
                )
            if _ANSI_ESCAPE_RE.search(sc_path):
                state.add_finding(
                    "ansi-escape-spoofing",
                    f"Raw ANSI escape sequence in script path {sc_path}; manual password required.",
                    detail="script_path",
                )
        content = str(sc.get("content") or "")
        if content and _BIDI_OVERRIDE_RE.search(content):
            state.add_finding(
                "unicode-spoofing",
                f"BiDi Unicode override character detected in script {sc_path}; manual password required.",
                detail="script_bidi",
            )


def _detect_script_language(sc: dict[str, Any], target_argv: list[str]) -> str:
    path = str(sc.get("path") or "").lower()
    content = str(sc.get("content") or "")
    first_line = content.splitlines()[0].strip() if content else ""

    if path.endswith((".sh", ".bash", ".zsh", ".dash", ".ksh", ".ash")):
        return "shell"
    if path.endswith(".py"):
        return "python"
    if path.endswith(".pl"):
        return "perl"
    if path.endswith(".rb"):
        return "ruby"
    if path.endswith((".js", ".mjs", ".cjs")):
        return "node"

    if first_line.startswith("#!"):
        low = first_line.lower()
        if any(s in low for s in ("/sh", "bash", "dash", "zsh", "ksh", "ash")):
            return "shell"
        if "python" in low:
            return "python"
        if "perl" in low:
            return "perl"
        if "ruby" in low:
            return "ruby"
        if "node" in low:
            return "node"

    unwrapped, _ = _unwrap_exec_wrappers(target_argv)
    if unwrapped:
        cmd0 = Path(unwrapped[0]).name
        if cmd0 in _SHELL_NAMES:
            return "shell"
        if cmd0.startswith("python"):
            return "python"
        if cmd0.startswith("perl"):
            return "perl"
        if cmd0.startswith("ruby"):
            return "ruby"
        if cmd0 in {"node", "nodejs", "deno", "bun"}:
            return "node"

    return "shell"


def analyze_request_ast(
    req: dict[str, Any],
    policy: dict[str, Any] | None = None,
    *,
    use_tree_sitter: bool | None = None,
) -> ASTAnalysis:
    """Run full Stage 0.5 AST decomposition, write-sink, destructive-rm, dataflow, and spoofing checks."""
    _ = policy  # reserved for future non-overridable extensions
    ts_enabled = TREE_SITTER_AVAILABLE if use_tree_sitter is None else (use_tree_sitter and TREE_SITTER_AVAILABLE)
    backend = "tree-sitter" if ts_enabled else "python-fallback"
    state = _ASTAnalyzerState(backend=backend)

    # 1. Invisible/BiDi Unicode & raw ANSI escape hard-blocks
    _check_unicode_and_ansi_spoofing(req, state)

    target_argv: list[str] = [str(x) for x in (req.get("target_argv") or [])]
    eff_cwd = _effective_cwd_from_req(req)

    # 2. Inspect top-level target_argv (and recursively parse `bash -c`, `sh -c`, etc.)
    if target_argv:
        state.inspect_command(
            ASTCommand(argv=target_argv, cwd=eff_cwd, source_context="argv"),
            depth=0,
        )

    # 3. Inspect script snippet contents via Bash AST or interpreter write-sink analysis
    for sc in req.get("script_snippets") or []:
        content = str(sc.get("content") or "")
        if not content or any(content.startswith(p) for p in _SCRIPT_SKIP_PREFIXES):
            continue
        # Strip trailing truncation marker so tree-sitter doesn't choke on it
        clean_content = content.replace("\n... [TRUNCATED]", "")
        # Strip leading UTF-8 BOM from script file content if present
        if clean_content.startswith("\ufeff"):
            clean_content = clean_content[1:]
        sc_path = str(sc.get("path") or "<script>")
        lang = _detect_script_language(sc, target_argv)
        if lang == "shell":
            _parse_and_analyze_shell(
                clean_content,
                eff_cwd,
                state,
                source_context=f"script:{sc_path}",
                depth=1,
                env_vars={},
                use_tree_sitter=ts_enabled,
            )
        else:
            for wtool, cand, ppath in _check_interpreter_code_writes(lang, clean_content, eff_cwd):
                state.analysis.write_sinks.append({
                    "tool": wtool,
                    "target": cand,
                    "matched_persistence": ppath,
                })
                state.add_finding(
                    "write-sink-persistence",
                    f"Script ({sc_path}) {lang} write targets persistence path {ppath}; manual password required.",
                    detail=cand,
                )

    return state.analysis


def check_ast_guard(
    req: dict[str, Any],
    policy: dict[str, Any] | None = None,
    *,
    use_tree_sitter: bool | None = None,
) -> dict[str, Any] | None:
    """Stage 0.5 guard entry point. Returns a DENY verdict dict if blocked, or None."""
    return analyze_request_ast(req, policy, use_tree_sitter=use_tree_sitter).decision
