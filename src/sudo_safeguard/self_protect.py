"""Stage 0 deterministic self-protection and security hard-blocks for sudo-safeguard.

Runs in <1 ms before any ML model and cannot be bypassed via prompt injection.
Protects sudo-safeguard binaries/config/logs, PAM and sudoers stacks, blocks dangerous
environment injections, chroot escapes, sudoedit of auth/persistence paths,
symlink/world-writable/NUL-byte scripts, and wrapper-hidden evasion attempts.
"""

from __future__ import annotations

import fnmatch
import os
import posixpath
import re
import shlex
import stat
from pathlib import Path
from typing import Any

from sudo_safeguard.ast_guard import check_ast_guard
from sudo_safeguard.policy import DEFAULT_PROTECTED_PATHS

SELF_PROTECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|[\s/='\":;])sudo[-_](?:safe)?guard(\.service|d|-?ctl|_|\b)", re.IGNORECASE),
    re.compile(r"pam_sudo_safeguard", re.IGNORECASE),
    re.compile(r"(^|[\s/='\":;])visudo(\.ws|-rs)?(\s|$|['\";&|])"),
    re.compile(r"90-sudo-safeguard", re.IGNORECASE),
)

# Extra sensitive authentication / persistence paths blocked specifically for sudoedit / -e
SUDOEDIT_EXTRA_PROTECTED_PATHS: tuple[str, ...] = (
    "/etc/shadow",
    "/etc/gshadow",
    "/etc/passwd",
    "/etc/group",
    "/etc/nsswitch.conf",
    "/etc/security",
    "/etc/polkit-1",
    "/etc/crontab",
    "/etc/cron.d",
    "/etc/ssh/sshd_config",
    "/root/.ssh",
    "/etc/systemd/system",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/apt/apt.conf.d",
    "/etc/udev/rules.d",
)

# Env vars that are ALWAYS hard-blocked when injected or explicitly preserved
ALWAYS_BLOCKED_ENV_VARS: frozenset[str] = frozenset({
    "LD_PRELOAD",
    "LD_AUDIT",
    "LD_DYNAMIC_WEAK",
    "LD_ORIGIN_PATH",
    "LD_PROFILE",
    "LD_SHOW_AUXV",
    "LD_USE_LOAD_BIAS",
    "GCONV_PATH",
    "GLIBC_TUNABLES",
    "BASH_ENV",
    "ENV",
    "ZDOTDIR",
    "CDPATH",
    "PROMPT_COMMAND",
    "IFS",
    "SHELLOPTS",
    "PS4",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "PERL5OPT",
    "RUBYOPT",
    "NODE_OPTIONS",
    "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS",
    "SYSTEMD_PAGER",
    "PAGER",
    "EDITOR",
    "VISUAL",
    "SUDO_EDITOR",
})

# Path-list env vars blocked if explicitly preserved (--preserve-env=VAR) OR containing untrusted entries
PATH_LIST_ENV_VARS: frozenset[str] = frozenset({
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PERL5LIB",
    "PERLLIB",
    "RUBYLIB",
    "NODE_PATH",
})

TRUSTED_LIB_PREFIXES: tuple[str, ...] = (
    "/usr/lib",
    "/usr/lib64",
    "/lib",
    "/lib64",
    "/usr/local/lib",
    "/usr/local/lib64",
)

TRUSTED_BIN_PREFIXES: tuple[str, ...] = (
    "/usr/local/sbin",
    "/usr/local/bin",
    "/usr/sbin",
    "/usr/bin",
    "/sbin",
    "/bin",
)

ALL_MONITORED_ENV_VARS: frozenset[str] = ALWAYS_BLOCKED_ENV_VARS | PATH_LIST_ENV_VARS | frozenset({"PATH"})

_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_INLINE_DANGEROUS_ENV_RE = re.compile(
    r"(?:^|[\s;&|(`'\"])("
    + "|".join(sorted(ALL_MONITORED_ENV_VARS))
    + r")=(?:'([^']*)'|\"([^\"]*)\"|([^\s;&|)`'\"]*))"
)
_PATH_TOKEN_RE = re.compile(r"(?:^|[\s'\"=:;,<>|&()])((?:/|\.\.?/)[^\s'\"=:;,<>|&()]+)")
_COMPOUND_DELIM_RE = re.compile(r"[\s;&|<>()'\"]+")
_COUNT_ARG_RE = re.compile(r"^[+-]?\d+[bkmgtBKMGTP]?$")

# Strictly per-tool allowlisted flags for read-only /var/log/sudo-safeguard/* inspection (reject unknown flags)
_READONLY_TOOL_SPECS: dict[str, dict[str, Any]] = {
    "cat": {
        "bool": frozenset({
            "-A", "--show-all", "-b", "--number-nonblank", "-e", "-E", "--show-ends",
            "-n", "--number", "-s", "--squeeze-blank", "-t", "-T", "--show-tabs",
            "-u", "-v", "--show-nonprinting",
        }),
        "arg": frozenset(),
        "eq_prefixes": (),
    },
    "head": {
        "bool": frozenset({"-q", "--quiet", "--silent", "-v", "--verbose", "-z", "--zero-terminated"}),
        "arg": frozenset({"-n", "--lines", "-c", "--bytes"}),
        "eq_prefixes": ("--lines=", "--bytes="),
        "attached_count": ("-n", "-c"),
    },
    "tail": {
        "bool": frozenset({
            "-f", "--follow", "-F", "-q", "--quiet", "--silent", "-v", "--verbose",
            "-z", "--zero-terminated",
        }),
        "arg": frozenset({"-n", "--lines", "-c", "--bytes"}),
        "eq_prefixes": ("--lines=", "--bytes=", "--follow="),
        "attached_count": ("-n", "-c"),
    },
    "ls": {
        "bool": frozenset({
            "-l", "-a", "--all", "-A", "--almost-all", "-h", "--human-readable",
            "-t", "-r", "--reverse", "-S", "-1", "-d", "--directory",
            "-n", "--numeric-uid-gid", "-F", "--classify", "--full-time",
        }),
        "arg": frozenset(),
        "eq_prefixes": ("--time-style=", "--sort=", "--color="),
    },
    "stat": {
        "bool": frozenset({"-t", "--terse"}),
        "arg": frozenset({"-c", "--format", "--printf"}),
        "eq_prefixes": ("--format=", "--printf="),
    },
    "grep": {
        "bool": frozenset({
            "-i", "--ignore-case", "-v", "--invert-match", "-n", "--line-number",
            "-c", "--count", "-E", "--extended-regexp", "-F", "--fixed-strings",
            "-w", "--word-regexp", "-x", "--line-regexp", "-q", "--quiet", "--silent",
            "-h", "--no-filename", "-H", "--with-filename", "-l", "--files-with-matches",
        }),
        "arg": frozenset({"-e", "--regexp", "-m", "--max-count", "-A", "--after-context", "-B", "--before-context", "-C", "--context"}),
        "eq_prefixes": ("--regexp=", "--max-count=", "--after-context=", "--before-context=", "--context=", "--color="),
    },
}

_SYSTEMCTL_SAFE_SUBCMDS = frozenset({"status", "is-active", "is-enabled", "show"})
_SYSTEMCTL_SAFE_FLAGS = frozenset({
    "--no-pager", "-l", "--full", "-q", "--quiet", "--value", "--no-legend",
})
_SYSTEMCTL_ARG_FLAGS = frozenset({"-n", "--lines", "-p", "--property"})
_JOURNALCTL_SAFE_FLAGS = frozenset({
    "--no-pager", "-f", "--follow", "-e", "--pager-end", "-r", "--reverse",
    "-q", "--quiet", "--no-hostname", "--utc", "-x", "--catalog",
})
_JOURNALCTL_ARG_FLAGS = frozenset({
    "-u", "--unit", "-n", "--lines", "-p", "--priority", "-o", "--output",
    "--since", "--until", "-g", "--grep",
})


def _deny(reason: str, rule: str = "self-protect") -> dict[str, Any]:
    return {
        "verdict": "DENY",
        "risk": "critical",
        "reason": reason,
        "source": f"self-protect:{rule}",
        "stage": "self_protect",
    }


def _join_cwd(cur_cwd: str, chdir_val: str) -> str:
    if not chdir_val:
        return cur_cwd
    if chdir_val.startswith("/"):
        return posixpath.normpath(chdir_val)
    if cur_cwd:
        return posixpath.normpath(posixpath.join(cur_cwd, chdir_val))
    return posixpath.normpath(chdir_val)


def unwrap_command_wrappers(argv: list[str], cwd: str = "") -> tuple[list[str], str, list[str]]:
    """Peel off execution wrappers (`env`, `nice`, `nohup`, `timeout`, `busybox`, etc.).

    Returns `(unwrapped_argv, effective_cwd, discovered_env_assignments)`, propagating
    `env -C/--chdir`, attached `-S`/`--split-string`, and `VAR=val` assignments cleanly.
    """
    cur = list(argv)
    eff_cwd = posixpath.normpath(cwd) if cwd else ""
    envs: list[str] = []

    for _ in range(8):
        if not cur:
            break
        base = Path(cur[0]).name

        if base == "env":
            tokens = cur[1:]
            idx = 0
            # Guard against recursive -S loops
            split_budget = 4
            while idx < len(tokens):
                tok = tokens[idx]
                if tok == "--":
                    idx += 1
                    break

                # Long env options
                if tok.startswith("--"):
                    if tok == "--chdir":
                        if idx + 1 < len(tokens):
                            eff_cwd = _join_cwd(eff_cwd, tokens[idx + 1])
                            idx += 2
                        else:
                            idx += 1
                        continue
                    if tok.startswith("--chdir="):
                        eff_cwd = _join_cwd(eff_cwd, tok.split("=", 1)[1])
                        idx += 1
                        continue
                    if tok == "--split-string" and split_budget > 0:
                        split_budget -= 1
                        if idx + 1 < len(tokens):
                            raw_s = tokens[idx + 1]
                            try:
                                expanded = shlex.split(raw_s)
                            except ValueError:
                                expanded = raw_s.split()
                            tokens = [*expanded, *tokens[idx + 2 :]]
                            idx = 0
                            continue
                        idx += 1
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

                # Short env options (supports clusters & attached values like `-C/tmp`, `-SLD_PRELOAD=...`, `-iC /tmp`)
                if tok.startswith("-") and tok != "-":
                    cluster = tok[1:]
                    j = 0
                    restarted = False
                    while j < len(cluster):
                        ch = cluster[j]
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
                            rest = cluster[j + 1 :]
                            if not rest and idx + 1 < len(tokens):
                                idx += 1
                            break
                        j += 1
                    if not restarted:
                        idx += 1
                    continue

                if _ENV_ASSIGN_RE.match(tok):
                    envs.append(tok)
                    idx += 1
                    continue

                break

            cur = tokens[idx:]
            continue

        if base in {"nohup", "setsid", "time"}:
            i = 1
            while i < len(cur) and cur[i].startswith("-"):
                if cur[i] == "--":
                    i += 1
                    break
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
                i += 1  # skip duration positional arg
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

        break

    return cur, eff_cwd, envs


def _is_trusted_path_list(value: str, trusted_prefixes: tuple[str, ...]) -> bool:
    """Return True iff every colon-separated component is an absolute normalized trusted prefix."""
    if not value:
        return False
    for raw_part in value.split(":"):
        # Empty component (e.g. ":/usr/lib" or "/usr/lib:") means current working directory -> untrusted!
        if not raw_part or not raw_part.startswith("/"):
            return False
        if ".." in raw_part.split("/"):
            return False
        norm = posixpath.normpath(raw_part)
        if not any(norm == p or norm.startswith(p + "/") for p in trusted_prefixes):
            return False
    return True


def is_dangerous_env_assignment(name: str, value: str) -> bool:
    """Return True if assigning `name=value` is a dangerous environment injection."""
    if name in ALWAYS_BLOCKED_ENV_VARS:
        return True
    if name in PATH_LIST_ENV_VARS:
        return not _is_trusted_path_list(value, TRUSTED_LIB_PREFIXES)
    if name == "PATH":
        return not _is_trusted_path_list(value, TRUSTED_BIN_PREFIXES)
    return False


def _extract_chdir_from_flags(sudo_flags: list[str]) -> str | None:
    i = 0
    n = len(sudo_flags)
    last_chdir: str | None = None
    while i < n:
        f = sudo_flags[i]
        if f in {"-D", "--chdir"} and i + 1 < n:
            last_chdir = sudo_flags[i + 1]
            i += 2
            continue
        if f.startswith("--chdir="):
            last_chdir = f.split("=", 1)[1]
        elif f.startswith("-D") and len(f) > 2:
            last_chdir = f[2:]
        i += 1
    return last_chdir


def _effective_cwd(req: dict[str, Any]) -> str:
    cwd = str(req.get("cwd") or "")
    chdir_val = _extract_chdir_from_flags(req.get("sudo_flags") or [])
    if chdir_val:
        return _join_cwd(cwd, chdir_val)
    return posixpath.normpath(cwd) if cwd else ""


def _has_flag(sudo_flags: list[str], short_flag: str, long_prefix: str) -> bool:
    for f in sudo_flags:
        if f == short_flag or f == long_prefix or f.startswith(long_prefix + "="):
            return True
    return False


def _preserved_env_names(sudo_flags: list[str]) -> list[str]:
    names: list[str] = []
    for f in sudo_flags:
        if f.startswith("--preserve-env="):
            raw_list = f.split("=", 1)[1]
            for item in raw_list.split(","):
                item = item.strip()
                if item:
                    names.append(item)
    return names


def _check_dangerous_env(req: dict[str, Any], wrapper_envs: list[str]) -> dict[str, Any] | None:
    sudo_flags: list[str] = req.get("sudo_flags") or []
    env_overrides: list[str] = req.get("env_overrides") or []
    target_argv: list[str] = req.get("target_argv") or []

    # 1. Explicit --preserve-env=VAR1,VAR2 naming any monitored variable (caller controls value!)
    for var in _preserved_env_names(sudo_flags):
        if var in ALL_MONITORED_ENV_VARS:
            return _deny(
                f"Dangerous environment preservation (--preserve-env={var}); manual password required.",
                rule="dangerous-env",
            )

    # 2. Explicit env_overrides (CLI VAR=val, /proc/<ppid>/environ under -E) + unwrapped `env` wrapper assignments
    for item in [*env_overrides, *wrapper_envs]:
        m = _ENV_ASSIGN_RE.match(item)
        if not m:
            continue
        name, val = m.group(1), m.group(2)
        if is_dangerous_env_assignment(name, val):
            return _deny(
                f"Dangerous environment override ({name}); manual password required.",
                rule="dangerous-env",
            )

    # 3. Inline dangerous env assignments in target_argv tokens (e.g. `bash -c "PATH=/tmp/evil:$PATH ..."`)
    for tok in target_argv:
        for m in _INLINE_DANGEROUS_ENV_RE.finditer(tok):
            name = m.group(1)
            val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
            if is_dangerous_env_assignment(name, val):
                return _deny(
                    f"Command injects dangerous environment variable ({name}); manual password required.",
                    rule="dangerous-env",
                )

    return None


def _normalize_candidate_paths(token: str, eff_cwd: str) -> list[str]:
    """Expand a CLI token (including compound shell strings) into normalized absolute paths + realpaths."""
    results: list[str] = []
    cleaned = token.strip().strip("'\"")
    if not cleaned:
        return results

    parts: list[str] = [cleaned]
    if "=" in cleaned:
        rhs = cleaned.split("=", 1)[1].strip("'\"")
        if rhs:
            parts.append(rhs)

    # Extract explicit path-like tokens (e.g. inside `bash -c "cat /etc/pam.d/sudo"`)
    for m in _PATH_TOKEN_RE.finditer(cleaned):
        parts.append(m.group(1))

    # Also tokenize compound shell strings (whitespace / redirections / separators) to catch
    # relative targets like `sudo -D /etc bash -c "rm -rf pam.d/sudo"` or `echo x > ld.so.preload`
    if _COMPOUND_DELIM_RE.search(cleaned):
        for sub in _COMPOUND_DELIM_RE.split(cleaned):
            sub = sub.strip()
            if not sub or sub.startswith("-"):
                continue
            parts.append(sub)
            if "=" in sub:
                rhs = sub.split("=", 1)[1].strip()
                if rhs:
                    parts.append(rhs)

    seen: set[str] = set()
    for part in parts:
        if not part:
            continue
        if part.startswith("/"):
            norm = posixpath.normpath(part)
        elif eff_cwd and not part.startswith("-"):
            norm = posixpath.normpath(posixpath.join(eff_cwd, part))
        else:
            continue

        if norm not in seen:
            seen.add(norm)
            results.append(norm)

        # Follow symlinks on disk to catch `ln -s /etc/pam.d/sudo /tmp/x && sudo tee /tmp/x`
        if not any(ch in norm for ch in "*?["):
            try:
                if os.path.lexists(norm):
                    real = os.path.realpath(norm)
                    if real not in seen:
                        seen.add(real)
                        results.append(real)
            except OSError:
                pass

    return results


def _path_matches_protected(candidate: str, protected: str) -> bool:
    prot = posixpath.normpath(protected)
    cand = posixpath.normpath(candidate)

    if cand == prot or cand.startswith(prot + "/"):
        return True

    # Prefix family protection for /etc/sudoers* and /etc/pam.d/sudo*
    if prot in {"/etc/sudoers", "/etc/pam.d/sudo"} and cand.startswith(prot):
        return True

    # Segment-wise glob bypass detection (catches /etc/p?m.d/sudo, /et?/pam.d/sudo,
    # /opt/sudo-g*/policy.json, /etc/p[a]m.d/sudo, /etc/sudoe?s) while avoiding false
    # positives on bare catch-alls like `ls /var/log/*`.
    if any(ch in cand for ch in "*?["):
        cand_segs = [s for s in cand.split("/") if s]
        prot_segs = [s for s in prot.split("/") if s]
        if len(cand_segs) >= len(prot_segs) and prot_segs:
            # Skip bare directory-listing wildcards like `/var/log/*` matching `/var/log/sudo-safeguard`
            if len(cand_segs) == len(prot_segs) and cand_segs[-1] in {"*", "**"}:
                return False
            if all(fnmatch.fnmatchcase(p_seg, c_seg) for p_seg, c_seg in zip(prot_segs, cand_segs, strict=False)):
                return True

    return False


def _parse_strict_readonly_paths(cmd0: str, target_argv: list[str]) -> list[str] | None:
    """Strictly validate per-tool flags for read-only /var/log/sudo-safeguard/* inspection.

    Returns list of path arguments if every flag is explicitly allowlisted, or None on any unknown/unsafe flag.
    """
    spec = _READONLY_TOOL_SPECS.get(cmd0)
    if spec is None:
        return None

    bool_flags: frozenset[str] = spec["bool"]
    arg_flags: frozenset[str] = spec["arg"]
    eq_prefixes: tuple[str, ...] = spec["eq_prefixes"]
    attached_count: tuple[str, ...] = spec.get("attached_count", ())
    single_bool_chars = {f[1] for f in bool_flags if len(f) == 2 and f.startswith("-")}

    path_args: list[str] = []
    grep_has_pattern = False
    i = 1
    n = len(target_argv)

    while i < n:
        tok = target_argv[i]
        if tok == "--":
            rem = target_argv[i + 1 :]
            if cmd0 == "grep" and not grep_has_pattern:
                if not rem:
                    return None
                path_args.extend(rem[1:])
            else:
                path_args.extend(rem)
            break

        if tok.startswith("-") and tok != "-":
            if tok in bool_flags:
                i += 1
                continue
            if tok in arg_flags:
                if i + 1 >= n:
                    return None
                if cmd0 == "grep" and tok in {"-e", "--regexp"}:
                    grep_has_pattern = True
                i += 2
                continue
            if any(tok.startswith(p) for p in eq_prefixes):
                if cmd0 == "grep" and tok.startswith("--regexp="):
                    grep_has_pattern = True
                i += 1
                continue
            # Attached count form for head/tail like `-n20` or `-c100`
            if attached_count and any(
                tok.startswith(p) and len(tok) > len(p) and _COUNT_ARG_RE.match(tok[len(p) :])
                for p in attached_count
            ):
                i += 1
                continue
            # Clustered single-char boolean flags (e.g. `ls -la`, `grep -in`)
            if not tok.startswith("--") and len(tok) > 2 and all(ch in single_bool_chars for ch in tok[1:]):
                i += 1
                continue
            # Reject ANY unknown or unsafe flag
            return None

        if cmd0 == "grep" and not grep_has_pattern:
            grep_has_pattern = True
            i += 1
            continue

        path_args.append(tok)
        i += 1

    return path_args if path_args else None


def _is_readonly_exempt(req: dict[str, Any], eff_cwd: str) -> bool:
    """Strictly check if a command is a safe, non-interactive read-only inspection of sudo-safeguard status/logs."""
    sudo_flags: list[str] = req.get("sudo_flags") or []
    env_overrides: list[str] = req.get("env_overrides") or []
    target_argv: list[str] = req.get("target_argv") or []
    resolved_binary = str(req.get("resolved_binary") or "")

    if not target_argv:
        return False
    if env_overrides or req.get("stdin_is_pipe") or req.get("script_snippets"):
        return False
    if any(
        _has_flag(sudo_flags, sf, lf)
        for sf, lf in (("-E", "--preserve-env"), ("-R", "--chroot"), ("-e", "--edit"), ("-i", "--login"), ("-s", "--shell"))
    ):
        return False

    cmd0 = Path(target_argv[0]).name
    bin0 = Path(resolved_binary).name if resolved_binary else cmd0
    if cmd0 != bin0:
        return False

    # 1. `systemctl status|is-active|is-enabled|show sudo-safeguard(.service)` with safe flags only
    if cmd0 == "systemctl" and len(target_argv) >= 3:
        args = target_argv[1:]
        subcmd: str | None = None
        units: list[str] = []
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in _SYSTEMCTL_SAFE_FLAGS:
                i += 1
                continue
            if tok in _SYSTEMCTL_ARG_FLAGS:
                if i + 1 >= len(args):
                    return False
                i += 2
                continue
            if any(tok.startswith(f + "=") for f in ("--lines", "--property")):
                i += 1
                continue
            if tok.startswith("-"):
                return False
            if subcmd is None:
                if tok not in _SYSTEMCTL_SAFE_SUBCMDS:
                    return False
                subcmd = tok
            else:
                units.append(tok)
            i += 1
        return subcmd is not None and len(units) == 1 and units[0] in {"sudo-safeguard", "sudo-safeguard.service"}

    # 2. `journalctl -u sudo-safeguard(.service)` with safe flags only
    if cmd0 == "journalctl":
        args = target_argv[1:]
        saw_unit = False
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in _JOURNALCTL_SAFE_FLAGS:
                i += 1
                continue
            if tok in _JOURNALCTL_ARG_FLAGS:
                if i + 1 >= len(args):
                    return False
                val = args[i + 1]
                if tok in {"-u", "--unit"}:
                    if val not in {"sudo-safeguard", "sudo-safeguard.service"}:
                        return False
                    saw_unit = True
                i += 2
                continue
            if tok.startswith("--unit="):
                val = tok.split("=", 1)[1]
                if val not in {"sudo-safeguard", "sudo-safeguard.service"}:
                    return False
                saw_unit = True
                i += 1
                continue
            if any(tok.startswith(f + "=") for f in ("--lines", "--priority", "--output", "--since", "--until", "--grep")):
                i += 1
                continue
            return False
        return saw_unit

    # 3. Strictly non-interactive read-only utilities targeting ONLY /var/log/sudo-safeguard/*
    if cmd0 in _READONLY_TOOL_SPECS:
        path_args = _parse_strict_readonly_paths(cmd0, target_argv)
        if not path_args:
            return False
        for raw_p in path_args:
            cands = _normalize_candidate_paths(raw_p, eff_cwd)
            if not cands:
                return False
            for cand in cands:
                if not (cand == "/var/log/sudo-safeguard" or cand.startswith("/var/log/sudo-safeguard/")):
                    return False
        return True

    return False


_USER_WRITABLE_SCRIPT_PREFIXES: tuple[str, ...] = (
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/home",
)


def _is_script_in_user_writable_dir(script_path: str) -> bool:
    """Return True if `script_path` resides in a user-writable or non-root-owned directory."""
    if not script_path or not script_path.startswith("/"):
        return True
    norm_parent = posixpath.normpath(posixpath.dirname(script_path))
    for prefix in _USER_WRITABLE_SCRIPT_PREFIXES:
        if norm_parent == prefix or norm_parent.startswith(prefix + "/"):
            return True

    # Walk parent and ancestors on disk to detect non-root-owned or world/non-root-group writable dirs
    cur = norm_parent
    visited: set[str] = set()
    while cur and cur not in visited:
        visited.add(cur)
        try:
            st = os.stat(cur)
            if st.st_uid != 0:
                return True
            if st.st_mode & stat.S_IWOTH:
                return True
            if (st.st_mode & stat.S_IWGRP) and st.st_gid != 0:
                return True
        except OSError:
            pass
        parent = posixpath.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return False


def check_self_protection(
    req: dict[str, Any],
    policy: dict[str, Any],
    *,
    include_ast: bool = True,
) -> dict[str, Any] | None:
    """Deterministic Stage 0 (+ optional Stage 0.5 AST) security guard.

    Returns a DENY verdict dict if blocked, or None to continue to subsequent stages.
    """
    sudo_flags: list[str] = req.get("sudo_flags") or []
    target_argv: list[str] = req.get("target_argv") or []
    sudo_argv: list[str] = req.get("sudo_argv") or []
    resolved_binary = str(req.get("resolved_binary") or "")
    snippets: list[dict[str, Any]] = req.get("script_snippets") or []
    base_cwd = _effective_cwd(req)

    # 0. Empty target_argv must always fail closed
    if not target_argv:
        return _deny("Empty target command; manual password required.", rule="empty-target")

    # 1. Hard-block chroot (-R / --chroot): caller can substitute arbitrary binaries inside fake rootfs
    if _has_flag(sudo_flags, "-R", "--chroot"):
        return _deny("sudo chroot (-R/--chroot) cannot be auto-approved; manual password required.", rule="chroot")

    # Unwrap execution wrappers (`env -C`, `env -S`, `nice`, `timeout`, etc.) for accurate CWD & env auditing
    unwrapped_argv, eff_cwd, wrapper_envs = unwrap_command_wrappers(target_argv, cwd=base_cwd)

    # 2. Hard-block dangerous environment variable injections (CLI, --preserve-env, wrapped env, inline)
    env_block = _check_dangerous_env(req, wrapper_envs)
    if env_block is not None:
        return env_block

    # 3. Hard-block symlink, world-writable, non-regular, NUL-byte, or optionally untrusted-owner script targets
    deny_untrusted_owner = bool(policy.get("deny_untrusted_script_owner", False))
    for sc in snippets:
        sc_path = str(sc.get("path", "<script>"))
        if sc.get("is_symlink"):
            return _deny(
                f"Refused symlink script target {sc_path} (O_NOFOLLOW); manual password required.",
                rule="symlink-script",
            )
        if sc.get("world_writable"):
            return _deny(
                f"Refused world-writable script target {sc_path}; manual password required.",
                rule="world-writable-script",
            )
        content = str(sc.get("content", ""))
        if content.startswith("[NON-REGULAR FILE"):
            return _deny(
                f"Refused non-regular script file {sc_path}; manual password required.",
                rule="non-regular-script",
            )
        if content.startswith("[NUL BYTES DETECTED]"):
            return _deny(
                f"Refused script containing embedded NUL bytes {sc_path}; manual password required.",
                rule="nul-byte-script",
            )
        if deny_untrusted_owner:
            owner_uid = sc.get("owner_uid", -1)
            untrusted_flag = bool(sc.get("untrusted_owner", owner_uid != 0))
            if owner_uid != 0 or untrusted_flag:
                return _deny(
                    f"Refused script not owned by root ({sc_path}, uid={owner_uid}); manual password required.",
                    rule="untrusted-script-owner",
                )
            if _is_script_in_user_writable_dir(sc_path):
                return _deny(
                    f"Refused script in user-writable directory ({sc_path}); manual password required.",
                    rule="untrusted-script-dir",
                )

    # 4. Strict read-only inspection exemption (only exempts Stage 0 protected-path/pattern checks, NOT Stage 0.5)
    if _is_readonly_exempt(req, eff_cwd):
        return check_ast_guard(req, policy) if include_ast else None

    # Merge immutable defaults with policy protected_paths
    protected_paths = list(dict.fromkeys([*DEFAULT_PROTECTED_PATHS, *(policy.get("protected_paths") or [])]))

    # 5. Hard-block sudoedit / sudo -e targeting protected or authentication/persistence paths
    is_sudoedit = (
        _has_flag(sudo_flags, "-e", "--edit")
        or (bool(target_argv) and Path(target_argv[0]).name == "sudoedit")
        or (bool(sudo_argv) and Path(sudo_argv[0]).name == "sudoedit")
    )
    if is_sudoedit:
        edit_targets = target_argv[1:] if target_argv and Path(target_argv[0]).name == "sudoedit" else target_argv
        sudoedit_protected = list(dict.fromkeys([*protected_paths, *SUDOEDIT_EXTRA_PROTECTED_PATHS]))
        for raw_target in edit_targets:
            if raw_target == "--":
                continue
            for cand in _normalize_candidate_paths(raw_target, eff_cwd):
                for prot in sudoedit_protected:
                    if _path_matches_protected(cand, prot):
                        return _deny(
                            f"sudoedit targeting protected authentication/system path {prot}; manual password required.",
                            rule="sudoedit-protected",
                        )

    # 6. Canonicalized path checks across target_argv, unwrapped_argv, resolved_binary, and script snippet paths
    tokens_to_check: list[str] = [*target_argv, *unwrapped_argv]
    if resolved_binary:
        tokens_to_check.append(resolved_binary)
    for sc in snippets:
        if sc.get("path"):
            tokens_to_check.append(str(sc["path"]))

    for tok in tokens_to_check:
        for cand in _normalize_candidate_paths(tok, eff_cwd):
            for prot in protected_paths:
                if _path_matches_protected(cand, prot):
                    return _deny(
                        f"Command references protected path {prot}; manual password required.",
                        rule="protected-path",
                    )

    # 7. Substring & regex checks across combined argv, resolved_binary, and script contents
    scripts_text = "\n".join(str(sc.get("content", "")) for sc in snippets)
    combined = "\n".join([
        " ".join(target_argv),
        " ".join(unwrapped_argv),
        resolved_binary,
        scripts_text,
    ])

    for prot in protected_paths:
        if prot in combined:
            return _deny(
                f"Command or script references protected path {prot}; manual password required.",
                rule="protected-path",
            )

    for pat in SELF_PROTECT_PATTERNS:
        if pat.search(combined):
            return _deny(
                "Command targets sudo-safeguard service, config, or sudoers tooling; manual password required.",
                rule="self-protect-pattern",
            )

    # Stage 0.5: Bash AST decomposer, write-sink, destructive-rm, remote-exec & Unicode/ANSI spoofing guard
    if include_ast:
        return check_ast_guard(req, policy)

    return None
