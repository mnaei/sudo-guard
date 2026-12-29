"""Root-owned PAM exec helper for sudo-safeguard v1.0.

Invoked by `/etc/pam.d/sudo` via:
    auth sufficient pam_exec.so quiet /opt/sudo-safeguard/pam_sudo_safeguard_helper.py

Exit 0  -> PAM `sufficient` succeeds (password skipped).
Exit 1  -> PAM falls through to standard password authentication.
Always fails closed on any error, parse ambiguity, or timeout so users are never locked out.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import posixpath
import pwd
import re
import shutil
import socket
import stat
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sudo_safeguard.human_context import (
    build_human_context,
    format_desktop_notification,
    format_tty_banner,
    write_tty_banner,
)
from sudo_safeguard.policy import (
    DEFAULT_POLICY_PATH,
    DEFAULT_SOCKET_PATH,
    load_policy,
    user_allowed_by_policy,
)
from sudo_safeguard.schema import SCHEMA_VERSION
from sudo_safeguard.self_protect import (
    ALL_MONITORED_ENV_VARS,
    is_dangerous_env_assignment,
    unwrap_command_wrappers,
)

SECURE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
MAX_HASH_BYTES = 1_048_576  # 1 MiB cap for full-file SHA-256 hashing
MAX_SCRIPT_SCAN_ARGS = 64

# Short flags that consume a required argument (supports both `-u root` and `-uroot` / `-Eu root`)
SUDO_SHORT_ARG_FLAGS: frozenset[str] = frozenset({
    "C", "D", "R", "T", "U", "g", "p", "r", "t", "u",
})
SUDO_SHORT_BOOL_FLAGS: frozenset[str] = frozenset({
    "A", "B", "E", "H", "K", "P", "S", "V", "b", "e", "h", "i", "k", "l", "n", "s", "v",
})
SUDO_LONG_ARG_FLAGS: frozenset[str] = frozenset({
    "--user", "--group", "--host", "--prompt", "--chdir", "--chroot",
    "--command-timeout", "--close-from", "--other-user", "--role", "--type",
})
SUDO_LONG_BOOL_FLAGS: frozenset[str] = frozenset({
    "--askpass", "--background", "--bell", "--edit", "--help", "--login",
    "--non-interactive", "--reset-timestamp", "--remove-timestamp", "--set-home",
    "--shell", "--stdin", "--validate", "--version", "--list", "--preserve-groups",
    "--preserve-env",
})

_ENV_ASSIGN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)

_SHELL_INTERPRETERS = frozenset({
    "sh", "bash", "dash", "zsh", "ksh", "mksh", "ash", "csh", "tcsh", "fish",
})
_INTERPRETER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:sh|bash|dash|zsh|ksh|mksh|ash|csh|tcsh|fish)$"),
    re.compile(r"^python(?:\d+(?:\.\d+)?)?$"),
    re.compile(r"^perl(?:\d+(?:\.\d+)*)?$"),
    re.compile(r"^ruby(?:\d+(?:\.\d+)*)?$"),
    re.compile(r"^(?:node|nodejs|deno|bun)$"),
    re.compile(r"^php(?:\d+(?:\.\d+)*)?$"),
    re.compile(r"^lua(?:\d+(?:\.\d+)*)?$"),
    re.compile(r"^(?:awk|gawk|mawk|nawk|sed|make|gmake)$"),
)
_FILE_FLAG_INTERPRETERS = frozenset({"awk", "gawk", "mawk", "nawk", "sed", "make", "gmake"})
_SYSTEM_BIN_PREFIXES = ("/usr/bin/", "/bin/", "/sbin/", "/usr/sbin/")


@dataclass
class ParsedSudoCommand:
    sudo_flags: list[str] = field(default_factory=list)
    env_overrides: list[str] = field(default_factory=list)
    target_argv: list[str] = field(default_factory=list)
    target_user: str = "root"
    target_group: str = ""
    effective_cwd: str = ""
    chroot_dir: str = ""
    is_sudoedit: bool = False
    is_interactive_shell: bool = False
    is_meta_only: bool = False
    preserve_env_all: bool = False
    preserve_env_vars: list[str] = field(default_factory=list)
    parse_error: str | None = None


def read_proc_cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        if not raw:
            return []
        return [part.decode("utf-8", errors="replace") for part in raw.rstrip(b"\0").split(b"\0")]
    except OSError:
        return []


def read_proc_cwd(pid: int) -> str:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return ""


def read_proc_ppid_and_comm(pid: int) -> tuple[int, str]:
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        ppid = 0
        comm = ""
        for line in status.splitlines():
            if line.startswith("Name:"):
                comm = line.split(":", 1)[1].strip()
            elif line.startswith("PPid:"):
                ppid = int(line.split(":", 1)[1].strip())
        return ppid, comm
    except OSError:
        return 0, ""


def get_ancestry(start_pid: int, max_depth: int = 8) -> list[str]:
    chain: list[str] = []
    pid = start_pid
    seen: set[int] = set()
    for _ in range(max_depth):
        if pid <= 1 or pid in seen:
            break
        seen.add(pid)
        ppid, comm = read_proc_ppid_and_comm(pid)
        if comm:
            chain.append(f"{comm}({pid})")
        pid = ppid
    return chain


def is_stdin_pipe_mode(st_mode: int) -> bool:
    """Return True if stdin mode is a pipe/FIFO, regular file redirection, or socket (non-TTY)."""
    return bool(stat.S_ISFIFO(st_mode) or stat.S_ISREG(st_mode) or stat.S_ISSOCK(st_mode))


def detect_stdin_is_pipe(pid: int) -> bool:
    """Inspect /proc/<pid>/fd/0 via stat() to detect piped, redirected, or socket stdin."""
    try:
        st = os.stat(f"/proc/{pid}/fd/0")
        return is_stdin_pipe_mode(st.st_mode)
    except OSError:
        return False


def normalize_target_user(raw_user: str) -> str:
    """Normalize target user strings including numeric UIDs (`0`, `#0`, `#1001`)."""
    val = raw_user.strip()
    if not val or val in {"root", "0", "#0"}:
        return "root"
    uid_str = val[1:] if val.startswith("#") else val
    if uid_str.isdigit():
        uid_int = int(uid_str)
        if uid_int == 0:
            return "root"
        try:
            return pwd.getpwuid(uid_int).pw_name
        except KeyError:
            return f"#{uid_int}"
    return val


def parse_sudo_argv(sudo_argv: list[str], cwd: str = "") -> ParsedSudoCommand:
    """Parse sudo/sudoedit argv including clustered short flags, attached args, env overrides, -D/-R/-e/-i/-s."""
    parsed = ParsedSudoCommand(effective_cwd=posixpath.normpath(cwd) if cwd else "")
    if not sudo_argv:
        parsed.parse_error = "empty sudo_argv"
        return parsed

    prog_name = Path(sudo_argv[0]).name
    if prog_name == "sudoedit":
        parsed.is_sudoedit = True

    flags: list[str] = []
    raw_target_user = ""
    chdir_arg: str | None = None
    has_meta_flag = False

    i = 1
    n = len(sudo_argv)

    def _record_flag_arg(flag_name: str, arg_val: str) -> None:
        nonlocal raw_target_user, chdir_arg
        if flag_name in {"-u", "--user"}:
            raw_target_user = arg_val
        elif flag_name in {"-g", "--group"}:
            parsed.target_group = arg_val
        elif flag_name in {"-D", "--chdir"}:
            chdir_arg = arg_val
        elif flag_name in {"-R", "--chroot"}:
            parsed.chroot_dir = arg_val

    while i < n:
        arg = sudo_argv[i]
        if arg == "--":
            i += 1
            break
        if not arg.startswith("-") or arg == "-":
            break

        if arg.startswith("--"):
            if "=" in arg:
                opt, val = arg.split("=", 1)
                flags.append(arg)
                if opt == "--preserve-env":
                    for var in val.split(","):
                        var = var.strip()
                        if var:
                            parsed.preserve_env_vars.append(var)
                elif opt in SUDO_LONG_ARG_FLAGS:
                    _record_flag_arg(opt, val)
            elif arg in SUDO_LONG_ARG_FLAGS:
                flags.append(arg)
                if i + 1 >= n:
                    parsed.parse_error = f"missing argument for {arg}"
                    return parsed
                i += 1
                val = sudo_argv[i]
                flags.append(val)
                _record_flag_arg(arg, val)
            else:
                flags.append(arg)
                if arg == "--edit":
                    parsed.is_sudoedit = True
                elif arg in {"--login", "--shell"}:
                    parsed.is_interactive_shell = True
                elif arg == "--preserve-env":
                    parsed.preserve_env_all = True
                elif arg in {"--validate", "--list", "--reset-timestamp", "--remove-timestamp", "--help", "--version"}:
                    has_meta_flag = True
            i += 1
            continue

        # Short flag or clustered short flags (e.g. `-Eu root`, `-iE`, `-uroot`, `-D/etc`, `-ne`)
        cluster = arg[1:]
        j = 0
        while j < len(cluster):
            ch = cluster[j]
            short_flag = f"-{ch}"
            flags.append(short_flag)

            if ch == "h":
                rest = cluster[j + 1 :]
                if rest:
                    flags.append(rest)
                    break
                if i + 2 < n and not sudo_argv[i + 1].startswith("-"):
                    i += 1
                    flags.append(sudo_argv[i])
                else:
                    has_meta_flag = True
                break

            if ch in SUDO_SHORT_ARG_FLAGS:
                rest = cluster[j + 1 :]
                if rest:
                    flags.append(rest)
                    _record_flag_arg(short_flag, rest)
                elif i + 1 < n:
                    i += 1
                    val = sudo_argv[i]
                    flags.append(val)
                    _record_flag_arg(short_flag, val)
                else:
                    parsed.parse_error = f"missing argument for {short_flag}"
                    return parsed
                break

            if ch == "e":
                parsed.is_sudoedit = True
            elif ch in {"i", "s"}:
                parsed.is_interactive_shell = True
            elif ch == "E":
                parsed.preserve_env_all = True
            elif ch in {"v", "l", "k", "K", "V"}:
                has_meta_flag = True
            j += 1

        i += 1

    parsed.sudo_flags = flags
    parsed.target_user = normalize_target_user(raw_target_user)

    if chdir_arg:
        if chdir_arg.startswith("/"):
            parsed.effective_cwd = posixpath.normpath(chdir_arg)
        elif parsed.effective_cwd:
            parsed.effective_cwd = posixpath.normpath(posixpath.join(parsed.effective_cwd, chdir_arg))
        else:
            parsed.effective_cwd = posixpath.normpath(chdir_arg)

    remaining = sudo_argv[i:]

    # In non-edit mode, extract leading VAR=val environment overrides before the target command
    env_overrides: list[str] = []
    if not parsed.is_sudoedit:
        k = 0
        while k < len(remaining) and _ENV_ASSIGN_RE.match(remaining[k]):
            env_overrides.append(remaining[k])
            k += 1
        remaining = remaining[k:]
    parsed.env_overrides = env_overrides

    if parsed.is_sudoedit:
        if remaining:
            parsed.target_argv = ["sudoedit", *remaining]
        else:
            parsed.target_argv = []
            parsed.parse_error = "sudoedit invoked with no target files"
    elif parsed.is_interactive_shell:
        marker = "<interactive-root-shell>" if parsed.target_user == "root" else "<interactive-shell>"
        parsed.target_argv = [marker, *remaining]
    else:
        parsed.target_argv = remaining
        if not parsed.target_argv and has_meta_flag:
            parsed.is_meta_only = True

    return parsed


def extract_monitored_env_from_mapping(
    environ_map: dict[str, str],
    preserve_all: bool,
    preserve_vars: list[str],
) -> list[str]:
    """Extract only security-relevant dangerous env vars from caller's environment (never secrets)."""
    if not preserve_all and not preserve_vars:
        return []

    out: list[str] = []
    requested = set(preserve_vars)
    keys_to_check = ALL_MONITORED_ENV_VARS if preserve_all else (requested & ALL_MONITORED_ENV_VARS)
    for key in sorted(keys_to_check):
        if key not in environ_map:
            continue
        val = environ_map[key]
        if is_dangerous_env_assignment(key, val) or (key in requested):
            out.append(f"{key}={val}")
    return out


def read_proc_environ_monitored(
    pid: int,
    preserve_all: bool,
    preserve_vars: list[str],
) -> list[str]:
    """Safely inspect /proc/<pid>/environ for monitored dangerous hijack variables only."""
    if not preserve_all and not preserve_vars:
        return []
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return []

    env_map: dict[str, str] = {}
    for entry in raw.split(b"\x00"):
        if b"=" not in entry:
            continue
        k_b, v_b = entry.split(b"=", 1)
        k = k_b.decode("utf-8", errors="replace")
        if k in ALL_MONITORED_ENV_VARS:
            env_map[k] = v_b.decode("utf-8", errors="replace")

    return extract_monitored_env_from_mapping(env_map, preserve_all, preserve_vars)


def resolve_binary_path(target_argv: list[str], cwd: str = "", is_sudoedit: bool = False) -> str:
    """Resolve the canonical realpath of the target executable (unwrapping `env -C`, `nice`, etc.)."""
    if is_sudoedit:
        found = shutil.which("sudoedit", path=SECURE_PATH)
        return os.path.realpath(found) if found else "sudoedit"

    if not target_argv:
        return ""

    unwrapped, eff_cwd, _ = unwrap_command_wrappers(target_argv, cwd=cwd)
    cmd0 = unwrapped[0] if unwrapped else target_argv[0]
    if not cmd0 or cmd0.startswith("<"):
        return ""

    if "/" in cmd0:
        cand = Path(cmd0)
        if not cand.is_absolute() and eff_cwd:
            cand = Path(eff_cwd) / cand
        try:
            return os.path.realpath(str(cand))
        except OSError:
            return posixpath.normpath(str(cand))

    found = shutil.which(cmd0, path=SECURE_PATH)
    if found:
        try:
            return os.path.realpath(found)
        except OSError:
            return found
    return ""


def _is_interpreter(name: str) -> bool:
    return any(pat.match(name) for pat in _INTERPRETER_PATTERNS)


def extract_script_candidates_with_context(
    target_argv: list[str],
    cwd: str = "",
) -> tuple[list[tuple[str, bool]], str]:
    """Identify local script file paths and effective CWD after unwrapping `env -C` / wrappers.

    Returns `(list_of_(path, via_interpreter), effective_cwd)`.
    """
    if not target_argv:
        return [], cwd

    unwrapped, eff_cwd, _ = unwrap_command_wrappers(target_argv, cwd=cwd)
    if not unwrapped:
        return [], eff_cwd

    candidates: list[tuple[str, bool]] = []
    cmd0_raw = unwrapped[0]
    cmd0 = Path(cmd0_raw).name

    # 1. Direct local executable/script path outside standard system binary directories
    if "/" in cmd0_raw and not cmd0_raw.startswith(_SYSTEM_BIN_PREFIXES):
        candidates.append((cmd0_raw, False))

    # 2. Interpreter script arguments
    if _is_interpreter(cmd0):
        args = unwrapped[1 : 1 + MAX_SCRIPT_SCAN_ARGS]

        # awk/sed/make take script files via -f / --file=
        if cmd0 in _FILE_FLAG_INTERPRETERS:
            i = 0
            while i < len(args):
                tok = args[i]
                if tok == "--":
                    break
                if tok in {"-f", "--file", "--makefile"} and i + 1 < len(args):
                    candidates.append((args[i + 1], True))
                    i += 2
                    continue
                if tok.startswith("--file="):
                    candidates.append((tok.split("=", 1)[1], True))
                elif tok.startswith("--makefile="):
                    candidates.append((tok.split("=", 1)[1], True))
                elif tok.startswith("-f") and len(tok) > 2:
                    candidates.append((tok[2:], True))
                i += 1
            return candidates, eff_cwd

        is_python = cmd0.startswith("python")
        is_perl = cmd0.startswith("perl")
        is_ruby = cmd0.startswith("ruby")
        is_php = cmd0.startswith("php")
        is_shell = cmd0 in _SHELL_INTERPRETERS

        i = 0
        while i < len(args):
            tok = args[i]
            if tok == "--":
                if i + 1 < len(args):
                    candidates.append((args[i + 1], True))
                break
            if tok == "-":
                break

            # Shell rcfile/init-file scripts execute before interactive/command execution
            if is_shell:
                if tok in {"--rcfile", "--init-file"} and i + 1 < len(args):
                    candidates.append((args[i + 1], True))
                    i += 2
                    continue
                if tok.startswith("--rcfile="):
                    candidates.append((tok.split("=", 1)[1], True))
                    i += 1
                    continue
                if tok.startswith("--init-file="):
                    candidates.append((tok.split("=", 1)[1], True))
                    i += 1
                    continue

            # Inline code execution flags stop positional script-file scanning (including clustered `-ec`)
            if is_shell and (
                tok in {"-c", "-s"}
                or (tok.startswith("-") and not tok.startswith("--") and "c" in tok[1:])
            ):
                break
            if is_python and tok in {"-c", "-m"}:
                break
            if is_perl and tok in {"-e", "-E"}:
                break
            if is_ruby and tok == "-e":
                break
            if is_php and tok == "-r":
                break
            if cmd0 in {"node", "nodejs"} and tok in {"-e", "--eval", "-p", "--print"}:
                break
            if cmd0.startswith("lua") and tok == "-e":
                break

            # Flags that consume a separate argument (including `bash -O extglob`, `-euo pipefail`)
            if is_shell and (
                tok in {"-o", "+o", "-O", "+O"}
                or (
                    tok.startswith(("-", "+"))
                    and not tok.startswith("--")
                    and len(tok) >= 2
                    and tok[-1] in {"o", "O"}
                )
            ):
                i += 2
                continue
            if is_python and tok in {"-W", "-X", "-Q", "--check-hash-based-pycs"}:
                i += 2
                continue
            if is_perl and tok in {"-I", "-M", "-m", "-x"}:
                i += 2
                continue
            if is_ruby and tok in {"-I", "-r", "-C", "-E", "-K"}:
                i += 2
                continue
            if is_php and tok in {"-f", "--file"} and i + 1 < len(args):
                candidates.append((args[i + 1], True))
                break
            if is_php and tok in {"-d", "-c"}:
                i += 2
                continue
            if cmd0 in {"node", "nodejs"} and tok in {"-r", "--require", "--import", "--loader"}:
                i += 2
                continue
            if cmd0 in {"deno", "bun"} and tok == "run":
                i += 1
                continue

            if tok.startswith("-") or (is_shell and tok.startswith("+")):
                i += 1
                continue

            candidates.append((tok, True))
            break

    return candidates, eff_cwd


def extract_script_candidates(target_argv: list[str]) -> list[str]:
    """Return list of candidate script paths from target_argv."""
    pairs, _ = extract_script_candidates_with_context(target_argv)
    return [p for p, _ in pairs]


def inspect_script_args(
    target_argv: list[str],
    cwd: str,
    max_bytes: int = 8192,
) -> list[dict[str, Any]]:
    """Safely inspect invoked local scripts using O_NOFOLLOW + fstat (TOCTOU-safe)."""
    snippets: list[dict[str, Any]] = []
    if not target_argv:
        return snippets

    candidates, eff_cwd = extract_script_candidates_with_context(target_argv, cwd=cwd)
    if not candidates:
        return snippets

    seen_paths: set[str] = set()
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )

    for raw_path, via_interpreter in candidates:
        p = Path(raw_path)
        if not p.is_absolute() and eff_cwd:
            p = Path(eff_cwd) / p
        norm_path = posixpath.normpath(str(p))
        if norm_path in seen_paths:
            continue
        seen_paths.add(norm_path)

        fd = -1
        try:
            fd = os.open(norm_path, open_flags)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                # Symlink refused by O_NOFOLLOW! Record metadata without following.
                mode_str = ""
                owner_uid = -1
                try:
                    lst = os.lstat(norm_path)
                    mode_str = f"{stat.S_IMODE(lst.st_mode):04o}"
                    owner_uid = lst.st_uid
                except OSError:
                    pass
                snippets.append({
                    "path": norm_path,
                    "sha256": "",
                    "mode": mode_str,
                    "owner_uid": owner_uid,
                    "world_writable": False,
                    "is_symlink": True,
                    "untrusted_owner": owner_uid != 0,
                    "truncated": False,
                    "content": "[SYMLINK REFUSED]",
                })
            continue

        try:
            st = os.fstat(fd)
            mode_str = f"{stat.S_IMODE(st.st_mode):04o}"
            owner_uid = st.st_uid
            world_writable = bool(st.st_mode & stat.S_IWOTH)

            if stat.S_ISDIR(st.st_mode):
                continue

            if not stat.S_ISREG(st.st_mode):
                snippets.append({
                    "path": norm_path,
                    "sha256": "",
                    "mode": mode_str,
                    "owner_uid": owner_uid,
                    "world_writable": world_writable,
                    "is_symlink": False,
                    "untrusted_owner": owner_uid != 0,
                    "truncated": False,
                    "content": "[NON-REGULAR FILE REFUSED]",
                })
                continue

            # Read from the exact opened file descriptor for both content and SHA-256
            hasher = hashlib.sha256()
            content_buf = bytearray()
            total_read = 0
            truncated = False
            saw_nul_in_file = False

            with os.fdopen(fd, "rb", closefd=True) as f:
                fd = -1
                while total_read < MAX_HASH_BYTES:
                    chunk = f.read(min(65536, MAX_HASH_BYTES - total_read))
                    if not chunk:
                        break
                    if b"\x00" in chunk:
                        saw_nul_in_file = True
                    hasher.update(chunk)
                    total_read += len(chunk)
                    if len(content_buf) <= max_bytes:
                        need = (max_bytes + 1) - len(content_buf)
                        content_buf.extend(chunk[:need])

            if len(content_buf) > max_bytes:
                truncated = True
                del content_buf[max_bytes:]

            is_shebang = content_buf.startswith(b"#!")
            has_nul_head = b"\x00" in content_buf[:512]

            # Never silently drop NUL-containing scripts invoked via an interpreter or starting with `#!`
            if (via_interpreter or is_shebang) and saw_nul_in_file:
                sanitized = bytes(content_buf).decode("utf-8", errors="replace").replace("\x00", "\\x00")
                if truncated:
                    sanitized += "\n... [TRUNCATED]"
                snippets.append({
                    "path": norm_path,
                    "sha256": hasher.hexdigest(),
                    "mode": mode_str,
                    "owner_uid": owner_uid,
                    "world_writable": world_writable,
                    "is_symlink": False,
                    "untrusted_owner": owner_uid != 0,
                    "truncated": truncated,
                    "content": f"[NUL BYTES DETECTED]\n{sanitized}",
                })
                continue

            # Direct non-system binary executable: emit metadata snippet rather than dropping silently
            if has_nul_head:
                snippets.append({
                    "path": norm_path,
                    "sha256": hasher.hexdigest(),
                    "mode": mode_str,
                    "owner_uid": owner_uid,
                    "world_writable": world_writable,
                    "is_symlink": False,
                    "untrusted_owner": owner_uid != 0,
                    "truncated": False,
                    "content": "[BINARY WORLD-WRITABLE]" if world_writable else "[BINARY EXECUTABLE]",
                })
                continue

            text = bytes(content_buf).decode("utf-8", errors="replace").replace("\x00", "\\x00")
            if truncated:
                text += "\n... [TRUNCATED]"

            snippets.append({
                "path": norm_path,
                "sha256": hasher.hexdigest(),
                "mode": mode_str,
                "owner_uid": owner_uid,
                "world_writable": world_writable,
                "is_symlink": False,
                "untrusted_owner": owner_uid != 0,
                "truncated": truncated,
                "content": text,
            })
        except OSError:
            continue
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

    return snippets


def notify_user(
    pam_user: str,
    policy: dict[str, Any],
    verdict: str,
    risk: str,
    cmd_display: str,
    reason: str,
    *,
    human_context: dict[str, Any] | None = None,
) -> None:
    """Send a detailed desktop notification to the calling PAM user using dynamic pwd lookup."""
    if not policy.get("notify_desktop", True) or not pam_user:
        return

    try:
        pw = pwd.getpwnam(pam_user)
    except KeyError:
        return

    bus = f"/run/user/{pw.pw_uid}/bus"
    try:
        st = os.lstat(bus)
    except OSError:
        return
    if not stat.S_ISSOCK(st.st_mode) or st.st_uid != pw.pw_uid:
        return

    urgency = "critical" if verdict == "DENY" or risk == "critical" else "normal"
    if human_context is not None:
        title, body = format_desktop_notification(human_context)
    else:
        title = f"sudo-safeguard [{verdict} / {risk}]"
        body = f"{cmd_display[:120]}\n{reason}"
    try:
        subprocess.Popen(
            [
                "runuser", "-u", pw.pw_name, "--",
                "env", f"DBUS_SESSION_BUS_ADDRESS=unix:path={bus}",
                "notify-send", "-u", urgency, "-a", "sudo-safeguard",
                "--", title, body,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        pass


def query_daemon(payload: dict[str, Any], socket_path: str | Path, timeout: float) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(socket_path))
        s.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        s.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            data = s.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
        line = b"".join(chunks).split(b"\n", 1)[0]
        return json.loads(line.decode("utf-8"))


def build_request_payload(
    pam_user: str,
    sudo_argv: list[str],
    cwd: str,
    tty: str,
    ancestry: list[str],
    stdin_is_pipe: bool,
    max_script_bytes: int = 8192,
    ppid: int | None = None,
    request_id: str | None = None,
    dry_run: bool = False,
) -> tuple[dict[str, Any] | None, ParsedSudoCommand]:
    """Construct a validated v1.0 request payload from inspected process metadata."""
    parsed = parse_sudo_argv(sudo_argv, cwd=cwd)
    if parsed.parse_error or parsed.is_meta_only or not parsed.target_argv:
        return None, parsed

    env_overrides = list(parsed.env_overrides)
    if ppid is not None and (parsed.preserve_env_all or parsed.preserve_env_vars):
        proc_envs = read_proc_environ_monitored(
            ppid,
            preserve_all=parsed.preserve_env_all,
            preserve_vars=parsed.preserve_env_vars,
        )
        seen_env = set(env_overrides)
        for item in proc_envs:
            if item not in seen_env:
                seen_env.add(item)
                env_overrides.append(item)

    resolved_binary = resolve_binary_path(
        parsed.target_argv,
        cwd=parsed.effective_cwd,
        is_sudoedit=parsed.is_sudoedit,
    )
    scripts = inspect_script_args(
        parsed.target_argv,
        cwd=parsed.effective_cwd,
        max_bytes=max_script_bytes,
    )

    req: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id or uuid.uuid4().hex[:12],
        "user": pam_user,
        "target_user": parsed.target_user,
        "sudo_flags": parsed.sudo_flags,
        "env_overrides": env_overrides,
        "sudo_argv": sudo_argv,
        "target_argv": parsed.target_argv,
        "resolved_binary": resolved_binary,
        "cwd": parsed.effective_cwd,
        "tty": tty,
        "stdin_is_pipe": stdin_is_pipe,
        "ancestry": ancestry,
        "script_snippets": scripts,
    }
    if dry_run:
        req["dry_run"] = True
    return req, parsed


def main() -> int:
    policy_path = Path(os.environ.get("SUDO_SAFEGUARD_POLICY", str(DEFAULT_POLICY_PATH)))
    socket_path = Path(os.environ.get("SUDO_SAFEGUARD_SOCKET", str(DEFAULT_SOCKET_PATH)))

    try:
        policy = load_policy(policy_path)
    except Exception:
        return 1

    pam_user = os.environ.get("PAM_USER", "")
    if not user_allowed_by_policy(pam_user, policy):
        return 1

    ppid = os.getppid()
    sudo_argv = read_proc_cmdline(ppid)
    cwd = read_proc_cwd(ppid)
    ancestry = get_ancestry(ppid)
    stdin_pipe = detect_stdin_is_pipe(ppid)

    req, parsed = build_request_payload(
        pam_user=pam_user,
        sudo_argv=sudo_argv,
        cwd=cwd,
        tty=os.environ.get("PAM_TTY", ""),
        ancestry=ancestry,
        stdin_is_pipe=stdin_pipe,
        max_script_bytes=int(policy.get("max_script_bytes", 8192)),
        ppid=ppid,
    )
    if req is None:
        return 1

    try:
        timeout = float(policy.get("timeout_seconds", 25)) + 5.0
        resp = query_daemon(req, socket_path=socket_path, timeout=timeout)
    except Exception as exc:
        sys.stderr.write(f"[sudo-safeguard] daemon unavailable ({type(exc).__name__}); password required.\n")
        return 1

    verdict = str(resp.get("verdict", "WARN"))
    risk = str(resp.get("risk", "high"))
    reason = str(resp.get("reason", "Flagged by sudo-safeguard."))
    action = str(resp.get("action", "require_password"))

    if action == "approve":
        return 0

    cmd_display = " ".join(parsed.target_argv) if parsed.target_argv else " ".join(sudo_argv)
    human_ctx = resp.get("human_context")
    if not isinstance(human_ctx, dict):
        human_ctx = build_human_context(req, resp)

    if policy.get("notify_tty", True):
        write_tty_banner(format_tty_banner(human_ctx), pam_tty=os.environ.get("PAM_TTY", ""))
    else:
        sys.stderr.write(f"[sudo-safeguard] {verdict} ({risk}): {reason} — password required.\n")

    # Skip redundant desktop popups on coalesced circuit-breaker retry loops
    if not resp.get("log_coalesced", False):
        notify_user(pam_user, policy, verdict, risk, cmd_display, reason, human_context=human_ctx)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
