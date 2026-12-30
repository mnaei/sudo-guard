"""Human-in-the-loop approval context builder for sudo-safeguard.

Builds sanitized, anti-spoofing approval summaries (Origin, Command, Why flagged,
Consequences if approved, and Risk chips) for:
  - Rich TTY banners printed right before the Linux sudo password prompt
  - Detailed desktop notifications (notify-send)
  - `sudo-safeguard-ctl explain` output
  - Tamper-evident `human_context` records in decisions.jsonl
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import stat
import sys
from pathlib import Path
from typing import Any

from sudo_safeguard.self_protect import unwrap_command_wrappers
from sudo_safeguard.terminal_ui import (
    SGR_BOLD,
    SGR_DIM,
    VERDICT_BOLD_SGR,
    WIDE_BREAKPOINT,
    display_width,
    format_kv_lines,
    get_terminal_width,
    style,
    supports_color,
    supports_unicode,
    to_ascii_safe,
    wrap_delimited,
    wrap_text,
)

# Escape sequence and invisible/BiDi character strippers (anti-spoofing)
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_ESC_RE = re.compile(r"\x1b[@-Z\\-_]")
_INVISIBLE_BIDI_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u061c]")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")

_PERSISTENCE_DIRS: tuple[str, ...] = (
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
    "/etc/polkit-1/rules.d",
    "/root/.ssh",
    "/etc/profile.d",
)

_AUTH_PATHS: tuple[str, ...] = (
    "/opt/sudo-safeguard",
    "/etc/pam.d",
    "/etc/pam.conf",
    "/etc/sudoers",
    "/etc/sudoers.d",
    "/etc/sudo.conf",
    "/etc/ld.so.preload",
    "/etc/shadow",
    "/etc/passwd",
    "/etc/gshadow",
    "/var/log/sudo-safeguard",
)

_VALID_TTY_DEV_RE = re.compile(r"^/dev/(?:pts/\d+|tty[A-Za-z0-9]*|console)$")


def sanitize_for_display(
    value: str,
    *,
    max_len: int = 240,
    show_truncated_count: bool = False,
) -> str:
    """Strip ANSI escapes, BiDi/invisible Unicode, and control chars for safe single-line display."""
    s = str(value or "")
    s = _ANSI_OSC_RE.sub("", s)
    s = _ANSI_CSI_RE.sub("", s)
    s = _ANSI_ESC_RE.sub("", s)
    s = _INVISIBLE_BIDI_RE.sub("", s)
    s = _CTRL_CHARS_RE.sub(" ", s)
    s = " ".join(s.split())
    if len(s) <= max_len:
        return s
    if show_truncated_count and max_len > 16:
        omitted = len(s) - max_len
        suffix = f"... (+{omitted} chars)"
        cut = max(1, max_len - len(suffix))
        omitted = len(s) - cut
        suffix = f"... (+{omitted} chars)"
        return s[:cut].rstrip() + suffix
    if max_len > 3:
        return s[: max_len - 3] + "..."
    return s[:max_len]


def format_origin_chain(ancestry: list[str] | None, *, max_hops: int = 5) -> str:
    """Format process ancestry from outer caller -> ... -> sudo, omitting PID 1 init noise."""
    if not ancestry:
        return "unknown"
    cleaned: list[str] = []
    for raw in ancestry:
        hop = sanitize_for_display(raw, max_len=64)
        if not hop:
            continue
        low = hop.lower()
        if low.startswith(("systemd(1)", "init(1)")):
            continue
        cleaned.append(hop)
    if not cleaned:
        return sanitize_for_display(ancestry[0], max_len=64) or "unknown"
    # ancestry is child -> parent; reverse so humans read Origin -> ... -> sudo
    ordered = list(reversed(cleaned))
    if len(ordered) > max_hops:
        ordered = [ordered[0], "...", *ordered[-(max_hops - 1) :]]
    return " -> ".join(ordered)


def build_risk_chips(req: dict[str, Any], resp: dict[str, Any]) -> list[str]:
    """Return concise high-signal risk chips describing the command's execution context."""
    chips: list[str] = []
    target_user = sanitize_for_display(str(req.get("target_user") or "root"), max_len=40) or "root"
    chips.append(f"target:{target_user}")

    if req.get("stdin_is_pipe"):
        chips.append("stdin:piped")

    env_overrides = req.get("env_overrides") or []
    if env_overrides:
        keys = [sanitize_for_display(str(e).split("=", 1)[0], max_len=32) for e in env_overrides[:3]]
        extra = f"+{len(env_overrides) - 3}" if len(env_overrides) > 3 else ""
        chips.append(f"env:{','.join(keys)}{extra}")

    sudo_flags = req.get("sudo_flags") or []
    if any(f in {"-E", "--preserve-env"} or str(f).startswith("--preserve-env=") for f in sudo_flags):
        chips.append("preserve-env")
    if any(f in {"-R", "--chroot"} or str(f).startswith("--chroot=") for f in sudo_flags):
        chips.append("chroot")

    scripts = req.get("script_snippets") or []
    for sc in scripts[:2]:
        if sc.get("is_symlink"):
            chips.append("script:symlink")
        elif sc.get("world_writable"):
            chips.append("script:world-writable")
        elif sc.get("untrusted_owner") or int(sc.get("owner_uid", -1)) not in (0, -1):
            chips.append(f"script:user-owned(uid={sc.get('owner_uid')})")
        else:
            chips.append("script:root-owned")
        if sc.get("truncated"):
            chips.append("script:truncated")

    if resp.get("stage") == "circuit_breaker" or resp.get("circuit_breaker_tripped"):
        chips.append("breaker:active")

    # Deduplicate preserving order
    seen: set[str] = set()
    return [c for c in chips if not (c in seen or seen.add(c))]


def _find_matching_paths(tokens: list[str], prefixes: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for tok in tokens:
        s = str(tok)
        for pfx in prefixes:
            if s == pfx or s.startswith(pfx + "/") or (pfx in s and s.startswith("/")):
                clean = sanitize_for_display(s, max_len=80)
                if clean not in found:
                    found.append(clean)
                break
    return found


def summarize_consequences(req: dict[str, Any], resp: dict[str, Any]) -> list[str]:
    """Deterministically summarize concrete actions & consequences if the human approves."""
    target_user = sanitize_for_display(str(req.get("target_user") or "root"), max_len=40) or "root"
    priv_label = "root (UID 0)" if target_user == "root" else f"user '{target_user}'"
    target_argv = [str(x) for x in (req.get("target_argv") or [])]
    sudo_argv = [str(x) for x in (req.get("sudo_argv") or [])]
    cwd = sanitize_for_display(str(req.get("cwd") or ""), max_len=96)
    resolved = sanitize_for_display(str(req.get("resolved_binary") or ""), max_len=96)
    stage = str(resp.get("stage") or "")
    source = str(resp.get("source") or "")

    unwrapped, _, _ = unwrap_command_wrappers(target_argv, cwd=str(req.get("cwd") or ""))
    effective_argv = unwrapped or target_argv or sudo_argv
    cmd0 = Path(effective_argv[0]).name if effective_argv else ""
    joined_lower = " ".join(effective_argv).lower()

    bullets: list[str] = []

    # 1. Stage-specific & high-impact consequences first
    if "remote-exec" in source:
        bullets.append(
            f"Downloads remote code from the network and executes it immediately as {priv_label} without prior inspection."
        )
    elif "write-sink-persistence" in source or _find_matching_paths(effective_argv, _PERSISTENCE_DIRS):
        paths = _find_matching_paths(effective_argv, _PERSISTENCE_DIRS)
        path_hint = f" ({', '.join(paths[:2])})" if paths else ""
        bullets.append(
            f"Writes or alters a system persistence path{path_hint} — hooks/units/keys here can execute automatically as root later."
        )
    elif "destructive-rm" in source:
        targets = [sanitize_for_display(a, max_len=64) for a in effective_argv[1:] if not a.startswith("-")]
        t_hint = f" ({', '.join(targets[:2])})" if targets else ""
        bullets.append(
            f"Recursively deletes files/directories as {priv_label}{t_hint} — irreversible data loss or OS damage."
        )
    elif stage == "self_protect" or _find_matching_paths(effective_argv, _AUTH_PATHS) or cmd0 in {"visudo", "visudo.ws"}:
        bullets.append(
            f"Touches authentication, sudoers, or sudo-safeguard security files as {priv_label} — could weaken or bypass future checks."
        )

    # 2. Command-family specific consequences
    if any(t in {"<interactive-root-shell>", "<interactive-shell>"} for t in target_argv) or (
        cmd0 in {"su", "bash", "sh", "zsh", "dash", "fish"} and len(effective_argv) == 1
    ):
        bullets.append(
            f"Opens an unrestricted interactive shell as {priv_label}; subsequent commands inside that shell bypass sudo-safeguard."
        )
    elif cmd0 in {"apt", "apt-get", "dpkg", "dnf", "rpm"} and any(
        a.endswith((".deb", ".rpm")) for a in effective_argv[1:]
    ):
        pkgs = [sanitize_for_display(a, max_len=64) for a in effective_argv[1:] if a.endswith((".deb", ".rpm"))]
        bullets.append(
            f"Installs local package ({', '.join(pkgs[:2])}) as {priv_label} and runs its maintainer install scripts with full root privileges."
        )
    elif cmd0 in {"docker", "podman", "nerdctl"}:
        sub = effective_argv[1] if len(effective_argv) > 1 else ""
        if sub in {"run", "exec", "cp", "build"}:
            bullets.append(
                f"Runs privileged container operation ('{cmd0} {sub}') as {priv_label}; host mounts, capabilities, or exec shells can affect the host."
            )
    elif cmd0 in {"dd", "mkfs", "mkfs.ext4", "mkfs.xfs", "mkfs.vfat", "fdisk", "parted", "wipefs", "sfdisk", "lvremove", "vgremove", "zpool"}:
        bullets.append(
            f"Performs low-level disk/partition/filesystem modification via '{cmd0}' as {priv_label} — risk of permanent data loss."
        )
    elif cmd0 in {"reboot", "shutdown", "poweroff", "halt", "init"} or (
        cmd0 == "systemctl" and any(a in {"reboot", "poweroff", "halt", "stop", "disable", "mask"} for a in effective_argv[1:3])
    ):
        bullets.append(
            f"Stops, disables, or restarts system services or the host machine via '{cmd0}' as {priv_label}."
        )
    elif cmd0 in {"ufw", "iptables", "ip6tables", "nft", "wg", "wg-quick", "firewall-cmd", "sysctl"}:
        bullets.append(
            f"Modifies live firewall, VPN/WireGuard, or kernel network settings as {priv_label} — could disrupt connectivity or expose services."
        )
    elif cmd0 in {"chmod", "chown", "setfacl", "useradd", "usermod", "userdel", "passwd", "chpasswd", "visudo"}:
        bullets.append(
            f"Changes file permissions, ownership, or user/account privileges via '{cmd0}' as {priv_label}."
        )
    elif cmd0 == "sudoedit":
        files = [sanitize_for_display(a, max_len=64) for a in effective_argv[1:] if not a.startswith("-")]
        f_hint = f" ({', '.join(files[:2])})" if files else ""
        bullets.append(f"Opens privileged file(s){f_hint} for editing and writes changes back as {priv_label}.")
    elif "bash -c" in joined_lower or "sh -c" in joined_lower or cmd0 in {"python", "python3", "perl", "ruby", "node"}:
        bullets.append(
            f"Executes inline shell/interpreter code via '{cmd0}' with full {priv_label} privileges."
        )

    # 3. Context modifiers (scripts, piped stdin, env overrides, breaker)
    scripts = req.get("script_snippets") or []
    for sc in scripts[:1]:
        spath = sanitize_for_display(str(sc.get("path") or ""), max_len=80)
        owner = sc.get("owner_uid", -1)
        sha_short = sanitize_for_display(str(sc.get("sha256") or ""), max_len=12)
        flags: list[str] = []
        if sc.get("is_symlink"):
            flags.append("SYMLINK")
        if sc.get("world_writable"):
            flags.append("WORLD-WRITABLE")
        if owner not in (0, -1):
            flags.append(f"user-owned uid={owner}")
        if sc.get("truncated"):
            flags.append("truncated")
        meta = f" [{', '.join(flags)}]" if flags else ""
        sha_txt = f", sha256={sha_short}..." if sha_short else ""
        bullets.append(f"Executes local script '{spath}'{meta}{sha_txt} as {priv_label}.")

    if req.get("stdin_is_pipe"):
        bullets.append("Consumes piped stdin whose contents could not be inspected before execution.")

    env_overrides = req.get("env_overrides") or []
    if env_overrides:
        keys = [sanitize_for_display(str(e).split("=", 1)[0], max_len=24) for e in env_overrides[:3]]
        bullets.append(f"Injects caller environment override(s) ({', '.join(keys)}) into the privileged process.")

    if stage == "circuit_breaker":
        bullets.append(
            f"Session circuit breaker is active after repeated denials; approving runs '{cmd0 or 'command'}' as {priv_label}."
        )

    # Always provide a clear baseline consequence if none matched above
    if not bullets:
        bin_label = resolved or cmd0 or "command"
        cwd_hint = f" in '{cwd}'" if cwd else ""
        bullets.append(
            f"Executes '{bin_label}'{cwd_hint} with full {priv_label} privileges (cannot be undone automatically once approved)."
        )

    # Deduplicate and cap at 3 crisp bullets so the prompt stays scannable in 3 seconds
    deduped: list[str] = []
    seen: set[str] = set()
    for b in bullets:
        if b not in seen:
            seen.add(b)
            deduped.append(b)
    return deduped[:3]


def build_human_context(req: dict[str, Any], resp: dict[str, Any]) -> dict[str, Any]:
    """Build the structured human-approval context + cryptographic summary hash for audit logging."""
    verdict = sanitize_for_display(str(resp.get("verdict") or "WARN"), max_len=16)
    risk = sanitize_for_display(str(resp.get("risk") or "high"), max_len=16)
    stage = sanitize_for_display(str(resp.get("stage") or "unknown"), max_len=32)
    reason = sanitize_for_display(str(resp.get("reason") or "Flagged by sudo-safeguard."), max_len=200)

    raw_cmd = " ".join(str(a) for a in (req.get("target_argv") or req.get("sudo_argv") or []))
    command = sanitize_for_display(raw_cmd, max_len=240, show_truncated_count=True)
    resolved_binary = sanitize_for_display(str(req.get("resolved_binary") or ""), max_len=120)
    cwd = sanitize_for_display(str(req.get("cwd") or ""), max_len=120)
    origin = format_origin_chain(req.get("ancestry") or [])
    risk_chips = build_risk_chips(req, resp)
    consequences = summarize_consequences(req, resp)

    core = {
        "verdict": verdict,
        "risk": risk,
        "stage": stage,
        "origin": origin,
        "command": command,
        "resolved_binary": resolved_binary,
        "cwd": cwd,
        "reason": reason,
        "risk_chips": risk_chips,
        "consequences": consequences,
    }
    digest = hashlib.sha256(
        json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    core["summary_sha256"] = digest
    return core


def format_tty_banner(
    ctx: dict[str, Any],
    *,
    width: int = 80,
    use_color: bool = False,
    use_unicode: bool = True,
) -> str:
    """Format a responsive, high-clarity terminal banner shown right before `[sudo] password:`."""
    cols = max(36, int(width))
    def _clean(s: str, max_len: int) -> str:
        c = sanitize_for_display(s, max_len=max_len)
        return c if use_unicode else to_ascii_safe(c)

    verdict = _clean(str(ctx.get("verdict", "WARN")), 16)
    risk = _clean(str(ctx.get("risk", "high")), 16)
    stage = _clean(str(ctx.get("stage", "unknown")), 32)
    origin = _clean(str(ctx.get("origin", "unknown")), 240)
    command = _clean(str(ctx.get("command", "")), 260)
    binary = _clean(str(ctx.get("resolved_binary", "")), 120)
    cwd = _clean(str(ctx.get("cwd", "")), 120)
    reason = _clean(str(ctx.get("reason", "")), 240)
    chips = [_clean(str(c), 48) for c in (ctx.get("risk_chips") or []) if c]
    consequences = [_clean(str(c), 240) for c in (ctx.get("consequences") or []) if c]

    # Glyphs degrade cleanly on non-UTF-8 locales; zero borders/rules so wrapping never shatters
    dot, bullet = ("·", "• ") if use_unicode else ("/", "* ")

    verdict_sgr = VERDICT_BOLD_SGR.get(verdict, SGR_BOLD)
    stacked = cols < WIDE_BREAKPOINT
    indent = "" if stacked else "  "
    label_col = 13  # len("Why flagged:") == 12 + 1 space
    indent_w = len(indent)
    value_w = max(16, (cols - indent_w - 2) if stacked else (cols - indent_w - label_col))
    bullet_w = display_width(bullet)

    header = f"sudo-safeguard [{verdict} {dot} {risk} {dot} {stage}]"
    lines: list[str] = [style(hline, verdict_sgr, use_color=use_color) for hline in wrap_text(header, cols)]

    origin_parts = [p.strip() for p in origin.split(" -> ") if p.strip()]
    origin_lines = (
        wrap_delimited(origin_parts, " -> ", value_w, trailing_sep=True)
        if len(origin_parts) > 1
        else wrap_text(origin, value_w)
    )
    lines.extend(
        format_kv_lines(
            "Origin:",
            origin_lines,
            width=cols,
            indent=indent,
            label_col=label_col,
            stacked=stacked,
            use_color=use_color,
        )
    )

    lines.extend(
        format_kv_lines(
            "Command:",
            wrap_text(command, value_w),
            width=cols,
            indent=indent,
            label_col=label_col,
            stacked=stacked,
            use_color=use_color,
            value_sgr=SGR_BOLD,
        )
    )

    # Pack binary/cwd cleanly on " | " and risk chips on spaces so [chip] tags stay intact
    context_lines: list[str] = []
    meta_bits: list[str] = []
    if binary:
        meta_bits.append(binary)
    if cwd:
        meta_bits.append(f"cwd: {cwd}")
    chip_items = [f"[{c}]" for c in chips]
    if meta_bits and chip_items:
        # Combine on one line if it fits comfortably; otherwise stack chips cleanly beneath meta
        combined = " | ".join([*meta_bits, " ".join(chip_items)])
        if display_width(combined) <= value_w:
            context_lines = [combined]
        else:
            context_lines.extend(wrap_delimited(meta_bits, " | ", value_w))
            context_lines.extend(wrap_delimited(chip_items, " ", value_w))
    elif meta_bits:
        context_lines.extend(wrap_delimited(meta_bits, " | ", value_w))
    elif chip_items:
        context_lines.extend(wrap_delimited(chip_items, " ", value_w))

    if context_lines:
        lines.extend(
            format_kv_lines(
                "Context:",
                context_lines,
                width=cols,
                indent=indent,
                label_col=label_col,
                stacked=stacked,
                use_color=use_color,
            )
        )

    lines.extend(
        format_kv_lines(
            "Why flagged:",
            wrap_text(reason, value_w),
            width=cols,
            indent=indent,
            label_col=label_col,
            stacked=stacked,
            use_color=use_color,
        )
    )

    for idx, cons in enumerate(consequences):
        cons_lines = wrap_text(cons, max(12, value_w - bullet_w))
        lines.extend(
            format_kv_lines(
                "If approved:" if idx == 0 else "",
                cons_lines,
                width=cols,
                indent=indent,
                label_col=label_col,
                stacked=stacked,
                use_color=use_color,
                bullet=bullet,
            )
        )

    footer = "Review carefully before entering your password (Ctrl+C to cancel)"
    for fline in wrap_text(footer, max(16, cols - indent_w)):
        lines.append(f"{indent}{style(fline, SGR_DIM, use_color=use_color)}")

    return "\n".join(lines) + "\n"


def format_desktop_notification(ctx: dict[str, Any]) -> tuple[str, str]:
    """Return `(title, body)` for `notify-send` with Origin, Command, Why flagged, and Consequences."""
    verdict = ctx.get("verdict", "WARN")
    risk = ctx.get("risk", "high")
    stage = ctx.get("stage", "unknown")
    title = f"sudo-safeguard [{verdict} · {risk} · {stage}]"

    lines = [
        f"Origin: {sanitize_for_display(str(ctx.get('origin', 'unknown')), max_len=90)}",
        f"Cmd: {sanitize_for_display(str(ctx.get('command', '')), max_len=120)}",
        f"Why: {sanitize_for_display(str(ctx.get('reason', '')), max_len=150)}",
    ]
    consequences = ctx.get("consequences") or []
    if consequences:
        lines.append(f"If approved: {sanitize_for_display(str(consequences[0]), max_len=160)}")
    chips = ctx.get("risk_chips") or []
    if chips:
        lines.append("Flags: " + " ".join(f"[{c}]" for c in chips[:4]))
    return title, "\n".join(lines)


def resolve_safe_tty_path(pam_tty: str) -> str | None:
    """Validate and normalize a PAM_TTY string into a safe `/dev/...` character device path."""
    raw = str(pam_tty or "").strip()
    if not raw:
        return None
    if not raw.startswith("/dev/"):
        raw = "/dev/" + raw.lstrip("/")
    norm = posixpath.normpath(raw)
    if not _VALID_TTY_DEV_RE.match(norm):
        return None
    return norm


def _write_all_nonblock(fd: int, data: bytes) -> None:
    """Best-effort write of full buffer to an O_NONBLOCK TTY fd."""
    view = memoryview(data)
    written = 0
    while written < len(data):
        try:
            n = os.write(fd, view[written:])
        except BlockingIOError:
            break
        if n <= 0:
            break
        written += n


def write_tty_banner(
    banner: str,
    *,
    pam_tty: str = "",
    fallback_stream: Any = None,
) -> bool:
    """Safely write a pre-formatted banner directly to the calling TTY (or stderr fallback).

    Opens the validated `/dev/...` TTY with O_NOFOLLOW | O_NONBLOCK and verifies S_ISCHR + isatty
    so an untrusted environment can never trick root into writing to a regular file or symlink.
    """
    data = banner.encode("utf-8", errors="replace")
    tty_path = resolve_safe_tty_path(pam_tty)
    if tty_path:
        flags = (
            os.O_WRONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOCTTY", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd = -1
        try:
            fd = os.open(tty_path, flags)
            st = os.fstat(fd)
            if stat.S_ISCHR(st.st_mode) and os.isatty(fd):
                _write_all_nonblock(fd, data)
                return True
        except OSError:
            pass
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

    stream = fallback_stream if fallback_stream is not None else sys.stderr
    try:
        stream.write(banner)
        stream.flush()
        return True
    except OSError:
        return False


def render_and_write_tty_banner(
    ctx: dict[str, Any],
    *,
    pam_tty: str = "",
    fallback_stream: Any = None,
) -> bool:
    """Open the validated PAM_TTY once, detect its real width/capabilities, format, and write."""
    tty_path = resolve_safe_tty_path(pam_tty)
    if tty_path:
        flags = (
            os.O_WRONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOCTTY", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd = -1
        try:
            fd = os.open(tty_path, flags)
            st = os.fstat(fd)
            if stat.S_ISCHR(st.st_mode) and os.isatty(fd):
                width = get_terminal_width(fd=fd)
                use_color = supports_color(fd=fd)
                use_unicode = supports_unicode()
                banner = format_tty_banner(
                    ctx, width=width, use_color=use_color, use_unicode=use_unicode
                )
                _write_all_nonblock(fd, banner.encode("utf-8", errors="replace"))
                return True
        except OSError:
            pass
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

    stream = fallback_stream if fallback_stream is not None else sys.stderr
    try:
        stream_fd: int | None = None
        if hasattr(stream, "fileno"):
            try:
                stream_fd = stream.fileno()
            except OSError:
                stream_fd = None
        width = get_terminal_width(fd=stream_fd)
        use_color = supports_color(fd=stream_fd, stream=stream)
        use_unicode = supports_unicode(stream=stream)
        banner = format_tty_banner(ctx, width=width, use_color=use_color, use_unicode=use_unicode)
        stream.write(banner)
        stream.flush()
        return True
    except OSError:
        return False
