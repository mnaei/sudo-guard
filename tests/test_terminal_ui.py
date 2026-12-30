"""Tests for responsive terminal UI layout, display-width wrapping, PTY sizing, and CLI rendering."""

from __future__ import annotations

import fcntl
import io
import json
import os
import pty
import struct
import termios
from pathlib import Path
from typing import Any

import pytest

from sudo_safeguard import cli
from sudo_safeguard.human_context import (
    build_human_context,
    format_tty_banner,
    render_and_write_tty_banner,
)
from sudo_safeguard.terminal_ui import (
    display_width,
    get_terminal_width,
    supports_color,
    wrap_delimited,
    wrap_text,
)
from tests.conftest import make_request


def _rich_ctx() -> dict[str, Any]:
    req = make_request(
        target_argv=[
            "install",
            "-m",
            "644",
            "/tmp/very-long-untrusted-package-dir/52unattended-upgrades-local",
            "/etc/apt/apt.conf.d/52unattended-upgrades-local",
        ],
        resolved_binary="/usr/bin/install",
        cwd="/home/alice/projects/production-workstation-automation-repo",
        stdin_is_pipe=True,
        env_overrides=["DEBIAN_FRONTEND=noninteractive", "CUSTOM_FLAG=1"],
        ancestry=[
            "sudo(77135)",
            "timeout(77134)",
            "script(77133)",
            "bash(77124)",
            "t3code(15058)",
            "systemd(1)",
        ],
    )
    resp = {
        "verdict": "DENY",
        "risk": "critical",
        "stage": "ast_guard",
        "source": "ast-guard:write-sink-persistence",
        "reason": "Write sink 'install' targets persistence path /etc/apt/apt.conf.d/52unattended-upgrades-local; manual password required.",
    }
    return build_human_context(req, resp)


def test_display_width_handles_ansi_wide_and_combining_chars() -> None:
    assert display_width("hello") == 5
    assert display_width("\033[1;31mDENY\033[0m") == 4
    # CJK wide characters occupy 2 terminal columns each
    assert display_width("安全") == 4
    # Combining acute accent occupies 0 extra columns
    assert display_width("e\u0301") == 1


def test_wrap_text_respects_width_and_handles_overlong_paths_and_wide_chars() -> None:
    long_path = "/home/alice/very/deeply/nested/directory/structure/with/a/really/long/filename.conf"
    for w in (20, 32, 50):
        lines = wrap_text(f"install --preserve-timestamps {long_path}", w)
        assert all(display_width(line) <= w for line in lines)
        assert "install" in lines[0]

    # Wide CJK characters never exceed column limit
    cjk_lines = wrap_text("安全確認テスト パスワード入力前確認", 12)
    assert all(display_width(line) <= 12 for line in cjk_lines)


def test_wrap_delimited_keeps_separators_and_chips_clean() -> None:
    chain = ["t3code(15058)", "bash(77124)", "script(77133)", "timeout(77134)", "sudo(77135)"]
    for w in (24, 36, 50, 80):
        lines = wrap_delimited(chain, " -> ", w, trailing_sep=True)
        assert all(display_width(line) <= w for line in lines)
        # Every line except the last ends cleanly with " ->" when split across lines
        if len(lines) > 1:
            assert all(line.endswith(" ->") for line in lines[:-1])

    chips = ["[target:root]", "[stdin:piped]", "[env:DEBIAN_FRONTEND]", "[script:user-owned(uid=1000)]"]
    chip_lines = wrap_delimited(chips, " ", 34)
    assert all(display_width(line) <= 34 for line in chip_lines)
    # None of the chips were broken mid-bracket
    for chip in chips:
        assert any(chip in line for line in chip_lines)


@pytest.mark.parametrize("width", [36, 40, 51, 52, 64, 75, 76, 80, 104, 140])
@pytest.mark.parametrize("use_color", [False, True])
@pytest.mark.parametrize("use_unicode", [True, False])
def test_format_tty_banner_never_overflows_at_any_width(
    width: int, use_color: bool, use_unicode: bool
) -> None:
    ctx = _rich_ctx()
    banner = format_tty_banner(ctx, width=width, use_color=use_color, use_unicode=use_unicode)
    lines = banner.rstrip("\n").splitlines()
    assert len(lines) >= 6

    for line in lines:
        assert display_width(line) <= width, f"Overflow at width={width}: {line!r} ({display_width(line)})"

    if not use_unicode:
        assert banner.isascii(), f"Non-ASCII char found in ASCII fallback mode: {banner!r}"

    # Borderless design: never emit box-drawing characters that break on narrow/resized terminals
    for ch in ("┌", "│", "└", "─"):
        assert ch not in banner

    plain_lines = [line.replace("\033[2m", "").replace("\033[0m", "") for line in lines]
    if width < 76:
        # Stacked layout when narrow/compact
        assert any(line == "Origin:" for line in plain_lines)
    else:
        # Side-by-side indented layout when wide
        assert any(line.startswith("  Origin:") and "t3code" in line for line in plain_lines)


def test_long_command_truncation_shows_omitted_char_count() -> None:
    huge = "echo " + ("a" * 320)
    ctx = build_human_context(
        make_request(target_argv=["bash", "-c", huge]),
        {"verdict": "DENY", "risk": "high", "stage": "ast_guard", "reason": "flagged"},
    )
    assert "(+" in ctx["command"] and "chars)" in ctx["command"]


def test_render_and_write_tty_banner_uses_real_pty_width_and_blocks_regular_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    ctx = _rich_ctx()

    # 1. Real PTY sized to 56 columns -> compact stacked box with every line <= 56 cols
    master_fd, slave_fd = pty.openpty()
    try:
        slave_path = os.ttyname(slave_fd)
        winsize = struct.pack("HHHH", 24, 56, 0, 0)
        fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsize)

        ok = render_and_write_tty_banner(ctx, pam_tty=slave_path)
        assert ok is True

        raw = os.read(master_fd, 16384).decode("utf-8", errors="replace").replace("\r\n", "\n")
        lines = [line for line in raw.splitlines() if line]
        assert lines
        assert all(display_width(line) <= 56 for line in lines)
        assert any(line == "Origin:" for line in lines)
    finally:
        os.close(master_fd)
        os.close(slave_fd)

    # 2. Regular file path is refused and falls back to stream cleanly
    victim = tmp_path / "regular.txt"
    victim.write_text("SAFE", encoding="utf-8")
    buf = io.StringIO()
    assert render_and_write_tty_banner(ctx, pam_tty=str(victim), fallback_stream=buf) is True
    assert victim.read_text(encoding="utf-8") == "SAFE"
    assert "sudo-safeguard" in buf.getvalue()


def test_supports_color_respects_no_color_and_dumb_term(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTty:
        def isatty(self) -> bool:
            return True

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert supports_color(stream=_FakeTty()) is True

    monkeypatch.setenv("NO_COLOR", "1")
    assert supports_color(stream=_FakeTty()) is False

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "dumb")
    assert supports_color(stream=_FakeTty()) is False


def test_get_terminal_width_respects_columns_and_clamps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "62")
    assert get_terminal_width() == 62
    monkeypatch.setenv("COLUMNS", "240")
    assert get_terminal_width() == 104
    monkeypatch.setenv("COLUMNS", "12")
    assert get_terminal_width() == 36


def test_cli_fmt_record_responsive_sanitized_and_pipe_friendly() -> None:
    rec = {
        "ts": "2026-12-29T10:45:00+00:00",
        "verdict": "DENY",
        "risk": "critical",
        "latency_ms": 14,
        "stage": "ast_guard",
        "action": "require_password",
        "target_argv": [
            "install",
            "-m",
            "644",
            "\x1b[31m/tmp/spoof\x1b[0m",
            "/etc/apt/apt.conf.d/99evil-very-long-hook-name",
        ],
        "reason": "Write sink 'install' targets persistence path /etc/apt/apt.conf.d; manual password required.",
    }

    # Wrapped interactive widths never overflow and strip untrusted ANSI from log data
    for w in (44, 60, 80, 100):
        out = cli.fmt_record(rec, width=w, use_color=False, wrap=True)
        assert "\x1b" not in out
        for line in out.splitlines():
            assert display_width(line) <= w, f"fmt_record overflow at width={w}: {line!r}"

    # Piped mode (wrap=False) preserves single-line cmd: and why: for grep/awk
    piped = cli.fmt_record(rec, use_color=False, wrap=False)
    assert len(piped.splitlines()) == 3
    assert "\x1b" not in piped


def test_cli_format_explain_report_responsive_at_multiple_widths(
    example_policy: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({**example_policy, "sys1_enabled": False}), encoding="utf-8")

    rc = cli.main([
        "explain",
        "--offline",
        "--json",
        "--policy",
        str(policy_path),
        "--",
        "install",
        "-m",
        "644",
        "/tmp/52unattended-upgrades-local",
        "/etc/apt/apt.conf.d/52unattended-upgrades-local",
    ])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)

    for w in (40, 60, 80, 104):
        rendered = cli.format_explain_report(report, width=w, use_color=False, use_unicode=True)
        for line in rendered.splitlines():
            assert display_width(line) <= w, f"explain overflow at width={w}: {line!r}"
        assert "DENY" in rendered
        assert "If approved:" in rendered
