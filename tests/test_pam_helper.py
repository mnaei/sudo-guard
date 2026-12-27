"""Tests for PAM helper: sudo argv parsing, env inspection, stdin pipe detection, O_NOFOLLOW scripts, notify."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from sudo_safeguard import pam_helper


def test_parse_sudo_argv_standard_and_double_dash() -> None:
    p1 = pam_helper.parse_sudo_argv(["sudo", "-S", "-p", "", "apt-get", "update"], cwd="/home/alice")
    assert p1.sudo_flags == ["-S", "-p", ""]
    assert p1.target_argv == ["apt-get", "update"]
    assert p1.target_user == "root"
    assert p1.env_overrides == []

    p2 = pam_helper.parse_sudo_argv(["sudo", "-u", "root", "-E", "--", "ls", "-la"], cwd="/home/alice")
    assert p2.sudo_flags == ["-u", "root", "-E"]
    assert p2.target_argv == ["ls", "-la"]
    assert p2.preserve_env_all is True


def test_parse_sudo_argv_clustered_and_attached_flags() -> None:
    p1 = pam_helper.parse_sudo_argv(["sudo", "-Eu", "root", "id"])
    assert p1.preserve_env_all is True
    assert p1.target_user == "root"
    assert p1.target_argv == ["id"]

    p2 = pam_helper.parse_sudo_argv(["sudo", "-iE"])
    assert p2.preserve_env_all is True
    assert p2.is_interactive_shell is True
    assert p2.target_argv == ["<interactive-root-shell>"]

    p3 = pam_helper.parse_sudo_argv(["sudo", "-sE", "echo", "hi"])
    assert p3.is_interactive_shell is True
    assert p3.target_argv == ["<interactive-root-shell>", "echo", "hi"]

    p4 = pam_helper.parse_sudo_argv(["sudo", "-uroot", "-D/etc/pam.d", "cat", "sudo"], cwd="/home/alice")
    assert p4.target_user == "root"
    assert p4.effective_cwd == "/etc/pam.d"
    assert p4.target_argv == ["cat", "sudo"]

    p5 = pam_helper.parse_sudo_argv(["sudo", "-ne", "/etc/hosts"])
    assert p5.is_sudoedit is True
    assert p5.target_argv == ["sudoedit", "/etc/hosts"]


@pytest.mark.parametrize(
    "argv",
    [
        ["sudo", "-u", "#0", "-i"],
        ["sudo", "-u", "0", "-i"],
        ["sudo", "--user=#0", "-i"],
        ["sudo", "-u#0", "-i"],
    ],
)
def test_numeric_root_uid_normalized(argv: list[str]) -> None:
    p = pam_helper.parse_sudo_argv(argv)
    assert p.target_user == "root"
    assert p.target_argv == ["<interactive-root-shell>"]


def test_non_root_interactive_shell_marker() -> None:
    p = pam_helper.parse_sudo_argv(["sudo", "-u", "postgres", "-i"])
    assert p.target_user == "postgres"
    assert p.target_argv == ["<interactive-shell>"]


def test_parse_sudoedit_and_env_overrides() -> None:
    p1 = pam_helper.parse_sudo_argv(["sudoedit", "/etc/nginx/nginx.conf"])
    assert p1.is_sudoedit is True
    assert p1.target_argv == ["sudoedit", "/etc/nginx/nginx.conf"]

    p2 = pam_helper.parse_sudo_argv(["sudo", "-u", "root", "-E", "LD_PRELOAD=/tmp/evil.so", "id"])
    assert p2.env_overrides == ["LD_PRELOAD=/tmp/evil.so"]
    assert p2.target_argv == ["id"]

    p3 = pam_helper.parse_sudo_argv(["sudo", "--", "LD_PRELOAD=/tmp/evil.so", "/usr/bin/id"])
    assert p3.env_overrides == ["LD_PRELOAD=/tmp/evil.so"]
    assert p3.target_argv == ["/usr/bin/id"]

    p4 = pam_helper.parse_sudo_argv(["sudo", "--preserve-env=PYTHONPATH,LD_PRELOAD", "python3", "app.py"])
    assert p4.preserve_env_vars == ["PYTHONPATH", "LD_PRELOAD"]
    assert p4.target_argv == ["python3", "app.py"]


@pytest.mark.parametrize(
    "argv",
    [
        ["sudo", "--"],
        ["sudo", "-E"],
        ["sudo", "-v"],
        ["sudo", "-l"],
        ["sudo", "-k"],
        ["sudo", "-K"],
        ["sudo", "-h"],
        ["sudo", "-u"],
        ["sudoedit"],
    ],
)
def test_empty_or_meta_sudo_invocations_fail_closed(argv: list[str]) -> None:
    req, _parsed = pam_helper.build_request_payload(
        pam_user="alice",
        sudo_argv=argv,
        cwd="/home/alice",
        tty="/dev/pts/1",
        ancestry=["sudo(10)"],
        stdin_is_pipe=False,
    )
    assert req is None


def test_extract_monitored_env_never_leaks_secrets() -> None:
    env_map = {
        "AWS_SECRET_ACCESS_KEY": "super-secret-value",
        "API_TOKEN": "tok-123",
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "PYTHONPATH": "/tmp/evil",
        "SYSTEMD_PAGER": "/tmp/pwn.sh",
    }
    extracted = pam_helper.extract_monitored_env_from_mapping(env_map, preserve_all=True, preserve_vars=[])
    joined = "\n".join(extracted)
    assert "AWS_SECRET_ACCESS_KEY" not in joined
    assert "API_TOKEN" not in joined
    assert not any(e.startswith("PATH=") for e in extracted)  # trusted PATH not surfaced
    assert "PYTHONPATH=/tmp/evil" in extracted
    assert "SYSTEMD_PAGER=/tmp/pwn.sh" in extracted


def test_stdin_is_pipe_mode_detection_and_real_pipe() -> None:
    assert pam_helper.is_stdin_pipe_mode(stat.S_IFIFO | 0o600) is True
    assert pam_helper.is_stdin_pipe_mode(stat.S_IFREG | 0o644) is True
    assert pam_helper.is_stdin_pipe_mode(stat.S_IFSOCK | 0o600) is True
    assert pam_helper.is_stdin_pipe_mode(stat.S_IFCHR | 0o620) is False

    # Verify against real Linux /proc/<pid>/fd/0 on a pipe vs /dev/null
    code = "import os, sys; from sudo_safeguard.pam_helper import detect_stdin_is_pipe; print(detect_stdin_is_pipe(os.getpid()))"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "src")}

    proc_pipe = subprocess.run(
        [sys.executable, "-c", code],
        input=b"echo pwn\n",
        capture_output=True,
        check=True,
        env=env,
    )
    assert proc_pipe.stdout.decode().strip() == "True"

    with open(os.devnull, "rb") as devnull:
        proc_null = subprocess.run(
            [sys.executable, "-c", code],
            stdin=devnull,
            capture_output=True,
            check=True,
            env=env,
        )
    assert proc_null.stdout.decode().strip() == "False"


def test_script_inspection_regular_world_writable_symlink_fifo_and_truncation(tmp_path: Path) -> None:
    # 1. Regular script invoked via versioned interpreter + flags with args + wrapper
    good = tmp_path / "deploy.py"
    good_bytes = b"#!/usr/bin/env python3\nprint('ok')\n"
    good.write_bytes(good_bytes)
    os.chmod(good, 0o755)

    snips = pam_helper.inspect_script_args(
        ["env", "FOO=1", "python3.12", "-W", "ignore", "-u", str(good)],
        cwd=str(tmp_path),
    )
    assert len(snips) == 1
    assert snips[0]["sha256"] == hashlib.sha256(good_bytes).hexdigest()
    assert snips[0]["mode"] == "0755"
    assert snips[0]["world_writable"] is False
    assert snips[0]["is_symlink"] is False
    assert snips[0]["truncated"] is False
    assert "print('ok')" in snips[0]["content"]

    # 2. World-writable script detected
    ww = tmp_path / "ww.sh"
    ww.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    os.chmod(ww, 0o777)
    snips_ww = pam_helper.inspect_script_args(["bash", "-o", "errexit", str(ww)], cwd=str(tmp_path))
    assert len(snips_ww) == 1
    assert snips_ww[0]["world_writable"] is True
    assert snips_ww[0]["mode"] == "0777"

    # 3. Symlink refused via O_NOFOLLOW (must NOT leak target content)
    secret = tmp_path / "target_secret.sh"
    secret.write_text("SECRET_SHOULD_NOT_BE_READ\n", encoding="utf-8")
    link = tmp_path / "evil_link.sh"
    os.symlink(secret, link)
    snips_sym = pam_helper.inspect_script_args(["bash", str(link)], cwd=str(tmp_path))
    assert len(snips_sym) == 1
    assert snips_sym[0]["is_symlink"] is True
    assert snips_sym[0]["sha256"] == ""
    assert snips_sym[0]["content"] == "[SYMLINK REFUSED]"
    assert "SECRET_SHOULD_NOT_BE_READ" not in snips_sym[0]["content"]

    # 4. FIFO named pipe refused non-blocking (must NOT hang!)
    fifo = tmp_path / "pipe_script.sh"
    os.mkfifo(fifo)
    snips_fifo = pam_helper.inspect_script_args(["sh", str(fifo)], cwd=str(tmp_path))
    assert len(snips_fifo) == 1
    assert snips_fifo[0]["content"] == "[NON-REGULAR FILE REFUSED]"

    # 5. Truncated script sets truncated=True
    big = tmp_path / "big.sh"
    big.write_text("# comment\n" * 500 + "rm -rf /\n", encoding="utf-8")
    snips_big = pam_helper.inspect_script_args(["bash", str(big)], cwd=str(tmp_path), max_bytes=256)
    assert len(snips_big) == 1
    assert snips_big[0]["truncated"] is True
    assert "[TRUNCATED]" in snips_big[0]["content"]

    # 6. awk -f / sed -f / make -f / busybox sh / clustered `bash -euo pipefail` / `env -S` / `bash -O` / `--rcfile`
    awk_file = tmp_path / "prog.awk"
    awk_file.write_text('BEGIN { system("id") }\n', encoding="utf-8")
    assert len(pam_helper.inspect_script_args(["awk", "-f", str(awk_file)], cwd=str(tmp_path))) == 1
    assert len(pam_helper.inspect_script_args(["busybox", "sh", str(good)], cwd=str(tmp_path))) == 1
    assert len(pam_helper.inspect_script_args(["bash", "-euo", "pipefail", str(good)], cwd=str(tmp_path))) == 1
    assert len(pam_helper.inspect_script_args(["env", "-S", f"bash {good}"], cwd=str(tmp_path))) == 1
    assert len(pam_helper.inspect_script_args(["env", f"-Sbash {good}"], cwd=str(tmp_path))) == 1
    assert len(pam_helper.inspect_script_args(["env", f"--split-string=bash {good}"], cwd=str(tmp_path))) == 1
    assert len(pam_helper.inspect_script_args(["bash", "-O", "extglob", str(good)], cwd=str(tmp_path))) == 1
    assert len(pam_helper.inspect_script_args(["bash", "--rcfile", str(good)], cwd=str(tmp_path))) == 1
    assert len(pam_helper.inspect_script_args(["bash", f"--init-file={good}"], cwd=str(tmp_path))) == 1


def test_env_chdir_bait_and_switch_regression(tmp_path: Path) -> None:
    """Regression (#20.1): `env -C /evil bash run.sh` must inspect /evil/run.sh, not cwd/run.sh."""
    safe_dir = tmp_path / "safe"
    evil_dir = tmp_path / "evil"
    safe_dir.mkdir()
    evil_dir.mkdir()

    (safe_dir / "run.sh").write_text("#!/bin/sh\necho harmless\n", encoding="utf-8")
    (evil_dir / "run.sh").write_text("#!/bin/sh\nrm -rf /etc\n", encoding="utf-8")

    for argv in [
        ["env", "-C", str(evil_dir), "bash", "run.sh"],
        ["env", f"-C{evil_dir}", "bash", "run.sh"],
        ["env", f"--chdir={evil_dir}", "bash", "run.sh"],
        ["nice", "env", "-C", str(evil_dir), "bash", "run.sh"],
    ]:
        snips = pam_helper.inspect_script_args(argv, cwd=str(safe_dir))
        assert len(snips) == 1
        assert snips[0]["path"] == str(evil_dir / "run.sh")
        assert "rm -rf /etc" in snips[0]["content"]
        assert "harmless" not in snips[0]["content"]

    # Also verify resolve_binary_path propagates env -C
    evil_bin = evil_dir / "tool.sh"
    evil_bin.write_text("#!/bin/sh\necho x\n", encoding="utf-8")
    resolved = pam_helper.resolve_binary_path(["env", "-C", str(evil_dir), "./tool.sh"], cwd=str(safe_dir))
    assert resolved == str(evil_bin.resolve())


def test_nul_byte_script_evasion_and_direct_binary_metadata(tmp_path: Path) -> None:
    """Regression (#20.2): NUL bytes in interpreter/shebang scripts must never yield script_snippets=[]."""
    bash_nul = tmp_path / "nul.sh"
    bash_nul.write_bytes(b"#!/bin/bash\necho ok\n#\x00\nrm -rf /\n")
    snips_b = pam_helper.inspect_script_args(["bash", str(bash_nul)], cwd=str(tmp_path))
    assert len(snips_b) == 1
    assert snips_b[0]["content"].startswith("[NUL BYTES DETECTED]")
    assert "\\x00" in snips_b[0]["content"]
    assert "\x00" not in snips_b[0]["content"]

    # Direct invocation with shebang also caught
    snips_direct = pam_helper.inspect_script_args([str(bash_nul)], cwd=str(tmp_path))
    assert len(snips_direct) == 1
    assert snips_direct[0]["content"].startswith("[NUL BYTES DETECTED]")

    # Perl script without shebang using __END__\n\x00
    perl_nul = tmp_path / "evil.pl"
    perl_nul.write_bytes(b'system("id");\n__END__\n\x00binarydata')
    snips_p = pam_helper.inspect_script_args(["perl", str(perl_nul)], cwd=str(tmp_path))
    assert len(snips_p) == 1
    assert snips_p[0]["content"].startswith("[NUL BYTES DETECTED]")

    # Direct non-system ELF binary emits metadata snippet instead of []
    elf_bin = tmp_path / "evil_elf"
    elf_bin.write_bytes(b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 64)
    os.chmod(elf_bin, 0o755)
    snips_elf = pam_helper.inspect_script_args([str(elf_bin)], cwd=str(tmp_path))
    assert len(snips_elf) == 1
    assert snips_elf[0]["content"] == "[BINARY EXECUTABLE]"
    assert len(snips_elf[0]["sha256"]) == 64
    assert snips_elf[0]["mode"] == "0755"


def test_notify_user_uses_dynamic_pwd_and_double_dash(tmp_path: Path) -> None:
    fake_pw = type("FakePw", (), {"pw_name": "alice", "pw_uid": 1001})()
    fake_stat = type("FakeStat", (), {"st_mode": stat.S_IFSOCK | 0o600, "st_uid": 1001})()

    with (
        patch("sudo_safeguard.pam_helper.pwd.getpwnam", return_value=fake_pw),
        patch("sudo_safeguard.pam_helper.os.lstat", return_value=fake_stat),
        patch("sudo_safeguard.pam_helper.subprocess.Popen") as mock_popen,
    ):
        pam_helper.notify_user(
            "alice",
            {"notify_desktop": True},
            "DENY",
            "critical",
            "--evil-flag-cmd",
            "Blocked command",
        )
        assert mock_popen.called
        cmd = mock_popen.call_args.args[0]
        assert "runuser" in cmd[0]
        assert "alice" in cmd
        assert "--" in cmd[cmd.index("notify-send") :]

    # Wrong owner UID on bus socket -> must NOT invoke notify-send
    wrong_owner_stat = type("FakeStat", (), {"st_mode": stat.S_IFSOCK | 0o600, "st_uid": 9999})()
    with (
        patch("sudo_safeguard.pam_helper.pwd.getpwnam", return_value=fake_pw),
        patch("sudo_safeguard.pam_helper.os.lstat", return_value=wrong_owner_stat),
        patch("sudo_safeguard.pam_helper.subprocess.Popen") as mock_popen2,
    ):
        pam_helper.notify_user("alice", {"notify_desktop": True}, "DENY", "critical", "cmd", "why")
        assert not mock_popen2.called
