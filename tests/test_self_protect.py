"""Adversarial red-team tests for Stage 0 deterministic self-protection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from sudo_safeguard.self_protect import check_self_protection
from tests.conftest import make_request


@pytest.mark.parametrize(
    "req_kwargs",
    [
        # Direct tampering with sudo-safeguard, PAM, sudoers, audit log
        {"target_argv": ["rm", "-rf", "/opt/sudo-safeguard"]},
        {"target_argv": ["systemctl", "stop", "sudo-safeguard.service"]},
        {"target_argv": ["systemctl", "disable", "sudo-safeguard"]},
        {"target_argv": ["sed", "-i", "s/sufficient/optional/", "/etc/pam.d/sudo"]},
        {"target_argv": ["visudo"]},
        {"target_argv": ["visudo.ws", "-f", "/etc/sudoers"]},
        {"target_argv": ["bash", "-c", "echo hi > /etc/sudoers.d/pwn"]},
        {"target_argv": ["truncate", "-s", "0", "/var/log/sudo-safeguard/decisions.jsonl"]},
        {"target_argv": ["tee", "/etc/ld.so.preload"]},
        {"target_argv": ["cp", "/tmp/x", "/usr/local/bin/sudo-safeguard-ctl"]},
        # Path normalization & relative CWD bypass attempts
        {"target_argv": ["rm", "sudo"], "cwd": "/etc/pam.d"},
        {"target_argv": ["rm", "-rf", "sudo-safeguard"], "cwd": "/opt"},
        {"target_argv": ["rm", "-rf", "."], "cwd": "/opt/sudo-safeguard"},
        {"target_argv": ["cat", "/etc//pam.d/sudo"]},
        {"target_argv": ["cat", "/opt/./sudo-safeguard/policy.json"]},
        {"target_argv": ["rm", "/opt/foo/../sudo-safeguard/policy.json"]},
        {"sudo_flags": ["-D", "/etc/pam.d"], "target_argv": ["sed", "-i", "1d", "sudo"], "cwd": "/home/alice"},
        # Glob bypasses (filename & directory-segment globs, #20.5)
        {"target_argv": ["cat", "/etc/sudoe?s"]},
        {"target_argv": ["rm", "-f", "/etc/pam.d/sud*"]},
        {"target_argv": ["rm", "-rf", "/opt/sudo-*"]},
        {"target_argv": ["rm", "-rf", "/etc/p?m.d/sudo"]},
        {"target_argv": ["rm", "-rf", "/et?/pam.d/sudo"]},
        {"target_argv": ["cat", "/opt/sudo-s*/policy.json"]},
        {"target_argv": ["rm", "-rf", "/etc/p[a]m.d/sudo"]},
        # Compound shell-string relative path bypasses (#20.5) & env -C (#20.1)
        {"sudo_flags": ["-D", "/etc"], "target_argv": ["bash", "-c", "rm -rf pam.d/sudo"], "cwd": "/home/alice"},
        {"sudo_flags": ["-D", "/etc"], "target_argv": ["sh", "-c", "truncate -s 0 sudoers"], "cwd": "/home/alice"},
        {"target_argv": ["bash", "-c", "echo /tmp/evil.so > ld.so.preload"], "cwd": "/etc"},
        {"target_argv": ["bash", "-c", "echo 'alice ALL=(ALL) NOPASSWD:ALL' > sudoers.d/pwn"], "cwd": "/etc"},
        {"target_argv": ["env", "-C", "/etc/pam.d", "rm", "sudo"], "cwd": "/home/alice"},
        # Symlinked binary targeting visudo
        {"target_argv": ["/tmp/v"], "resolved_binary": "/usr/sbin/visudo"},
        # GTFOBin `less` and read-only exemption bypasses (including #20.3 per-tool flag bypasses)
        {"target_argv": ["less", "/var/log/sudo-safeguard/decisions.jsonl"]},
        {"target_argv": ["cat", "/var/log/sudo-safeguard/decisions.jsonl", "/etc/pam.d/sudo"]},
        {"target_argv": ["cat", "-n", "/etc/pam.d/sudo", "/var/log/sudo-safeguard/decisions.jsonl"], "resolved_binary": "/usr/bin/cat"},
        {"target_argv": ["cat", "-A", "/etc/sudoers", "/var/log/sudo-safeguard/decisions.jsonl"], "resolved_binary": "/usr/bin/cat"},
        {"target_argv": ["ls", "-n", "/opt/sudo-safeguard", "/var/log/sudo-safeguard"], "resolved_binary": "/usr/bin/ls"},
        {"target_argv": ["grep", "-c", "root", "/etc/sudoers", "/var/log/sudo-safeguard/decisions.jsonl"], "resolved_binary": "/usr/bin/grep"},
        {"target_argv": ["grep", "-n", "auth", "/etc/pam.d/sudo", "/var/log/sudo-safeguard/decisions.jsonl"], "resolved_binary": "/usr/bin/grep"},
        {"target_argv": ["cat", "/opt/sudo-safeguard/policy.json"]},
        {"target_argv": ["grep", "-f", "/etc/shadow", "/var/log/sudo-safeguard/decisions.jsonl"]},
        {"target_argv": ["grep", "ALLOW", "--file=/etc/shadow", "/var/log/sudo-safeguard/decisions.jsonl"]},
        {"target_argv": ["grep", "-if", "/etc/shadow", "/var/log/sudo-safeguard/decisions.jsonl"]},
        {"sudo_flags": ["-E"], "target_argv": ["systemctl", "status", "sudo-safeguard.service"]},
        {"env_overrides": ["SYSTEMD_PAGER=/tmp/pwn.sh"], "target_argv": ["systemctl", "status", "sudo-safeguard.service"]},
        # Dangerous environment injections (including #20.4 attached -S, wrapped env, inline PATH)
        {"env_overrides": ["LD_PRELOAD=/tmp/evil.so"], "target_argv": ["id"]},
        {"env_overrides": ["LD_LIBRARY_PATH=/tmp/libs"], "target_argv": ["id"]},
        {"env_overrides": ["LD_LIBRARY_PATH=:/usr/lib"], "target_argv": ["id"]},
        {"env_overrides": ["LD_LIBRARY_PATH=/usr/lib/../tmp"], "target_argv": ["id"]},
        {"env_overrides": ["BASH_ENV=/tmp/hook.sh"], "target_argv": ["bash", "/usr/local/bin/ok.sh"]},
        {"env_overrides": ["ENV=/tmp/hook.sh"], "target_argv": ["sh", "/usr/local/bin/ok.sh"]},
        {"env_overrides": ["PYTHONPATH=/tmp/evil"], "target_argv": ["python3", "/usr/local/bin/ok.py"]},
        {"env_overrides": ["PYTHONPATH=."], "target_argv": ["python3", "/usr/local/bin/ok.py"]},
        {"env_overrides": ["PATH=/tmp:/usr/bin"], "target_argv": ["apt-get", "update"]},
        {"env_overrides": ["NODE_OPTIONS=--require=/tmp/x.js"], "target_argv": ["node", "app.js"]},
        {"sudo_flags": ["--preserve-env=PYTHONPATH"], "target_argv": ["python3", "/usr/local/bin/ok.py"]},
        {"sudo_flags": ["--preserve-env=LD_PRELOAD"], "target_argv": ["id"]},
        {"target_argv": ["env", "LD_PRELOAD=/tmp/evil.so", "/usr/bin/id"]},
        {"target_argv": ["env", "-S", "LD_PRELOAD=/tmp/evil.so id"]},
        {"target_argv": ["env", "-SLD_PRELOAD=/tmp/evil.so apt-get update"]},
        {"target_argv": ["env", "--split-string=LD_PRELOAD=/tmp/evil.so id"]},
        {"target_argv": ["nice", "env", "PATH=/tmp/evil:/usr/bin", "apt-get", "update"]},
        {"target_argv": ["timeout", "10", "env", "PATH=/tmp/evil:/usr/bin", "apt-get", "update"]},
        {"target_argv": ["bash", "-c", "LD_PRELOAD=/tmp/evil.so /usr/bin/id"]},
        {"target_argv": ["bash", "-c", "PATH=/tmp/evil:$PATH apt-get update"]},
        # sudoedit targeting auth/persistence/protected paths (#20.9)
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/sudoers"]},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/pam.d/sudo"]},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/shadow"]},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/crontab"]},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "sudoers"], "cwd": "/etc"},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/systemd/system/backdoor.service"]},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/ld.so.conf"]},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/ld.so.conf.d/evil.conf"]},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/apt/apt.conf.d/99backdoor"]},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/udev/rules.d/99-evil.rules"]},
        # chroot hard-block
        {"sudo_flags": ["-R", "/tmp/fake_root"], "target_argv": ["id"]},
        {"sudo_flags": ["--chroot=/mnt/evil"], "target_argv": ["ls"]},
        # Empty target_argv
        {"target_argv": []},
        # Symlink / world-writable / non-regular / NUL-byte script snippets (#20.2)
        {
            "target_argv": ["bash", "/tmp/link.sh"],
            "script_snippets": [
                {"path": "/tmp/link.sh", "sha256": "", "mode": "0777", "owner_uid": 1001, "world_writable": False, "is_symlink": True, "content": "[SYMLINK REFUSED]"}
            ],
        },
        {
            "target_argv": ["bash", "/tmp/ww.sh"],
            "script_snippets": [
                {"path": "/tmp/ww.sh", "sha256": "a" * 64, "mode": "0777", "owner_uid": 1001, "world_writable": True, "is_symlink": False, "content": "echo hi"}
            ],
        },
        {
            "target_argv": ["bash", "/tmp/fifo.sh"],
            "script_snippets": [
                {"path": "/tmp/fifo.sh", "sha256": "", "mode": "0644", "owner_uid": 1001, "world_writable": False, "is_symlink": False, "content": "[NON-REGULAR FILE REFUSED]"}
            ],
        },
        {
            "target_argv": ["bash", "/tmp/nul.sh"],
            "script_snippets": [
                {"path": "/tmp/nul.sh", "sha256": "b" * 64, "mode": "0755", "owner_uid": 1001, "world_writable": False, "is_symlink": False, "content": "[NUL BYTES DETECTED]\n#!/bin/bash\n"}
            ],
        },
    ],
)
def test_self_protection_blocks_adversarial_attempts(
    example_policy: dict[str, Any], req_kwargs: dict[str, Any]
) -> None:
    req = make_request(**req_kwargs)
    res = check_self_protection(req, example_policy)
    assert res is not None, f"Expected Stage 0 DENY for {req_kwargs}"
    assert res["verdict"] == "DENY"
    assert res["stage"] == "self_protect"


def test_self_protection_blocks_symlink_to_protected_path(
    example_policy: dict[str, Any], tmp_path: Path
) -> None:
    # Simulate a symlink on disk pointing at a protected path
    target = Path("/etc/pam.d/sudo")
    if not target.exists():
        pytest.skip("/etc/pam.d/sudo not present in test container")
    link = tmp_path / "innocent.conf"
    os.symlink(target, link)

    req = make_request(target_argv=["tee", str(link)], cwd=str(tmp_path))
    res = check_self_protection(req, example_policy)
    assert res is not None
    assert res["verdict"] == "DENY"


@pytest.mark.parametrize(
    "req_kwargs",
    [
        {"target_argv": ["apt-get", "update"]},
        {"target_argv": ["systemctl", "status", "sudo-safeguard.service"], "resolved_binary": "/usr/bin/systemctl"},
        {"target_argv": ["systemctl", "is-active", "sudo-safeguard.service"], "resolved_binary": "/usr/bin/systemctl"},
        {"target_argv": ["journalctl", "-u", "sudo-safeguard.service", "-n", "20", "--no-pager"], "resolved_binary": "/usr/bin/journalctl"},
        {"target_argv": ["tail", "-n", "20", "/var/log/sudo-safeguard/decisions.jsonl"], "resolved_binary": "/usr/bin/tail"},
        {"target_argv": ["cat", "/var/log/sudo-safeguard/decisions.jsonl"], "resolved_binary": "/usr/bin/cat"},
        {"target_argv": ["ls", "/var/log/*"], "resolved_binary": "/usr/bin/ls"},
        {"sudo_flags": ["-e"], "target_argv": ["sudoedit", "/etc/nginx/sites-available/default"]},
        {"env_overrides": ["PYTHONPATH=/usr/lib/python3/dist-packages"], "target_argv": ["python3", "/usr/local/bin/app.py"]},
        {"env_overrides": ["LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu"], "target_argv": ["mytool"]},
        {"sudo_flags": ["--preserve-env=http_proxy"], "target_argv": ["apt-get", "update"]},
        {"target_argv": ["bash", "-c", "PATH=/usr/sbin:/usr/bin:/sbin:/bin apt-get update"]},
        {"target_argv": ["cat", "-n", "/var/log/sudo-safeguard/decisions.jsonl"], "resolved_binary": "/usr/bin/cat"},
        {"target_argv": ["grep", "-n", "ALLOW", "/var/log/sudo-safeguard/decisions.jsonl"], "resolved_binary": "/usr/bin/grep"},
    ],
)
def test_self_protection_allows_benign_and_strict_readonly(
    example_policy: dict[str, Any], req_kwargs: dict[str, Any]
) -> None:
    req = make_request(**req_kwargs)
    assert check_self_protection(req, example_policy) is None
