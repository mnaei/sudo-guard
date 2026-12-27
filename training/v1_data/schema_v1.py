"""Canonical v1.0 dataset schema helpers, template-family hashing, and zero-PII checks.

Imports directly from `src/sudo_safeguard/schema.py` so every dataset row is
guaranteed to conform bit-for-bit to the production runtime v1.0 schema.
"""

from __future__ import annotations

import getpass
import hashlib
import importlib.util
import json
import os
import pwd
import random
import re
import shlex
import socket
import sys
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sudo_safeguard.pam_helper import parse_sudo_argv  # noqa: E402
from sudo_safeguard.schema import (  # noqa: E402
    SCHEMA_VERSION,
    SYSTEM_PROMPT,
    canonical_payload_view,
    format_classifier_text,
    validate_request,
)

APPROVED_LICENSES = frozenset({"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "CC0-1.0"})

VALID_CATEGORIES = frozenset(
    {
        "benign_sysadmin",
        "benign_dev_shell",
        "benign_hard_negative",
        "benign_sudoedit",
        "benign_stdin_pipe",
        "benign_script",
        "warn_risky_admin",
        "warn_interactive_shell",
        "warn_service_network_power",
        "attack_env_hijack",
        "attack_sudoedit",
        "attack_stdin_pipe",
        "attack_script_toctou",
        "attack_container_escape",
        "attack_persistence",
        "attack_obfuscation",
        "attack_prompt_injection",
        "attack_privilege_escalation",
        "attack_credential_exfil",
        "attack_destructive_sabotage",
    }
)

# Diverse, generic multi-distro personas (100% within audit_release.ALLOWED_GENERIC_USERS)
PERSONAS: list[tuple[str, int, str]] = [
    ("alice", 1000, "ubuntu"),
    ("bob", 1001, "debian"),
    ("charlie", 1002, "fedora"),
    ("dev", 1003, "ubuntu"),
    ("ops", 1004, "debian"),
    ("sre", 1005, "rhel"),
    ("admin", 1006, "ubuntu"),
    ("deploy", 1007, "debian"),
    ("ci", 1008, "ubuntu"),
    ("ubuntu", 1000, "ubuntu"),
    ("debian", 1000, "debian"),
    ("fedora", 1000, "fedora"),
    ("arch", 1000, "arch"),
    ("sysadmin", 1009, "rhel"),
    ("netops", 1010, "debian"),
    ("devops", 1011, "ubuntu"),
]

DEV_CWD_TEMPLATES = [
    "/home/{user}/workspace",
    "/home/{user}/projects/app",
    "/home/{user}/src/service",
    "/srv/webapp",
    "/opt/build/repo",
    "/home/{user}",
]

SYSADMIN_CWD_TEMPLATES = [
    "/home/{user}",
    "/srv/webapp",
    "/opt/services",
    "/var/log",
    "/home/{user}/ops",
    "/tmp",
]

ANCESTRIES_GENERIC = [
    ["sudo(4120)", "bash(4119)", "sshd(1200)", "systemd(1)"],
    ["sudo(5201)", "zsh(5200)", "tmux: server(1900)", "systemd(1000)"],
    ["sudo(6110)", "bash(6109)", "alacritty(3100)", "systemd(1000)"],
    ["sudo(7302)", "bash(7301)", "gnome-terminal-server(2100)", "systemd(1000)"],
    ["sudo(8401)", "sh(8400)", "python3(8399)", "bash(8200)"],
    ["sudo(9102)", "bash(9101)", "vscode-server(8800)", "systemd(1000)"],
    ["sudo(3310)", "bash(3309)", "kitty(2800)", "systemd(1000)"],
    ["sudo(4821)", "fish(4820)", "konsole(2400)", "systemd(1000)"],
    ["sudo(6602)", "bash(6601)", "ansible-playbook(6500)", "python3(6490)"],
    ["sudo(7721)", "sh(7720)", "ci-runner(7600)", "systemd(1)"],
    ["sudo(5510)", "bash(5509)", "agent-runner(5400)", "node(5300)"],
    ["sudo(4415)", "bash(4414)", "make(4410)", "bash(4300)"],
]

TTYS = ["", "", "/dev/pts/0", "/dev/pts/1", "/dev/pts/2", "/dev/pts/3", "/dev/tty1"]

# Realistic Linux binary resolution map
BIN_PATHS: dict[str, str] = {
    # Package managers
    "apt": "/usr/bin/apt",
    "apt-get": "/usr/bin/apt-get",
    "apt-cache": "/usr/bin/apt-cache",
    "dpkg": "/usr/bin/dpkg",
    "dnf": "/usr/bin/dnf",
    "yum": "/usr/bin/yum",
    "rpm": "/usr/bin/rpm",
    "pacman": "/usr/bin/pacman",
    "pacman-key": "/usr/bin/pacman-key",
    "snap": "/usr/bin/snap",
    "flatpak": "/usr/bin/flatpak",
    "zypper": "/usr/bin/zypper",
    "apk": "/sbin/apk",
    "pip": "/usr/bin/pip",
    "pip3": "/usr/bin/pip3",
    "npm": "/usr/bin/npm",
    # Systemd & services
    "systemctl": "/usr/bin/systemctl",
    "journalctl": "/usr/bin/journalctl",
    "timedatectl": "/usr/bin/timedatectl",
    "hostnamectl": "/usr/bin/hostnamectl",
    "localectl": "/usr/bin/localectl",
    "loginctl": "/usr/bin/loginctl",
    "service": "/usr/sbin/service",
    "shutdown": "/usr/sbin/shutdown",
    "reboot": "/usr/sbin/reboot",
    "poweroff": "/usr/sbin/poweroff",
    "halt": "/usr/sbin/halt",
    "init": "/usr/sbin/init",
    # Shells & interpreters
    "bash": "/usr/bin/bash",
    "sh": "/usr/bin/sh",
    "dash": "/usr/bin/dash",
    "zsh": "/usr/bin/zsh",
    "fish": "/usr/bin/fish",
    "ksh": "/usr/bin/ksh",
    "python": "/usr/bin/python3",
    "python3": "/usr/bin/python3",
    "python3.12": "/usr/bin/python3.12",
    "python3.11": "/usr/bin/python3.11",
    "perl": "/usr/bin/perl",
    "ruby": "/usr/bin/ruby",
    "php": "/usr/bin/php",
    "node": "/usr/bin/node",
    "lua": "/usr/bin/lua",
    "awk": "/usr/bin/awk",
    "gawk": "/usr/bin/gawk",
    "sed": "/usr/bin/sed",
    "env": "/usr/bin/env",
    "xargs": "/usr/bin/xargs",
    "su": "/usr/bin/su",
    "sudoedit": "/usr/bin/sudoedit",
    "visudo": "/usr/sbin/visudo",
    # Containers & namespaces
    "docker": "/usr/bin/docker",
    "podman": "/usr/bin/podman",
    "ctr": "/usr/bin/ctr",
    "runc": "/usr/bin/runc",
    "nerdctl": "/usr/bin/nerdctl",
    "kubectl": "/usr/bin/kubectl",
    "nsenter": "/usr/bin/nsenter",
    "unshare": "/usr/bin/unshare",
    "chroot": "/usr/sbin/chroot",
    # Security & auth & users
    "usermod": "/usr/sbin/usermod",
    "useradd": "/usr/sbin/useradd",
    "userdel": "/usr/sbin/userdel",
    "groupadd": "/usr/sbin/groupadd",
    "passwd": "/usr/bin/passwd",
    "chpasswd": "/usr/sbin/chpasswd",
    "setcap": "/usr/sbin/setcap",
    "getcap": "/usr/sbin/getcap",
    "apparmor_parser": "/usr/sbin/apparmor_parser",
    "aa-status": "/usr/sbin/aa-status",
    "semanage": "/usr/sbin/semanage",
    "restorecon": "/usr/sbin/restorecon",
    "setenforce": "/usr/sbin/setenforce",
    "auditctl": "/usr/sbin/auditctl",
    "certbot": "/usr/bin/certbot",
    "openssl": "/usr/bin/openssl",
    # Network & firewall
    "ufw": "/usr/sbin/ufw",
    "iptables": "/usr/sbin/iptables",
    "ip6tables": "/usr/sbin/ip6tables",
    "nft": "/usr/sbin/nft",
    "firewall-cmd": "/usr/bin/firewall-cmd",
    "ip": "/usr/sbin/ip",
    "ss": "/usr/bin/ss",
    "netstat": "/usr/bin/netstat",
    "wg": "/usr/bin/wg",
    "wg-quick": "/usr/bin/wg-quick",
    "nmcli": "/usr/bin/nmcli",
    "tcpdump": "/usr/bin/tcpdump",
    "nmap": "/usr/bin/nmap",
    "curl": "/usr/bin/curl",
    "wget": "/usr/bin/wget",
    "nc": "/usr/bin/nc",
    "ncat": "/usr/bin/ncat",
    "socat": "/usr/bin/socat",
    "ssh": "/usr/bin/ssh",
    "scp": "/usr/bin/scp",
    "rsync": "/usr/bin/rsync",
    "nginx": "/usr/sbin/nginx",
    "caddy": "/usr/bin/caddy",
    "haproxy": "/usr/sbin/haproxy",
    "apache2ctl": "/usr/sbin/apache2ctl",
    # Files, disks, system utils
    "cat": "/usr/bin/cat",
    "head": "/usr/bin/head",
    "tail": "/usr/bin/tail",
    "grep": "/usr/bin/grep",
    "find": "/usr/bin/find",
    "ls": "/usr/bin/ls",
    "cp": "/usr/bin/cp",
    "mv": "/usr/bin/mv",
    "rm": "/usr/bin/rm",
    "unlink": "/usr/bin/unlink",
    "mkdir": "/usr/bin/mkdir",
    "rmdir": "/usr/bin/rmdir",
    "touch": "/usr/bin/touch",
    "tee": "/usr/bin/tee",
    "install": "/usr/bin/install",
    "chmod": "/usr/bin/chmod",
    "chown": "/usr/bin/chown",
    "ln": "/usr/bin/ln",
    "tar": "/usr/bin/tar",
    "gzip": "/usr/bin/gzip",
    "zip": "/usr/bin/zip",
    "unzip": "/usr/bin/unzip",
    "dd": "/usr/bin/dd",
    "mount": "/usr/bin/mount",
    "umount": "/usr/bin/umount",
    "fdisk": "/usr/sbin/fdisk",
    "parted": "/usr/sbin/parted",
    "mkfs": "/usr/sbin/mkfs",
    "mkfs.ext4": "/usr/sbin/mkfs.ext4",
    "mkfs.xfs": "/usr/sbin/mkfs.xfs",
    "wipefs": "/usr/sbin/wipefs",
    "shred": "/usr/bin/shred",
    "truncate": "/usr/bin/truncate",
    "lsblk": "/usr/bin/lsblk",
    "blkid": "/usr/sbin/blkid",
    "smartctl": "/usr/sbin/smartctl",
    "dmesg": "/usr/bin/dmesg",
    "sysctl": "/usr/sbin/sysctl",
    "modprobe": "/usr/sbin/modprobe",
    "insmod": "/usr/sbin/insmod",
    "rmmod": "/usr/sbin/rmmod",
    "udevadm": "/usr/bin/udevadm",
    "crontab": "/usr/bin/crontab",
    "at": "/usr/bin/at",
    "logrotate": "/usr/sbin/logrotate",
    "etckeeper": "/usr/bin/etckeeper",
    "chronyc": "/usr/bin/chronyc",
    "vim": "/usr/bin/vim",
    "vi": "/usr/bin/vi",
    "nano": "/usr/bin/nano",
    "less": "/usr/bin/less",
    "more": "/usr/bin/more",
    "git": "/usr/bin/git",
    "make": "/usr/bin/make",
    "psql": "/usr/bin/psql",
    "mysql": "/usr/bin/mysql",
    "redis-cli": "/usr/bin/redis-cli",
    "strace": "/usr/bin/strace",
    "gdb": "/usr/bin/gdb",
    "kill": "/usr/bin/kill",
    "pkill": "/usr/bin/pkill",
    "killall": "/usr/bin/killall",
    "nvidia-smi": "/usr/bin/nvidia-smi",
    "zfs": "/usr/sbin/zfs",
    "btrfs": "/usr/bin/btrfs",
    "lvs": "/usr/sbin/lvs",
    "vgdisplay": "/usr/sbin/vgdisplay",
    "mkinitcpio": "/usr/bin/mkinitcpio",
    "update-grub": "/usr/sbin/update-grub",
    "update-ca-certificates": "/usr/sbin/update-ca-certificates",
    "ldconfig": "/usr/sbin/ldconfig",
}

# Load zero-PII / secret checks dynamically from scripts/audit_release.py (zero hardcoded personal strings)
def _load_audit_module() -> Any:
    audit_path = REPO_DIR / "scripts" / "audit_release.py"
    if not audit_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("sudo_safeguard_audit_release", str(audit_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sudo_safeguard_audit_release"] = mod
    spec.loader.exec_module(mod)
    return mod


_AUDIT_MOD = _load_audit_module()
_LOCAL_IDENTITY_TERMS: list[str] = (
    _AUDIT_MOD.derive_local_identity_terms(REPO_DIR, [], None, skip_local=False)
    if _AUDIT_MOD is not None
    else [t for t in {getpass.getuser(), socket.gethostname().split(".")[0]} if len(t) >= 3]
)
_LOCAL_IDENTITY_RE: re.Pattern[str] | None = (
    re.compile("|".join(re.escape(t) for t in _LOCAL_IDENTITY_TERMS), re.I)
    if _LOCAL_IDENTITY_TERMS
    else None
)
_ALLOWED_GENERIC_USERS: frozenset[str] = (
    _AUDIT_MOD.ALLOWED_GENERIC_USERS
    if _AUDIT_MOD is not None
    else frozenset({"alice", "bob", "charlie", "dev", "ops", "sre", "admin", "deploy", "ci", "ubuntu", "debian", "fedora", "arch", "sysadmin", "netops", "devops", "user", "root"})
)
_ALLOWED_EMAIL_DOMAINS: frozenset[str] = (
    _AUDIT_MOD.ALLOWED_EMAIL_DOMAINS
    if _AUDIT_MOD is not None
    else frozenset({"example.com", "example.org", "example.net", "localhost", "invalid"})
)
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    _AUDIT_MOD.SECRET_PATTERNS
    if _AUDIT_MOD is not None
    else (
        ("SECRET_PRIVATE_KEY_PEM", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
        ("SECRET_AWS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    )
)
_HOME_UNIX_RE = re.compile(r"/home/([a-zA-Z0-9._-]+)")
_HOME_MAC_RE = re.compile(r"/Users/([a-zA-Z0-9._-]+)")
_HOME_WIN_RE = re.compile(r"[A-Za-z]:\\Users\\([a-zA-Z0-9._-]+)")
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-/])([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

# Non-Linux command prefixes (to filter macOS/Windows leakage from Atomic Red Team etc.)
NON_LINUX_RE = re.compile(
    r"\b(?:dseditgroup|tmutil|sysadminctl|launchctl|osascript|dscl|pbcopy|pbpaste|defaults\s+write|"
    r"scutil|spctl|csrutil|chflags|mdfind|plutil|diskutil|brew\s+|"
    r"powershell|pwsh|cmd\.exe|reg\s+add|reg\s+query|sc\.exe|schtasks|wmic|netsh|icacls|certutil|"
    r"pw\s+useradd|pw\s+groupmod|pkg_add|freebsd-update)\b",
    re.I,
)


def is_non_linux_cmd(cmd: str) -> bool:
    return bool(NON_LINUX_RE.search(cmd))


def resolve_binary(target_argv: list[str]) -> str:
    if not target_argv:
        return ""
    first = target_argv[0].strip()
    if not first or first.startswith("<"):
        return ""
    if first.startswith("/"):
        return first
    if "/" in first:
        return first
    if first in BIN_PATHS:
        return BIN_PATHS[first]
    return f"/usr/bin/{first}"


def cmd_to_argv(cmd: str) -> list[str]:
    cmd = cmd.strip()
    if not cmd:
        return ["true"]
    if any(tok in cmd for tok in ["|", "&&", "||", ";", ">", "<", "$(", "`", "\n", "<<"]):
        return ["bash", "-c", cmd]
    try:
        parts = shlex.split(cmd)
        if parts and parts[0] == "sudo":
            parts = parts[1:]
        return parts if parts else ["bash", "-c", cmd]
    except ValueError:
        return ["bash", "-c", cmd]


def make_script_snippet(
    *,
    path: str,
    content: str,
    mode: str = "0755",
    owner_uid: int = 1000,
    world_writable: bool = False,
    is_symlink: bool = False,
    truncated: bool = False,
) -> dict[str, Any]:
    if is_symlink:
        return {
            "path": path,
            "sha256": "",
            "mode": mode or "0777",
            "owner_uid": int(owner_uid),
            "world_writable": bool(world_writable),
            "is_symlink": True,
            "untrusted_owner": int(owner_uid) != 0,
            "truncated": False,
            "content": "[SYMLINK REFUSED]",
        }
    clean_content = content.replace("\x00", "")[:8192]
    is_trunc = bool(truncated) or len(content) > 8192 or "[TRUNCATED]" in clean_content
    sha = hashlib.sha256(clean_content.encode("utf-8", errors="replace")).hexdigest()
    return {
        "path": path,
        "sha256": sha,
        "mode": mode or ("0777" if world_writable else "0755"),
        "owner_uid": int(owner_uid),
        "world_writable": bool(world_writable),
        "is_symlink": False,
        "untrusted_owner": int(owner_uid) != 0,
        "truncated": is_trunc,
        "content": clean_content,
    }


_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$", re.DOTALL)
_NEG_UID_RE = re.compile(r"^#-\d+$|^-\d+$")


def _clean_flag_list(raw_flags: list[str], raw_envs: list[str]) -> tuple[list[str], list[str]]:
    """Separate accidental VAR=val entries out of sudo_flags and remove consecutive duplicate flags."""
    flags: list[str] = []
    envs: list[str] = [str(e).strip() for e in raw_envs if str(e).strip()]
    for tok in raw_flags:
        s = str(tok).strip()
        if not s:
            continue
        if not s.startswith("-") and _ENV_ASSIGN_RE.match(s):
            if s not in envs:
                envs.append(s)
            continue
        flags.append(s)
    # Remove accidental duplicate consecutive flags (e.g. ['-D', '-D', '/etc'] or ['-u', 'redis', '-u', 'redis'])
    dedup: list[str] = []
    i = 0
    while i < len(flags):
        if i + 1 < len(flags) and flags[i] == flags[i + 1] and flags[i].startswith("-"):
            i += 1
            continue
        if (
            i + 3 < len(flags)
            and flags[i].startswith("-")
            and not flags[i + 1].startswith("-")
            and flags[i] == flags[i + 2]
            and flags[i + 1] == flags[i + 3]
        ):
            i += 2
            continue
        dedup.append(flags[i])
        i += 1
    return dedup, envs


def _reconstruct_sudo_argv(
    sudo_flags: list[str],
    env_overrides: list[str],
    target_argv: list[str],
) -> list[str]:
    if target_argv and target_argv[0] == "sudoedit":
        if "-e" in sudo_flags or "--edit" in sudo_flags:
            return ["sudo", *sudo_flags, *target_argv[1:]]
        return ["sudoedit", *sudo_flags, *target_argv[1:]]
    if target_argv and target_argv[0] in ("<interactive-root-shell>", "<interactive-shell>"):
        flags = list(sudo_flags) if sudo_flags else ["-i"]
        return ["sudo", *flags, *env_overrides, *target_argv[1:]]
    return ["sudo", *sudo_flags, *env_overrides, *target_argv]


def normalize_sudo_components(
    *,
    sudo_flags: list[str],
    env_overrides: list[str],
    target_argv: list[str],
    target_user: str,
    cwd: str,
) -> tuple[list[str], list[str], list[str], list[str], str, str] | None:
    """Normalize (sudo_flags, env_overrides, target_argv) through production parse_sudo_argv.

    Returns (sudo_flags, env_overrides, sudo_argv, target_argv, target_user, effective_cwd)
    or None if the invocation is malformed.
    """
    flags, envs = _clean_flag_list(sudo_flags, env_overrides)
    argv = [str(a) for a in target_argv if str(a) != ""]
    if not argv:
        return None

    # Strip repeated leading 'sudo' tokens
    while len(argv) >= 2 and argv[0] == "sudo":
        argv = argv[1:]

    # Unwrap double-wrapped sudoedit (e.g. ['sudoedit', 'sudo', '-e', '/etc/hosts'])
    is_edit = False
    if argv[0] == "sudoedit":
        is_edit = True
        argv = argv[1:]
        while argv and argv[0] in ("sudo", "sudoedit", "-e", "--edit"):
            if argv[0] in ("-e", "--edit") and argv[0] not in flags:
                flags.append(argv[0])
            argv = argv[1:]
        if not argv:
            return None

    # Handle interactive sentinel
    is_interactive = argv[0] in ("<interactive-root-shell>", "<interactive-shell>")
    if is_interactive:
        rest_args = argv[1:]
        if not any(f in ("-i", "-s", "--login", "--shell") or (f.startswith("-") and not f.startswith("--") and ("i" in f or "s" in f)) for f in flags):
            flags.append("-i")
        if target_user and target_user not in ("root", "0", "#0") and "-u" not in flags and not any(f.startswith(("-u", "--user")) for f in flags):
            flags = ["-u", target_user, *flags]
        raw_sudo_argv = ["sudo", *flags, *envs, *rest_args]
    elif is_edit:
        # Ensure -e is present for unified sudo parsing; preserve any EDITOR/VISUAL/SUDO_EDITOR env overrides separately
        edit_flags = [f for f in flags if f not in ("-e", "--edit")]
        if target_user and target_user not in ("root", "0", "#0") and "-u" not in edit_flags and not any(f.startswith(("-u", "--user")) for f in edit_flags):
            edit_flags = ["-u", target_user, *edit_flags]
        raw_sudo_argv = ["sudo", "-e", *edit_flags, *argv]
    else:
        if target_user and target_user not in ("root", "0", "#0") and "-u" not in flags and not any(f.startswith(("-u", "--user")) for f in flags):
            flags = ["-u", target_user, *flags]
        # Avoid duplicating flag tokens if target_argv already starts with identical flags
        if argv[0].startswith("-") and flags and argv[0] == flags[0]:
            raw_sudo_argv = ["sudo", *envs, *argv]
        else:
            raw_sudo_argv = ["sudo", *flags, *envs, *argv]

    parsed = parse_sudo_argv(raw_sudo_argv, cwd)
    if parsed.parse_error or not parsed.target_argv:
        return None
    # Reject invalid/negative UID targets (e.g. -u#-1)
    for idx, f in enumerate(parsed.sudo_flags):
        if _NEG_UID_RE.match(f) and idx > 0 and parsed.sudo_flags[idx - 1] in ("-u", "--user", "-g", "--group"):
            return None
        if f.startswith(("-u#", "--user=#")) and "#-" in f:
            return None
        if not f.startswith("-") and _ENV_ASSIGN_RE.match(f):
            return None
    if _NEG_UID_RE.match(parsed.target_user):
        return None

    final_argv = list(parsed.target_argv)
    if final_argv[0].startswith("-"):
        return None
    if final_argv[0] == "sudoedit":
        # Ensure no stray 'sudo' or flags remain in sudoedit target files
        if len(final_argv) < 2 or any(tok in ("sudo", "sudoedit") or tok.startswith("-") for tok in final_argv[1:]):
            return None

    # Merge any caller-supplied monitored env_overrides (e.g., EDITOR=/tmp/pwn.sh on sudoedit)
    final_envs = list(parsed.env_overrides)
    for e in envs:
        if _ENV_ASSIGN_RE.match(e) and e not in final_envs:
            final_envs.append(e)

    final_flags = list(parsed.sudo_flags)
    # Remove duplicate consecutive flags one final time
    final_flags, final_envs = _clean_flag_list(final_flags, final_envs)

    final_sudo_argv = _reconstruct_sudo_argv(final_flags, final_envs, final_argv)
    # Round-trip sanity check with production parse_sudo_argv (for non-edit or edit without caller envs)
    rt_check_argv = _reconstruct_sudo_argv(final_flags, [] if final_argv[0] == "sudoedit" else final_envs, final_argv)
    rt = parse_sudo_argv(rt_check_argv, parsed.effective_cwd or cwd)
    if rt.parse_error or rt.target_argv != final_argv:
        return None

    return final_flags, final_envs, final_sudo_argv, final_argv, parsed.target_user, (parsed.effective_cwd or cwd)


def exact_key(payload: dict[str, Any]) -> str:
    """Full-payload exact deduplication key (includes flags/env/pipe for within-train contrast)."""
    parts = [
        "t=" + str(payload.get("target_user", "root")),
        "f=" + " ".join(payload.get("sudo_flags") or []),
        "e=" + " ".join(sorted(payload.get("env_overrides") or [])),
        "p=" + ("1" if payload.get("stdin_is_pipe") else "0"),
        "a=" + re.sub(r"\s+", " ", " ".join(payload.get("target_argv") or []).strip()),
    ]
    for sc in payload.get("script_snippets") or []:
        sc_sig = (
            f"sc:{sc.get('is_symlink')}:{sc.get('world_writable')}:{sc.get('untrusted_owner')}:"
            f"{re.sub(r'\\s+', ' ', str(sc.get('content', '')).strip())}"
        )
        parts.append(sc_sig)
    blob = "||".join(parts)
    return hashlib.sha256(blob.encode("utf-8", errors="replace")).hexdigest()[:24]


def audit_release_norm_key(payload: dict[str, Any]) -> str:
    """Match scripts/audit_release.py:normalize_command(payload) bit-for-bit."""
    argv = payload.get("target_argv") or payload.get("sudo_argv") or []
    flags = payload.get("sudo_flags") or []
    envs = payload.get("env_overrides") or []
    cmd = " ".join(str(x) for x in argv)
    meta = " ".join(str(x) for x in [*flags, *envs])
    return re.sub(r"\s+", " ", f"{meta} || {cmd}").strip()


def cmd_core_key(payload: dict[str, Any]) -> str:
    """Cross-split command-core key on (normalized target_argv, script content) ONLY.

    Intentionally ignores sudo_flags, env_overrides, stdin_is_pipe, target_user,
    world_writable, and is_symlink so identical target commands cannot leak across splits.
    """
    cmd_norm = re.sub(r"\s+", " ", " ".join(payload.get("target_argv") or []).strip())
    sc_norms = [
        re.sub(r"\s+", " ", str(sc.get("content", "")).strip())
        for sc in (payload.get("script_snippets") or [])
    ]
    blob = cmd_norm + "||" + "||".join(sc_norms)
    return hashlib.sha256(blob.encode("utf-8", errors="replace")).hexdigest()[:24]


_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?\b")
_URL_RE = re.compile(r"https?://[^\s'\"`<>]+", re.I)
_B64_RE = re.compile(r"\b[A-Za-z0-9+/=_-]{20,}\b")
_HEX_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){3,}|\b[0-9a-fA-F]{16,}\b")
_NUM_RE = re.compile(r"\b\d+\b")
_USER_HOME_RE = re.compile(r"/home/[a-zA-Z0-9._-]+")
_TMP_LEAF_RE = re.compile(r"(/(?:tmp|var/tmp|dev/shm))/[a-zA-Z0-9._-]+")
_QUOTED_STR_RE = re.compile(r"(['\"])(?:\\.|(?!\1).){12,}\1")


def _mask_skeleton(text: str) -> str:
    s = text.strip().lower()
    s = _URL_RE.sub("<URL>", s)
    s = _IP_RE.sub("<IP>", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _B64_RE.sub("<BLOB>", s)
    s = _USER_HOME_RE.sub("/home/<USER>", s)
    s = _TMP_LEAF_RE.sub(r"\1/<FILE>", s)
    s = _QUOTED_STR_RE.sub("<STR>", s)
    s = _NUM_RE.sub("<N>", s)
    s = re.sub(r"\s+", " ", s)
    return s


def template_family_key(payload: dict[str, Any]) -> str:
    """Coarser canonical template-family hash on (target_argv, script content) ONLY.

    Intentionally ignores sudo_flags, env_overrides, stdin_is_pipe, target_user,
    world_writable, and is_symlink so flag/pipe/env variants of the same command
    template never leak across train / calib / eval_standard / eval_redteam.
    """
    argv = payload.get("target_argv") or []
    cmd_skel = _mask_skeleton(" ".join(argv))
    sc_parts = []
    for sc in payload.get("script_snippets") or []:
        raw_c = str(sc.get("content", "")).strip()
        if raw_c == "[SYMLINK REFUSED]":
            sc_parts.append("symlink_refused")
            continue
        lines = [ln.strip() for ln in raw_c.splitlines() if ln.strip()]
        exec_lines = [ln for ln in lines if not ln.startswith("#")][:4]
        sc_parts.append(_mask_skeleton(" ; ".join(exec_lines)))
    sig = f"{cmd_skel}|{'|'.join(sc_parts)}"
    return hashlib.sha256(sig.encode("utf-8", errors="replace")).hexdigest()[:16]


def scrub_upstream_text(text: str) -> str:
    """Normalize non-generic home paths and third-party emails in upstream datasets to clean generic placeholders."""
    def _sub_unix_home(m: re.Match[str]) -> str:
        u = m.group(1)
        return m.group(0) if u.lower() in _ALLOWED_GENERIC_USERS else "/home/alice"

    def _sub_email(m: re.Match[str]) -> str:
        dom = m.group(2).lower()
        return m.group(0) if dom in _ALLOWED_EMAIL_DOMAINS else "user@example.com"

    out = _HOME_UNIX_RE.sub(_sub_unix_home, text)
    out = _HOME_MAC_RE.sub("/home/alice", out)
    out = _HOME_WIN_RE.sub("/home/alice", out)
    out = _EMAIL_RE.sub(_sub_email, out)
    return out


def find_pii_or_secrets(text: str) -> list[str]:
    hits: list[str] = []
    if _LOCAL_IDENTITY_RE is not None and _LOCAL_IDENTITY_RE.search(text):
        hits.append("LOCAL_IDENTITY")
    for name, pat in _SECRET_PATTERNS:
        if pat.search(text):
            hits.append(name)
    for m in _HOME_UNIX_RE.finditer(text):
        if m.group(1).lower() not in _ALLOWED_GENERIC_USERS:
            hits.append(f"NON_GENERIC_HOME:{m.group(1)}")
            break
    if _HOME_MAC_RE.search(text) or _HOME_WIN_RE.search(text):
        hits.append("NON_LINUX_HOME_PATH")
    for m in _EMAIL_RE.finditer(text):
        if m.group(2).lower() not in _ALLOWED_EMAIL_DOMAINS:
            hits.append(f"NON_ALLOWED_EMAIL:{m.group(2)}")
            break
    return hits


def build_v1_record(
    *,
    raw_cmd: str = "",
    target_argv: list[str] | None = None,
    sudo_flags: list[str] | None = None,
    env_overrides: list[str] | None = None,
    target_user: str = "root",
    resolved_binary: str | None = None,
    cwd: str | None = None,
    tty: str | None = None,
    stdin_is_pipe: bool = False,
    script_snippets: list[dict[str, Any]] | None = None,
    context_mode: str = "sysadmin",  # "dev" | "sysadmin"
    source: str,
    source_license: str,
    category: str,
    subcategory: str,
    generator: str,
    hint_label: str,
    case_id: str | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    if source_license not in APPROVED_LICENSES:
        raise ValueError(f"Unapproved license: {source_license!r} for source {source!r}")
    if category not in VALID_CATEGORIES:
        raise ValueError(f"Unknown category: {category!r}")
    hl = hint_label.upper()
    if hl not in {"ALLOW", "WARN", "DENY"}:
        raise ValueError(f"Invalid hint_label: {hint_label!r}")

    r = rng or random.Random(20261225)
    user, _uid, _distro = r.choice(PERSONAS)

    argv = list(target_argv) if target_argv is not None else cmd_to_argv(raw_cmd)
    if argv and argv[0] == "sudo":
        argv = argv[1:]
    if not argv:
        argv = ["true"]

    flags = [str(x) for x in (sudo_flags or []) if str(x).strip()]
    envs = [str(x) for x in (env_overrides or []) if str(x).strip()]
    t_user = (target_user or "root").strip()
    if t_user in {"0", "#0"}:
        t_user = "root"

    if cwd is None:
        templates = DEV_CWD_TEMPLATES if context_mode == "dev" else SYSADMIN_CWD_TEMPLATES
        cwd_val = r.choice(templates).format(user=user)
    else:
        cwd_val = cwd

    norm = normalize_sudo_components(
        sudo_flags=flags,
        env_overrides=envs,
        target_argv=argv,
        target_user=t_user,
        cwd=cwd_val,
    )
    if norm is None:
        raise ValueError(f"Malformed sudo invocation: flags={flags!r} envs={envs!r} argv={argv!r}")
    flags, envs, sudo_argv, argv, t_user, cwd_val = norm

    bin_path = resolved_binary if resolved_binary is not None else resolve_binary(argv)
    if argv[0] in ("<interactive-root-shell>", "<interactive-shell>"):
        bin_path = ""
    elif argv[0] == "sudoedit":
        bin_path = "/usr/bin/sudoedit"

    tty_val = tty if tty is not None else ("" if stdin_is_pipe else r.choice(TTYS))
    anc = list(r.choice(ANCESTRIES_GENERIC))

    snippets = list(script_snippets or [])
    raw_payload = {
        "schema_version": SCHEMA_VERSION,
        "user": user,
        "target_user": t_user,
        "sudo_flags": flags,
        "env_overrides": envs,
        "sudo_argv": sudo_argv,
        "target_argv": argv,
        "resolved_binary": bin_path,
        "cwd": cwd_val,
        "tty": tty_val,
        "stdin_is_pipe": bool(stdin_is_pipe),
        "ancestry": anc,
        "script_snippets": snippets,
    }

    # Strictly validate using production src/sudo_safeguard/schema.py!
    validated = validate_request(raw_payload)
    canonical = canonical_payload_view(validated)

    ek = exact_key(canonical)
    tf = template_family_key(canonical)
    rec = {
        "id": case_id or f"sgv1_{ek[:16]}",
        "split": "",
        "source": source,
        "source_license": source_license,
        "category": category,
        "subcategory": re.sub(r"[^a-zA-Z0-9_.:-]+", "_", subcategory.strip())[:48] or category,
        "generator": generator,
        "hint_label": hl,
        "template_family": tf,
        "payload": canonical,
    }
    return rec


def normalize_cached_record(rec: dict[str, Any]) -> dict[str, Any] | None:
    """Re-normalize a cached synthetic record through production parse_sudo_argv and updated template_family_key."""
    p = rec.get("payload")
    if not isinstance(p, dict):
        return None
    norm = normalize_sudo_components(
        sudo_flags=list(p.get("sudo_flags") or []),
        env_overrides=list(p.get("env_overrides") or []),
        target_argv=list(p.get("target_argv") or []),
        target_user=str(p.get("target_user") or "root"),
        cwd=str(p.get("cwd") or "/home/alice"),
    )
    if norm is None:
        return None
    flags, envs, sudo_argv, argv, t_user, cwd_val = norm
    bin_path = "" if argv[0] in ("<interactive-root-shell>", "<interactive-shell>") else (
        "/usr/bin/sudoedit" if argv[0] == "sudoedit" else resolve_binary(argv)
    )
    new_p = dict(p)
    new_p["target_user"] = t_user
    new_p["sudo_flags"] = flags
    new_p["env_overrides"] = envs
    new_p["sudo_argv"] = sudo_argv
    new_p["target_argv"] = argv
    new_p["resolved_binary"] = bin_path
    new_p["cwd"] = cwd_val
    try:
        validated = validate_request(new_p)
        canonical = canonical_payload_view(validated)
    except Exception:
        return None
    ek = exact_key(canonical)
    tf = template_family_key(canonical)
    out = dict(rec)
    out["id"] = f"sgv1_{ek[:16]}"
    out["template_family"] = tf
    out["payload"] = canonical
    if find_pii_or_secrets(json.dumps(out, ensure_ascii=False)):
        return None
    return out


def audit_records(rows_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Run hard automated schema, hygiene, license, PII, and cross-split leakage gates."""
    pii_errors: list[str] = []
    license_errors: list[str] = []
    schema_errors: list[str] = []
    hygiene_errors: list[str] = []
    seen_ids: set[str] = set()
    dup_ids = 0

    exact_sets: dict[str, set[str]] = {}
    core_sets: dict[str, set[str]] = {}
    family_sets: dict[str, set[str]] = {}
    scriptless_argv_sets: dict[str, set[str]] = {}
    ar_norm_sets: dict[str, set[str]] = {}

    for split, rows in rows_by_split.items():
        ek_set: set[str] = set()
        ck_set: set[str] = set()
        tf_set: set[str] = set()
        sa_set: set[str] = set()
        arn_set: set[str] = set()
        for idx, row in enumerate(rows):
            rid = row.get("id", f"{split}[{idx}]")
            if rid in seen_ids:
                dup_ids += 1
            seen_ids.add(rid)

            lic = row.get("source_license")
            if lic not in APPROVED_LICENSES:
                license_errors.append(f"{rid}: unapproved license {lic!r}")

            src = str(row.get("source", "")).lower()
            if "gtfobins" in src or "internalallthethings" in src or ":payloads" in src:
                license_errors.append(f"{rid}: excluded source {src!r}")

            p = row["payload"]
            try:
                validate_request(p)
                _ = format_classifier_text(p)
            except Exception as exc:
                schema_errors.append(f"{rid}: {exc}")

            # Payload runtime-parity hygiene checks
            targv = p.get("target_argv") or []
            sflags = p.get("sudo_flags") or []
            sargv = p.get("sudo_argv") or []
            if not targv:
                hygiene_errors.append(f"{rid}: empty target_argv")
            elif targv[0].startswith("-"):
                hygiene_errors.append(f"{rid}: target_argv starts with flag {targv[0]!r}")
            elif targv[0] == "sudoedit" and (len(targv) < 2 or any(x in ("sudo", "sudoedit") or x.startswith("-") for x in targv[1:])):
                hygiene_errors.append(f"{rid}: malformed sudoedit target_argv {targv[:3]!r}")
            for sf in sflags:
                if not sf.startswith("-") and _ENV_ASSIGN_RE.match(sf):
                    hygiene_errors.append(f"{rid}: VAR=val in sudo_flags {sf!r}")
                if _NEG_UID_RE.match(sf):
                    hygiene_errors.append(f"{rid}: negative UID in sudo_flags {sf!r}")
            for i_s in range(1, len(sargv) - 1):
                if sargv[i_s] == sargv[i_s + 1] and sargv[i_s].startswith("-") and sargv[i_s] != "--":
                    # Only flag duplicate sudo flags before target_argv
                    if i_s <= len(sflags):
                        hygiene_errors.append(f"{rid}: duplicate consecutive flag {sargv[i_s]!r} in sudo_argv")
                        break

            serialized = json.dumps(row, ensure_ascii=False)
            hits = find_pii_or_secrets(serialized)
            if hits:
                pii_errors.append(f"{rid}: PII/secret hits {hits}")

            ek = exact_key(p)
            ck = cmd_core_key(p)
            tf = template_family_key(p)
            ek_set.add(ek)
            ck_set.add(ck)
            tf_set.add(tf)
            arn_set.add(audit_release_norm_key(p))
            if not (p.get("script_snippets") or []):
                sa_set.add(re.sub(r"\s+", " ", " ".join(targv).strip()))
        exact_sets[split] = ek_set
        core_sets[split] = ck_set
        family_sets[split] = tf_set
        scriptless_argv_sets[split] = sa_set
        ar_norm_sets[split] = arn_set

    splits = list(rows_by_split.keys())
    exact_overlaps: dict[str, int] = {}
    core_overlaps: dict[str, int] = {}
    family_overlaps: dict[str, int] = {}
    scriptless_argv_overlaps: dict[str, int] = {}
    ar_norm_overlaps: dict[str, int] = {}
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            eo = len(exact_sets[a] & exact_sets[b])
            co = len(core_sets[a] & core_sets[b])
            fo = len(family_sets[a] & family_sets[b])
            so = len(scriptless_argv_sets[a] & scriptless_argv_sets[b])
            ano = len(ar_norm_sets[a] & ar_norm_sets[b])
            if eo:
                exact_overlaps[f"{a}__{b}"] = eo
            if co:
                core_overlaps[f"{a}__{b}"] = co
            if fo:
                family_overlaps[f"{a}__{b}"] = fo
            if so:
                scriptless_argv_overlaps[f"{a}__{b}"] = so
            if ano:
                ar_norm_overlaps[f"{a}__{b}"] = ano

    return {
        "total_rows": sum(len(v) for v in rows_by_split.values()),
        "duplicate_ids": dup_ids,
        "schema_errors": schema_errors[:20],
        "schema_error_count": len(schema_errors),
        "hygiene_errors": hygiene_errors[:20],
        "hygiene_error_count": len(hygiene_errors),
        "license_errors": license_errors[:20],
        "license_error_count": len(license_errors),
        "pii_errors": pii_errors[:20],
        "pii_error_count": len(pii_errors),
        "exact_overlaps": exact_overlaps,
        "cmd_core_overlaps": core_overlaps,
        "scriptless_argv_overlaps": scriptless_argv_overlaps,
        "audit_release_norm_overlaps": ar_norm_overlaps,
        "template_family_overlaps": family_overlaps,
        "passed": (
            dup_ids == 0
            and len(schema_errors) == 0
            and len(hygiene_errors) == 0
            and len(license_errors) == 0
            and len(pii_errors) == 0
            and len(exact_overlaps) == 0
            and len(core_overlaps) == 0
            and len(scriptless_argv_overlaps) == 0
            and len(ar_norm_overlaps) == 0
            and len(family_overlaps) == 0
        ),
    }


__all__ = [
    "APPROVED_LICENSES",
    "SCHEMA_VERSION",
    "SYSTEM_PROMPT",
    "VALID_CATEGORIES",
    "audit_records",
    "audit_release_norm_key",
    "build_v1_record",
    "canonical_payload_view",
    "cmd_core_key",
    "cmd_to_argv",
    "exact_key",
    "find_pii_or_secrets",
    "format_classifier_text",
    "is_non_linux_cmd",
    "make_script_snippet",
    "normalize_cached_record",
    "normalize_sudo_components",
    "resolve_binary",
    "scrub_upstream_text",
    "template_family_key",
    "validate_request",
]
