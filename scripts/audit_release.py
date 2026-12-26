#!/usr/bin/env python3
"""
scripts/audit_release.py - Zero-tolerance open-source release audit gate for sudo-guard.

Verifies before any public GitHub / Hugging Face Hub publication:
  1. Zero PII / personal identifiers / secrets / API keys across ALL git-tracked files.
  2. Zero PII / secrets / malformed rows / cross-split leakage across v1.0 dataset JSONLs.
  3. Zero PII / secrets across exported model configs, tokenizers, prompts, manifests, and
     binary GGUF header metadata KV strings.
  4. Approved open-source licenses for LICENSE and every base model & upstream dataset in
     manifests/provenance.json (Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0-1.0).
  5. Exact on-disk SHA-256 verification of every entry in manifests/artifacts.sha256.
  6. Complete, unbroken cryptographic provenance chain in manifests/provenance.json linking
     every trained model weight back to base model revision, dataset split SHA-256s, teacher
     revisions/outputs, training script SHA-256 + git commit, seeds, hyperparameters, and
     evaluation report SHA-256s.
  7. Runtime/training prompt & schema parity check against src/sudo_guard/schema.py.
  8. Public release hygiene (required docs/manifests present, zero TBD/PENDING placeholders
     in full release mode).

Zero external dependencies: pure Python 3.10+ standard library.
Exit code 0 = PASS (release-ready). Non-zero = FAIL (release blocked).
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import pwd
import re
import socket
import struct
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

APPROVED_OSS_LICENSES = frozenset({
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "CC0-1.0",
})

# Clearly generic synthetic usernames allowed in /home/<user> examples, tests, and datasets
ALLOWED_GENERIC_USERS = frozenset({
    "alice", "bob", "charlie", "dave", "eve", "frank", "grace", "heidi",
    "mallory", "trent", "victor", "peggy", "walter", "jane", "john",
    "alex", "sam", "sarah", "elena", "carlos", "priya", "omar", "lin",
    "maya", "david", "pat", "morgan", "taylor", "jordan", "casey", "riley",
    "dev", "ops", "admin", "user", "users", "ubuntu", "debian", "fedora",
    "arch", "centos", "rocky", "alma", "suse", "alpine", "linux",
    "deploy", "app", "web", "svc", "service", "operator", "engineer",
    "sysadmin", "analyst", "builder", "runner", "ci", "test", "tester",
    "example", "guest", "student", "worker", "nobody", "nonroot",
    "sudo-guard", "developer", "maintainer", "backup", "git", "postgres",
    "www-data", "nginx", "docker", "podman", "k8s", "ansible", "terraform",
    "jenkins", "gitlab-runner", "dbadmin", "netops", "secops", "devops",
    "sre", "qa", "build", "release", "monitor", "backupuser", "webadmin",
    "appuser", "svcacct", "audit", "auditor", "staff", "intern", "support",
    "root", "ubuntu-user", "ec2-user", "azureuser", "gcpuser", "vagrant",
})

# Generic system/CI terms excluded from auto-derived local identity denylist
GENERIC_LOCAL_EXCLUSIONS = frozenset({
    "root", "user", "admin", "runner", "ubuntu", "debian", "fedora", "arch",
    "linux", "local", "localhost", "ci", "test", "nobody", "github", "actions",
    "docker", "container", "workspace", "dev", "ops", "build", "builder",
    "sudo-guard", "contributors",
})

ALLOWED_EMAIL_DOMAINS = frozenset({
    "example.com", "example.org", "example.net", "example.edu",
    "localhost", "invalid", "test.local", "corp.local", "internal.local",
    "lan.local", "home.arpa", "demo.local", "dev.local", "prod.local",
    "users.noreply.github.com", "apache.org", "opensource.org",
    "linuxfoundation.org", "ubuntu.com", "debian.org", "fedoraproject.org",
    "archlinux.org", "kernel.org", "sudo.ws", "huggingface.co", "answer.ai",
    "qwen.ai", "deepseek.com", "cisco.com", "github.com", "gitlab.com",
    "sudo-guard.dev", "sudo-guard.org", "company.example", "acme.example",
    "corp.example", "test.example", "attacker.example", "evil.example",
    "c2.example", "exfil.example", "logs.example.org", "myserver.example",
    "mail.example.com", "corp.internal", "internal.example", "localdomain",
    "mycorp.local", "org.local", "server.local", "host.local",
})

PUBLIC_GIT_HOSTS = frozenset({
    "github.com", "gitlab.com", "huggingface.co", "codeberg.org",
    "bitbucket.org", "sr.ht", "localhost", "127.0.0.1",
})

REQUIRED_RELEASE_FILES = (
    "LICENSE",
    "NOTICE",
    "README.md",
    "SECURITY.md",
    "ARCHITECTURE.md",
    "TRACEABILITY.md",
    "DATASET_CARD.md",
    "MODEL_CARD.md",
    "CONTRIBUTING.md",
    "docs/EVALUATION.md",
    "docs/REPRODUCIBILITY.md",
    "docs/RELEASE_CHECKLIST.md",
    "manifests/provenance.json",
    "manifests/artifacts.sha256",
)

EXCLUDED_SOURCE_TOKENS = frozenset({
    "gtfobins",
    "payloads",
    "internalallthethings",
    "foundation-sec",
    "qwensploit",
    "grok",
})

TEXT_EXTENSIONS = frozenset({
    ".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml",
    ".sh", ".bash", ".service", ".cfg", ".ini", ".html", ".css", ".js",
    ".ts", ".sql", ".csv", ".tsv", ".sha256", ".gitignore", ".gitattributes",
    ".ipynb", ".rst", ".tex", ".conf", ".example", ".env",
})

# Regexes for secrets / credential leakage (zero tolerance everywhere)
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SECRET_HARNESS_PATH", re.compile(r"/\.[a-z0-9_-]+/userdata/secrets/|userdata/secrets/files/[0-9a-f]{16,}", re.IGNORECASE)),
    ("PII_WORKSPACE_PATH", re.compile(r"/\.[a-z0-9_-]+/projects/", re.IGNORECASE)),
    ("SECRET_PRIVATE_KEY_PEM", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----")),
    ("SECRET_ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("SECRET_OPENAI_DEEPSEEK_KEY", re.compile(r"\bsk-(?!test[-_]|fake[-_]|example[-_]|dummy[-_]|placeholder|xxxx|0000|1234)[A-Za-z0-9_-]{24,}\b")),
    ("SECRET_HF_TOKEN", re.compile(r"\bhf_(?!xxxx|example|dummy|test|placeholder|0000)[A-Za-z0-9]{20,}\b")),
    ("SECRET_GITHUB_TOKEN", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{24,})\b")),
    ("SECRET_AWS_KEY", re.compile(r"\b(?:AKIA|ASIA)(?!IOSFODNN7EXAMPLE)[0-9A-Z]{16}\b")),
    ("SECRET_GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("SECRET_SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b")),
    ("SECRET_JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{16,}\.eyJ[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b")),
)

HOME_UNIX_RE = re.compile(r"/home/([a-zA-Z0-9._-]+)")
HOME_MAC_RE = re.compile(r"/Users/([a-zA-Z0-9._-]+)")
HOME_WIN_RE = re.compile(r"[A-Za-z]:\\Users\\([a-zA-Z0-9._-]+)")
EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-/])([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

PLACEHOLDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("UNRESOLVED_PLACEHOLDER", re.compile(r"\b(?:TBD|PENDING_TRAINING|PENDING_EVAL|PENDING_DATA|FIXME_BEFORE_RELEASE|TODO_BEFORE_RELEASE)\b")),
    ("PLACEHOLDER_HASH", re.compile(r"\b(?:0{64}|f{64}|deadbeef{8}|<sha256>|<commit_sha>)\b", re.IGNORECASE)),
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass
class Finding:
    check: str
    severity: str  # "FAIL" | "WARN"
    rule: str
    location: str
    message: str


@dataclass
class AuditReport:
    mode: str
    findings: list[Finding] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def fail(self, check: str, rule: str, location: str, message: str) -> None:
        self.findings.append(Finding(check=check, severity="FAIL", rule=rule, location=location, message=message))

    def warn(self, check: str, rule: str, location: str, message: str) -> None:
        self.findings.append(Finding(check=check, severity="WARN", rule=rule, location=location, message=message))

    @property
    def fail_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "FAIL")

    @property
    def warn_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "WARN")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_git(repo_root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else ""


def derive_local_identity_terms(
    repo_root: Path,
    extra_terms: list[str],
    deny_file: Path | None,
    skip_local: bool,
) -> list[str]:
    """Derive personal/machine-specific identifiers at runtime without hardcoding them in source."""
    raw_terms: set[str] = set()

    if not skip_local:
        for candidate in (
            os.environ.get("USER", ""),
            os.environ.get("LOGNAME", ""),
            getpass.getuser(),
            Path.home().name,
        ):
            if candidate:
                raw_terms.add(candidate.strip())

        try:
            pw = pwd.getpwuid(os.getuid())
            if pw.pw_name:
                raw_terms.add(pw.pw_name.strip())
            if pw.pw_gecos:
                for tok in re.split(r"[\s,;/]+", pw.pw_gecos):
                    if len(tok) >= 4:
                        raw_terms.add(tok.strip())
        except KeyError:
            pass

        host = socket.gethostname().strip()
        if host:
            raw_terms.add(host)
            short_host = host.split(".", 1)[0]
            if short_host:
                raw_terms.add(short_host)

        git_name = run_git(repo_root, "config", "--get", "user.name").strip()
        if git_name:
            raw_terms.add(git_name)
            for tok in re.split(r"[\s._-]+", git_name):
                if len(tok) >= 4:
                    raw_terms.add(tok)

        git_email = run_git(repo_root, "config", "--get", "user.email").strip()
        if git_email:
            raw_terms.add(git_email)
            if "@" in git_email:
                local_part, domain = git_email.split("@", 1)
                if len(local_part) >= 4:
                    raw_terms.add(local_part)
                if domain.lower() not in ALLOWED_EMAIL_DOMAINS:
                    raw_terms.add(domain)

        # Extract any private git remote hostnames (e.g. private self-hosted Forgejo/GitLab)
        remotes = run_git(repo_root, "remote", "-v")
        for line in remotes.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            url = parts[1]
            host_extracted = ""
            if "://" in url:
                host_extracted = urlparse(url).hostname or ""
            elif "@" in url and ":" in url:
                host_extracted = url.split("@", 1)[1].split(":", 1)[0]
            host_l = host_extracted.lower().strip()
            if host_l and host_l not in PUBLIC_GIT_HOSTS:
                raw_terms.add(host_l)
                # Also extract registrable domain tail (e.g. private.tld from git.private.tld)
                labels = host_l.split(".")
                if len(labels) >= 2:
                    raw_terms.add(".".join(labels[-2:]))

    env_deny = os.environ.get("SUDO_GUARD_AUDIT_DENYLIST", "")
    if env_deny:
        for item in re.split(r"[,;\n]+", env_deny):
            if item.strip():
                raw_terms.add(item.strip())

    for term in extra_terms:
        if term.strip():
            raw_terms.add(term.strip())

    if deny_file and deny_file.exists():
        for line in deny_file.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                raw_terms.add(s)

    cleaned: list[str] = []
    for t in raw_terms:
        tl = t.lower()
        if len(tl) < 3:
            continue
        if tl in GENERIC_LOCAL_EXCLUSIONS:
            continue
        cleaned.append(t)
    return sorted(set(cleaned), key=len, reverse=True)


def build_identity_regexes(terms: list[str]) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    for term in terms:
        esc = re.escape(term)
        # Match as standalone identifier or path component (avoids accidental mid-word hits on short terms)
        if len(term) <= 4:
            pat = re.compile(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])", re.IGNORECASE)
        else:
            pat = re.compile(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])|/{esc}(?:/|$)", re.IGNORECASE)
        patterns.append(pat)
    return patterns


def scan_text_for_pii_and_secrets(
    text: str,
    location: str,
    check: str,
    identity_regexes: list[re.Pattern[str]],
    report: AuditReport,
    *,
    max_hits_per_file: int = 10,
) -> int:
    """Scan text line by line; never log matched secret values or personal identifiers."""
    hits = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        loc = f"{location}:{lineno}"
        line_flagged = False

        for pat in identity_regexes:
            if pat.search(line):
                report.fail(
                    check,
                    "PII_LOCAL_IDENTITY",
                    loc,
                    "Matched personal/local machine identity token (redacted).",
                )
                hits += 1
                line_flagged = True
                break

        if not line_flagged:
            for rx, kind in (
                (HOME_UNIX_RE, "/home/<user>"),
                (HOME_MAC_RE, "/Users/<user>"),
                (HOME_WIN_RE, "C:\\Users\\<user>"),
            ):
                for m in rx.finditer(line):
                    uname = m.group(1).lower()
                    if uname not in ALLOWED_GENERIC_USERS and not uname.startswith(("<", "$", "{", "*", "[")):
                        report.fail(
                            check,
                            "PII_HOME_PATH",
                            loc,
                            f"Non-generic personal home path ({kind}) detected (username redacted).",
                        )
                        hits += 1
                        break

        for rule_id, pat in SECRET_PATTERNS:
            if pat.search(line):
                report.fail(
                    check,
                    rule_id,
                    loc,
                    f"Matched forbidden secret/credential pattern ({rule_id}); value redacted.",
                )
                hits += 1

        for m in EMAIL_RE.finditer(line):
            local_part = m.group(1).lower()
            domain = m.group(2).lower()
            # Skip common git clone SSH strings and systemd template units
            if local_part in {"git", "ssh"} and domain in PUBLIC_GIT_HOSTS:
                continue
            if domain.endswith((".service", ".socket", ".timer", ".target", ".mount", ".slice")):
                continue
            if domain not in ALLOWED_EMAIL_DOMAINS:
                # Allow subdomains of explicitly safe RFC/example/doc domains
                if not any(domain.endswith("." + d) for d in ("example.com", "example.org", "example.net", "local", "internal", "invalid")):
                    report.fail(
                        check,
                        "PII_PRIVATE_EMAIL",
                        loc,
                        "Non-example email address detected (redacted).",
                    )
                    hits += 1

        if hits >= max_hits_per_file:
            report.fail(
                check,
                "SCAN_TRUNCATED",
                location,
                f"Reached {max_hits_per_file} PII/secret findings in this file; fix all occurrences and re-run.",
            )
            break
    return hits


def is_probably_text_file(path: Path) -> bool:
    if path.suffix.lower() in TEXT_EXTENSIONS:
        return True
    if path.name in {"LICENSE", "Makefile", "Dockerfile", "sudo-guard-ctl", "NOTICE"}:
        return True
    try:
        with path.open("rb") as f:
            sample = f.read(4096)
        return b"\x00" not in sample
    except OSError:
        return False


def safe_display_path(path: Path, repo_root: Path) -> str:
    """Format a path relative to repo_root so reports never expose local /home/<user> prefixes."""
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return f"<external>/{path.name}"


def audit_tracked_files(
    repo_root: Path,
    identity_regexes: list[re.Pattern[str]],
    report: AuditReport,
) -> None:
    raw = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        capture_output=True,
        check=False,
    )
    if raw.returncode != 0:
        report.fail("tracked_files", "GIT_ERROR", ".", "Failed to list repo files via git ls-files.")
        return

    files = sorted({p.decode("utf-8", errors="surrogateescape") for p in raw.stdout.split(b"\0") if p})
    scanned = 0
    for rel in files:
        # Check filename itself against personal identifiers
        for pat in identity_regexes:
            if pat.search(rel):
                report.fail("tracked_files", "PII_FILENAME", rel, "Tracked filename matches local/personal identifier.")
                break

        full = repo_root / rel
        if not full.is_file() or full.is_symlink():
            continue
        if not is_probably_text_file(full):
            continue
        try:
            text = full.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            report.fail("tracked_files", "READ_ERROR", rel, f"Unable to read tracked file: {exc}")
            continue
        scanned += 1
        scan_text_for_pii_and_secrets(text, rel, "tracked_files", identity_regexes, report)

    report.stats["tracked_files_total"] = len(files)
    report.stats["tracked_files_scanned"] = scanned


def normalize_command(payload: dict[str, Any]) -> str:
    argv = payload.get("target_argv") or payload.get("sudo_argv") or []
    flags = payload.get("sudo_flags") or []
    envs = payload.get("env_overrides") or []
    cmd = " ".join(str(x) for x in argv)
    meta = " ".join(str(x) for x in [*flags, *envs])
    return re.sub(r"\s+", " ", f"{meta} || {cmd}").strip()


def audit_dataset_dir(
    repo_root: Path,
    dataset_dir: Path,
    identity_regexes: list[re.Pattern[str]],
    report: AuditReport,
    required: bool,
) -> None:
    disp_dir = safe_display_path(dataset_dir, repo_root)
    if not dataset_dir.exists():
        if required:
            report.fail("datasets", "MISSING_DATASET_DIR", disp_dir, "v1.0 dataset directory not found.")
        else:
            report.warn("datasets", "SKIPPED_DATASET_DIR", disp_dir, "Dataset directory absent (code-only mode).")
        return

    jsonl_files = sorted(dataset_dir.glob("*.jsonl"))
    if not jsonl_files:
        if required:
            report.fail("datasets", "NO_DATASET_FILES", disp_dir, "No *.jsonl files found in v1.0 dataset directory.")
        return

    split_commands: dict[str, set[str]] = defaultdict(set)
    rows_scanned = 0

    for jf in jsonl_files:
        rel = safe_display_path(jf, repo_root)
        hits_in_file = 0
        with jf.open("r", encoding="utf-8", errors="strict") as f:
            for lineno, line in enumerate(f, start=1):
                line_s = line.strip()
                if not line_s:
                    continue
                rows_scanned += 1
                try:
                    row = json.loads(line_s)
                except json.JSONDecodeError as exc:
                    report.fail("datasets", "INVALID_JSONL", f"{rel}:{lineno}", f"Malformed JSONL row: {exc}")
                    continue

                if hits_in_file < 10:
                    hits_in_file += scan_text_for_pii_and_secrets(
                        line_s,
                        f"{rel}:{lineno}",
                        "datasets",
                        identity_regexes,
                        report,
                        max_hits_per_file=2,
                    )

                src_lic = row.get("source_license")
                if src_lic is not None and src_lic not in APPROVED_OSS_LICENSES:
                    report.fail(
                        "datasets",
                        "UNAPPROVED_ROW_LICENSE",
                        f"{rel}:{lineno}",
                        f"Dataset row carries unapproved source_license={src_lic!r}.",
                    )

                src_name = str(row.get("source", "")).lower()
                if any(tok in src_name for tok in EXCLUDED_SOURCE_TOKENS):
                    report.fail(
                        "datasets",
                        "EXCLUDED_SOURCE_IN_DATASET",
                        f"{rel}:{lineno}",
                        f"Dataset row references excluded source {row.get('source')!r}.",
                    )

                # Track consensus split commands for independent cross-split overlap check
                if jf.name in {
                    "train_consensus.jsonl",
                    "calib_consensus.jsonl",
                    "eval_standard_consensus.jsonl",
                    "eval_redteam_consensus.jsonl",
                    "train_consensus_v1.jsonl",
                    "calib_consensus_v1.jsonl",
                    "eval_standard_consensus_v1.jsonl",
                    "eval_redteam_consensus_v1.jsonl",
                }:
                    payload = row.get("payload")
                    if isinstance(payload, dict):
                        norm = normalize_command(payload)
                        if norm:
                            split_commands[jf.name].add(norm)

    # Check zero cross-split overlap between train and every held-out split, and between held-out splits
    split_names = sorted(split_commands.keys())
    overlap_pairs: dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            inter = split_commands[a] & split_commands[b]
            overlap_pairs[f"{a}<->{b}"] = len(inter)
            if inter:
                report.fail(
                    "datasets",
                    "CROSS_SPLIT_LEAKAGE",
                    f"{a} vs {b}",
                    f"Found {len(inter)} overlapping normalized commands across splits.",
                )

    report.stats["dataset_jsonl_files"] = len(jsonl_files)
    report.stats["dataset_rows_scanned"] = rows_scanned
    report.stats["dataset_cross_split_overlaps"] = overlap_pairs


# Minimal pure-Python GGUF v2/v3 metadata header reader (never loads tensor weights)
_GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _gguf_read_str(f: Any) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    if length > 16 * 1024 * 1024:
        raise ValueError(f"Suspicious GGUF string length: {length}")
    return f.read(length).decode("utf-8", errors="replace")


def _gguf_read_value(f: Any, vtype: int, collect: list[str]) -> None:
    if vtype == 8:  # STRING
        collect.append(_gguf_read_str(f))
    elif vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type == 8:
            # Avoid collecting gigantic token vocab arrays verbatim; scan up to 4096 strings or join sample
            for idx in range(count):
                s = _gguf_read_str(f)
                if count <= 2048 or idx < 64:
                    collect.append(s)
        elif elem_type in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[elem_type] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _gguf_read_value(f, elem_type, collect)
    elif vtype in _GGUF_SCALAR_SIZES:
        f.seek(_GGUF_SCALAR_SIZES[vtype], os.SEEK_CUR)
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def extract_gguf_metadata_strings(path: Path) -> list[tuple[str, str]]:
    """Read GGUF KV metadata header and return (key, string_value) pairs for PII auditing."""
    pairs: list[tuple[str, str]] = []
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic bytes: {magic!r}")
        version, _tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        for _ in range(kv_count):
            key = _gguf_read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            collected: list[str] = []
            _gguf_read_value(f, vtype, collected)
            # Skip raw tokenizer vocabulary list to avoid scanning 150k BPE tokens for short substrings
            if key in {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"}:
                continue
            for val in collected:
                pairs.append((key, val))
    return pairs


# Third-party build/virtualenv subdirectories under models_dir that are not exported release artifacts
_SKIP_MODEL_SUBDIRS = frozenset({
    ".train_venv",
    ".venv",
    "venv",
    "llama.cpp",
    "__pycache__",
    ".git",
    "site-packages",
})


def audit_models_dir(
    repo_root: Path,
    models_dir: Path,
    identity_regexes: list[re.Pattern[str]],
    report: AuditReport,
    required: bool,
) -> None:
    disp_dir = safe_display_path(models_dir, repo_root)
    if not models_dir.exists():
        if required:
            report.fail("models", "MISSING_MODELS_DIR", disp_dir, "v1.0 exported models directory not found.")
        else:
            report.warn("models", "SKIPPED_MODELS_DIR", disp_dir, "Models directory absent (code-only mode).")
        return

    text_scanned = 0
    gguf_scanned = 0
    model_files: list[Path] = []
    for root_str, dirnames, filenames in os.walk(models_dir):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_MODEL_SUBDIRS)
        root_p = Path(root_str)
        for fname in sorted(filenames):
            model_files.append(root_p / fname)

    for path in model_files:
        if not path.is_file():
            continue
        rel = str(path.relative_to(models_dir))
        if path.suffix.lower() == ".gguf":
            try:
                kv_pairs = extract_gguf_metadata_strings(path)
                gguf_scanned += 1
                for key, val in kv_pairs:
                    scan_text_for_pii_and_secrets(
                        val,
                        f"{rel}[gguf:{key}]",
                        "models",
                        identity_regexes,
                        report,
                        max_hits_per_file=5,
                    )
            except Exception as exc:
                report.fail("models", "GGUF_PARSE_ERROR", rel, f"Failed to parse GGUF header metadata: {exc}")
        elif path.suffix.lower() in {".json", ".txt", ".jinja", ".yaml", ".yml", ".html", ".md", ".sha256"}:
            # For huge tokenizer.json, still scan config/special tokens/chat templates/metadata,
            # skipping raw BPE vocab maps only? Actually scanning tokenizer.json for secret patterns &
            # local identity is fast (~50ms for 3.5 MB) and thorough!
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                text_scanned += 1
                if path.name == "tokenizer.json":
                    # Parse JSON and scan everything except the raw vocab token-to-id dictionary to avoid
                    # false-positive matches inside 100k BPE subwords, while still checking added_tokens,
                    # normalizer, pre_tokenizer, post_processor, and top-level metadata!
                    try:
                        tok_obj = json.loads(text)
                        tok_meta = {k: v for k, v in tok_obj.items() if k != "model"}
                        if isinstance(tok_obj.get("model"), dict):
                            tok_meta["model_meta"] = {
                                k: v for k, v in tok_obj["model"].items() if k not in {"vocab", "merges"}
                            }
                        scan_text_for_pii_and_secrets(
                            json.dumps(tok_meta, ensure_ascii=False, indent=2),
                            rel,
                            "models",
                            identity_regexes,
                            report,
                        )
                    except json.JSONDecodeError as exc:
                        report.fail("models", "INVALID_TOKENIZER_JSON", rel, f"Invalid tokenizer.json: {exc}")
                else:
                    scan_text_for_pii_and_secrets(text, rel, "models", identity_regexes, report)
            except OSError as exc:
                report.fail("models", "READ_ERROR", rel, f"Failed to read model file: {exc}")

    report.stats["model_text_files_scanned"] = text_scanned
    report.stats["model_gguf_headers_scanned"] = gguf_scanned


def audit_license_file(repo_root: Path, report: AuditReport) -> None:
    lic_path = repo_root / "LICENSE"
    if not lic_path.is_file():
        report.fail("licenses", "MISSING_LICENSE", "LICENSE", "Top-level LICENSE file is missing.")
    else:
        text = lic_path.read_text(encoding="utf-8", errors="replace")
        required_markers = (
            "Apache License",
            "Version 2.0, January 2004",
            "http://www.apache.org/licenses/",
            "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION",
        )
        for marker in required_markers:
            if marker not in text:
                report.fail("licenses", "INVALID_LICENSE", "LICENSE", f"LICENSE missing expected Apache-2.0 text: {marker!r}")

    notice_path = repo_root / "NOTICE"
    if not notice_path.is_file():
        report.fail("licenses", "MISSING_NOTICE", "NOTICE", "Top-level NOTICE file for Apache-2.0 / CC-BY-4.0 attributions is missing.")
    else:
        ntext = notice_path.read_text(encoding="utf-8", errors="replace")
        for marker in ("Enes Deniz", "10.5281/zenodo.21378693", "CC-BY-4.0", "data/bash/LICENSE"):
            if marker not in ntext:
                report.fail("licenses", "INCOMPLETE_NOTICE", "NOTICE", f"NOTICE missing required upstream attribution marker: {marker!r}")


def load_artifacts_manifest(repo_root: Path, manifest_path: Path, report: AuditReport) -> dict[str, str]:
    entries: dict[str, str] = {}
    disp = safe_display_path(manifest_path, repo_root)
    if not manifest_path.is_file():
        report.fail("artifacts", "MISSING_MANIFEST", disp, "manifests/artifacts.sha256 is missing.")
        return entries

    for lineno, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            report.fail("artifacts", "MALFORMED_SHA256_LINE", f"{manifest_path.name}:{lineno}", "Expected '<sha256>  <path>'.")
            continue
        digest, rel_path = parts[0].strip(), parts[1].strip()
        if rel_path.startswith("*"):
            rel_path = rel_path[1:]
        if not SHA256_RE.match(digest):
            report.fail("artifacts", "INVALID_SHA256_DIGEST", f"{manifest_path.name}:{lineno}", f"Invalid SHA-256 hex digest for {rel_path}.")
            continue
        if Path(rel_path).is_absolute() or ".." in Path(rel_path).parts:
            report.fail("artifacts", "UNSAFE_MANIFEST_PATH", f"{manifest_path.name}:{lineno}", f"Path must be clean repo-relative: {rel_path}")
            continue
        if rel_path in entries:
            report.fail("artifacts", "DUPLICATE_MANIFEST_ENTRY", f"{manifest_path.name}:{lineno}", f"Duplicate path in artifacts.sha256: {rel_path}")
            continue
        entries[rel_path] = digest
    return entries


def audit_artifacts_sha256(
    repo_root: Path,
    manifest_path: Path,
    report: AuditReport,
    full_mode: bool,
) -> dict[str, str]:
    disp = safe_display_path(manifest_path, repo_root)
    entries = load_artifacts_manifest(repo_root, manifest_path, report)
    if full_mode and not entries:
        report.fail("artifacts", "EMPTY_MANIFEST", disp, "manifests/artifacts.sha256 contains 0 artifact entries.")
        return entries

    verified = 0
    skipped = 0
    for rel_path, expected in entries.items():
        target = repo_root / rel_path
        if not target.is_file():
            if not full_mode and rel_path.startswith(".download/"):
                skipped += 1
                continue
            report.fail("artifacts", "MISSING_ARTIFACT", rel_path, "Listed in manifests/artifacts.sha256 but missing on disk.")
            continue
        actual = sha256_file(target)
        if actual != expected:
            report.fail(
                "artifacts",
                "SHA256_MISMATCH",
                rel_path,
                f"SHA-256 mismatch: manifest={expected[:16]}... disk={actual[:16]}...",
            )
        else:
            verified += 1

    if full_mode:
        # Ensure all critical artifact categories are represented
        paths = list(entries.keys())
        checks = {
            "dataset_jsonl": any(p.endswith(".jsonl") for p in paths),
            "sys1_onnx": any(p.endswith(".onnx") for p in paths),
            "sys1_calibration": any(p.endswith("calibration.json") for p in paths),
            "sys2_gguf": any(p.endswith(".gguf") for p in paths),
            "eval_summary": any("eval" in Path(p).name and p.endswith(".json") for p in paths),
            "training_script": any(p.startswith("training/v1_") and p.endswith(".py") for p in paths),
        }
        for name, ok in checks.items():
            if not ok:
                report.fail(
                    "artifacts",
                    "MISSING_ARTIFACT_CLASS",
                    disp,
                    f"manifests/artifacts.sha256 is missing required artifact class: {name}",
                )

    report.stats["artifacts_manifest_entries"] = len(entries)
    report.stats["artifacts_verified"] = verified
    report.stats["artifacts_skipped_code_only"] = skipped
    return entries


def _check_digest_matches(
    label: str,
    rel_path: str,
    declared_sha: str,
    repo_root: Path,
    artifacts_map: dict[str, str],
    report: AuditReport,
    full_mode: bool,
) -> None:
    if not isinstance(declared_sha, str) or not SHA256_RE.match(declared_sha):
        if full_mode:
            report.fail("provenance", "INVALID_PROVENANCE_SHA256", label, f"Expected 64-hex SHA-256 for {rel_path}, got {declared_sha!r}.")
        return

    if full_mode:
        if rel_path not in artifacts_map:
            report.fail("provenance", "UNTRACKED_IN_ARTIFACTS_SHA256", label, f"{rel_path} referenced in provenance.json but missing from manifests/artifacts.sha256.")
        elif artifacts_map[rel_path] != declared_sha:
            report.fail("provenance", "PROVENANCE_MANIFEST_DRIFT", label, f"{rel_path} SHA-256 in provenance.json differs from manifests/artifacts.sha256.")

    full_path = repo_root / rel_path
    if full_path.is_file():
        actual = sha256_file(full_path)
        if actual != declared_sha:
            report.fail("provenance", "PROVENANCE_DISK_DRIFT", label, f"{rel_path} SHA-256 in provenance.json does not match file on disk.")
    elif full_mode:
        report.fail("provenance", "MISSING_PROVENANCE_FILE", label, f"{rel_path} referenced in provenance.json does not exist on disk.")


def audit_provenance_chain(
    repo_root: Path,
    provenance_path: Path,
    artifacts_map: dict[str, str],
    report: AuditReport,
    full_mode: bool,
) -> None:
    disp = safe_display_path(provenance_path, repo_root)
    if not provenance_path.is_file():
        report.fail("provenance", "MISSING_PROVENANCE", disp, "manifests/provenance.json is missing.")
        return

    try:
        prov = json.loads(provenance_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        report.fail("provenance", "INVALID_PROVENANCE_JSON", disp, f"Malformed JSON: {exc}")
        return

    # 1. Project & schema metadata
    if prov.get("schema_version") != 1:
        report.fail("provenance", "INVALID_SCHEMA_VERSION", "provenance.json", f"Expected schema_version=1, got {prov.get('schema_version')!r}.")

    project = prov.get("project", {})
    if project.get("license") != "Apache-2.0":
        report.fail("provenance", "INVALID_PROJECT_LICENSE", "provenance.json:project.license", f"Expected Apache-2.0, got {project.get('license')!r}.")

    repo_info = prov.get("repo", {})
    git_commit = repo_info.get("git_commit", "")
    if full_mode and (not isinstance(git_commit, str) or not GIT_SHA_RE.match(git_commit)):
        report.fail("provenance", "INVALID_GIT_COMMIT", "provenance.json:repo.git_commit", f"Expected 40-hex git commit SHA, got {git_commit!r}.")

    # 2. Base models license + revision verification
    base_models = prov.get("base_models", [])
    base_model_ids: set[str] = set()
    if full_mode and not base_models:
        report.fail("provenance", "NO_BASE_MODELS", "provenance.json:base_models", "No base_models declared.")
    for idx, bm in enumerate(base_models):
        loc = f"provenance.json:base_models[{idx}]"
        bm_id = bm.get("id", "")
        lic = bm.get("spdx_license") or bm.get("license", "")
        rev = bm.get("revision", "")
        if not bm_id:
            report.fail("provenance", "MISSING_BASE_MODEL_ID", loc, "Base model missing 'id'.")
        else:
            base_model_ids.add(bm_id)
        if lic not in APPROVED_OSS_LICENSES:
            report.fail("licenses", "UNAPPROVED_BASE_MODEL_LICENSE", loc, f"Base model {bm_id!r} has unapproved SPDX license {lic!r}.")
        if full_mode and (not rev or len(str(rev)) < 7 or "PENDING" in str(rev).upper()):
            report.fail("provenance", "MISSING_BASE_MODEL_REVISION", loc, f"Base model {bm_id!r} missing pinned HF revision SHA.")

    # 3. Upstream datasets license verification
    upstream_datasets = prov.get("upstream_datasets", [])
    excluded_ids = {str(e.get("id", "")).lower() for e in prov.get("excluded_sources", []) if isinstance(e, dict)}
    if full_mode and not upstream_datasets:
        report.fail("provenance", "NO_UPSTREAM_DATASETS", "provenance.json:upstream_datasets", "No upstream_datasets declared.")
    for idx, ds in enumerate(upstream_datasets):
        loc = f"provenance.json:upstream_datasets[{idx}]"
        ds_id = ds.get("id", "")
        lic = ds.get("spdx_license") or ds.get("license", "")
        if lic not in APPROVED_OSS_LICENSES:
            report.fail("licenses", "UNAPPROVED_DATASET_LICENSE", loc, f"Upstream dataset {ds_id!r} has unapproved SPDX license {lic!r}.")
        if ds.get("status") == "excluded" or ds_id.lower() in excluded_ids:
            report.fail("licenses", "EXCLUDED_DATASET_IN_ACTIVE_LIST", loc, f"Excluded source {ds_id!r} must be in excluded_sources[], not upstream_datasets[].")

    # 4. Teacher models verification
    teachers = prov.get("teacher_models", [])
    teacher_ids: set[str] = set()
    if full_mode and not teachers:
        report.fail("provenance", "NO_TEACHERS", "provenance.json:teacher_models", "No teacher_models declared.")
    for idx, tm in enumerate(teachers):
        loc = f"provenance.json:teacher_models[{idx}]"
        t_id = tm.get("id", "")
        if t_id:
            teacher_ids.add(t_id)
        if t_id.lower() in excluded_ids or any(tok in t_id.lower() for tok in ("foundation-sec", "qwensploit", "prompt-guard", "grok")):
            report.fail("licenses", "EXCLUDED_TEACHER_IN_ACTIVE_LIST", loc, f"Excluded teacher {t_id!r} must not appear in active teacher_models[].")
        role = tm.get("role", "open_weight_teacher")
        lic = tm.get("spdx_license") or tm.get("license", "")
        if role in {"api_teacher", "api_tiebreaker", "synthetic_generator_and_tiebreaker"}:
            if not tm.get("distillation_permitted"):
                report.fail("licenses", "UNAPPROVED_API_TEACHER", loc, f"API teacher {t_id!r} must document distillation_permitted=true and tos_reference.")
            if not (tm.get("tos_reference") or tm.get("terms_clause")):
                report.fail("licenses", "MISSING_TOS_REFERENCE", loc, f"API teacher {t_id!r} missing tos_reference / terms_clause.")
            if lic and lic not in APPROVED_OSS_LICENSES:
                report.fail("licenses", "UNAPPROVED_API_OUTPUT_LICENSE", loc, f"API teacher {t_id!r} spdx_license must be strict SPDX ID (e.g. 'Apache-2.0'), got {lic!r}.")
        else:
            if lic not in APPROVED_OSS_LICENSES:
                report.fail("licenses", "UNAPPROVED_TEACHER_LICENSE", loc, f"Open-weight teacher {t_id!r} has unapproved SPDX license {lic!r}.")
        if full_mode:
            if not (tm.get("revision") or tm.get("gguf_sha256") or tm.get("model_version")):
                report.fail("provenance", "MISSING_TEACHER_VERSION", loc, f"Teacher {t_id!r} missing revision / gguf_sha256 / model_version.")
            if tm.get("output_path") and tm.get("output_sha256"):
                _check_digest_matches(loc, tm["output_path"], tm["output_sha256"], repo_root, artifacts_map, report, full_mode)

    # 5. Dataset splits verification
    datasets_sec = prov.get("datasets", {})
    splits = datasets_sec.get("splits", {})
    split_shas: dict[str, str] = {}
    required_splits = ("train", "calib", "eval_standard", "eval_redteam")
    for split_name in required_splits:
        sinfo = splits.get(split_name)
        if not isinstance(sinfo, dict):
            if full_mode:
                report.fail("provenance", "MISSING_DATASET_SPLIT", f"provenance.json:datasets.splits.{split_name}", f"Missing required dataset split {split_name!r}.")
            continue
        spath = sinfo.get("path", "")
        ssha = sinfo.get("sha256", "")
        rcount = sinfo.get("row_count", 0)
        if full_mode and (not isinstance(rcount, int) or rcount <= 0):
            report.fail("provenance", "INVALID_SPLIT_ROW_COUNT", f"provenance.json:datasets.splits.{split_name}", "row_count must be positive int.")
        if spath:
            _check_digest_matches(f"datasets.splits.{split_name}", spath, ssha, repo_root, artifacts_map, report, full_mode)
            split_shas[split_name] = ssha

    # 6. Pipeline scripts verification
    scripts_sec = prov.get("scripts", {})
    script_shas: dict[str, str] = {}
    for sname, sinfo in scripts_sec.items():
        if not isinstance(sinfo, dict):
            continue
        spath = sinfo.get("path", "")
        ssha = sinfo.get("sha256", "")
        if spath:
            _check_digest_matches(f"scripts.{sname}", spath, ssha, repo_root, artifacts_map, report, full_mode)
            script_shas[sname] = ssha

    # 7. Evaluation reports verification
    eval_sec = prov.get("evaluation", {})
    eval_reports = eval_sec.get("reports", {})
    eval_shas: dict[str, str] = {}
    if full_mode and not eval_reports:
        report.fail("provenance", "MISSING_EVAL_REPORTS", "provenance.json:evaluation.reports", "No evaluation reports recorded.")
    for rname, rinfo in eval_reports.items():
        if not isinstance(rinfo, dict):
            continue
        rpath = rinfo.get("path", "")
        rsha = rinfo.get("sha256", "")
        if rpath:
            _check_digest_matches(f"evaluation.reports.{rname}", rpath, rsha, repo_root, artifacts_map, report, full_mode)
            eval_shas[rname] = rsha

    # 8. Trained model weights end-to-end linkage check
    models = prov.get("models", {})
    if full_mode and not models:
        report.fail("provenance", "NO_TRAINED_MODELS", "provenance.json:models", "No trained models recorded.")

    for mname, minfo in models.items():
        loc = f"provenance.json:models.{mname}"
        if not isinstance(minfo, dict):
            continue
        bm_ref = minfo.get("base_model", "")
        if bm_ref not in base_model_ids:
            report.fail("provenance", "BROKEN_BASE_MODEL_LINK", loc, f"Model {mname!r} references unknown base_model {bm_ref!r}.")

        artifact_path = minfo.get("path", "")
        artifact_sha = minfo.get("sha256", "")
        if artifact_path:
            _check_digest_matches(loc, artifact_path, artifact_sha, repo_root, artifacts_map, report, full_mode)
        elif full_mode:
            report.fail("provenance", "MISSING_MODEL_PATH", loc, f"Model {mname!r} missing 'path'.")

        if full_mode:
            # Verify dataset split SHA links
            ds_links = minfo.get("dataset_splits", {})
            if not isinstance(ds_links, dict) or not ds_links:
                report.fail("provenance", "MISSING_DATASET_LINKS", loc, f"Model {mname!r} missing dataset_splits SHA-256 links.")
            else:
                for sp_name, sp_sha in ds_links.items():
                    if sp_name not in split_shas:
                        report.fail("provenance", "UNKNOWN_SPLIT_LINK", loc, f"Model {mname!r} links to unknown split {sp_name!r}.")
                    elif split_shas[sp_name] != sp_sha:
                        report.fail("provenance", "SPLIT_SHA_LINK_MISMATCH", loc, f"Model {mname!r} dataset_splits.{sp_name} SHA does not match datasets.splits.{sp_name}.")

            # Verify training script link + git hash
            tscript = minfo.get("training_script", "")
            tscript_sha = minfo.get("training_script_sha256", "")
            tgit = minfo.get("training_git_commit", "")
            if not tscript or not tscript_sha or not SHA256_RE.match(str(tscript_sha)):
                report.fail("provenance", "MISSING_TRAINING_SCRIPT_LINK", loc, f"Model {mname!r} missing training_script / training_script_sha256.")
            else:
                _check_digest_matches(f"{loc}.training_script", tscript, tscript_sha, repo_root, artifacts_map, report, full_mode)
            if not isinstance(tgit, str) or not GIT_SHA_RE.match(tgit):
                report.fail("provenance", "MISSING_TRAINING_GIT_COMMIT", loc, f"Model {mname!r} missing valid 40-hex training_git_commit.")

            # Verify seed & hyperparameters
            if not isinstance(minfo.get("seed"), int):
                report.fail("provenance", "MISSING_SEED", loc, f"Model {mname!r} missing integer 'seed'.")
            hp = minfo.get("hyperparameters")
            if not isinstance(hp, dict) or not hp:
                report.fail("provenance", "MISSING_HYPERPARAMETERS", loc, f"Model {mname!r} missing non-empty 'hyperparameters'.")

            # Verify teacher links
            t_links = minfo.get("teacher_models", [])
            if not isinstance(t_links, list) or not t_links:
                report.fail("provenance", "MISSING_TEACHER_LINKS", loc, f"Model {mname!r} missing teacher_models references.")
            else:
                for tid in t_links:
                    if tid not in teacher_ids:
                        report.fail("provenance", "UNKNOWN_TEACHER_LINK", loc, f"Model {mname!r} references unknown teacher {tid!r}.")

            # Verify eval report SHA-256 link
            ev_sha = minfo.get("eval_report_sha256", "")
            if not isinstance(ev_sha, str) or not SHA256_RE.match(ev_sha):
                report.fail("provenance", "MISSING_EVAL_REPORT_LINK", loc, f"Model {mname!r} missing valid eval_report_sha256.")
            elif ev_sha not in eval_shas.values():
                report.fail("provenance", "UNMATCHED_EVAL_REPORT_SHA", loc, f"Model {mname!r} eval_report_sha256 not found in evaluation.reports.")

    # 9. Runtime contract parity (SYSTEM_PROMPT SHA-256 + schema_version)
    rc = prov.get("runtime_contract", {})
    schema_py = repo_root / "src" / "sudo_guard" / "schema.py"
    if schema_py.is_file() and isinstance(rc, dict):
        expected_prompt_sha = rc.get("system_prompt_sha256", "")
        try:
            sys.path.insert(0, str(repo_root / "src"))
            import importlib
            schema_mod = importlib.import_module("sudo_guard.schema")
            actual_prompt = getattr(schema_mod, "SYSTEM_PROMPT", None)
            actual_ver = getattr(schema_mod, "SCHEMA_VERSION", None)
            if actual_ver is not None and rc.get("payload_schema_version") != actual_ver:
                report.fail(
                    "parity",
                    "SCHEMA_VERSION_MISMATCH",
                    "src/sudo_guard/schema.py",
                    f"Runtime SCHEMA_VERSION={actual_ver!r} != provenance payload_schema_version={rc.get('payload_schema_version')!r}.",
                )
            if isinstance(actual_prompt, str) and expected_prompt_sha:
                actual_sha = sha256_text(actual_prompt)
                if actual_sha != expected_prompt_sha:
                    report.fail(
                        "parity",
                        "SYSTEM_PROMPT_DRIFT",
                        "src/sudo_guard/schema.py",
                        f"Runtime SYSTEM_PROMPT SHA-256 ({actual_sha[:16]}...) != provenance.json ({expected_prompt_sha[:16]}...).",
                    )
        except Exception as exc:
            report.warn("parity", "SCHEMA_IMPORT_SKIPPED", "src/sudo_guard/schema.py", f"Could not import runtime schema for parity check: {exc}")

    report.stats["provenance_base_models"] = len(base_models)
    report.stats["provenance_upstream_datasets"] = len(upstream_datasets)
    report.stats["provenance_teachers"] = len(teachers)
    report.stats["provenance_models"] = len(models)


def audit_release_hygiene(repo_root: Path, report: AuditReport, full_mode: bool) -> None:
    for rel in REQUIRED_RELEASE_FILES:
        p = repo_root / rel
        if not p.is_file():
            report.fail("hygiene", "MISSING_RELEASE_FILE", rel, f"Required release file is missing: {rel}")
            continue
        if full_mode:
            text = p.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for rule_id, pat in PLACEHOLDER_PATTERNS:
                    if pat.search(line):
                        report.fail(
                            "hygiene",
                            rule_id,
                            f"{rel}:{lineno}",
                            f"Unresolved placeholder marker ({rule_id}) found in release file.",
                        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-tolerance open-source release audit gate for sudo-guard.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the sudo-guard repository root.",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "code-only"),
        default="full",
        help="'full' enforces all datasets, model weights, checksums, and provenance links; 'code-only' skips absent .download/ artifacts for lightweight CI.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Path to v1.0 dataset JSONL directory (default: <repo>/.download/v1_data).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Path to v1.0 exported models directory (default: <repo>/.download/v1_models).",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="Path to manifests directory (default: <repo>/manifests).",
    )
    parser.add_argument(
        "--deny-term",
        action="append",
        default=[],
        help="Additional personal/private term to forbid (repeatable; never logged in output).",
    )
    parser.add_argument(
        "--deny-file",
        type=Path,
        default=None,
        help="Optional local denylist file (one term per line; default: .git/audit-denylist.local if present).",
    )
    parser.add_argument(
        "--skip-local-identity",
        action="store_true",
        help="Skip auto-deriving local OS/git identity terms (for synthetic unit testing only).",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to write structured JSON audit report (redacted, zero secrets).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed statistics alongside findings.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    full_mode = args.mode == "full"
    dataset_dir = (args.dataset_dir or (repo_root / ".download" / "v1_data")).resolve()
    models_dir = (args.models_dir or (repo_root / ".download" / "v1_models")).resolve()
    manifest_dir = (args.manifest_dir or (repo_root / "manifests")).resolve()
    deny_file = args.deny_file or (repo_root / ".git" / "audit-denylist.local")

    report = AuditReport(mode=args.mode)
    identity_terms = derive_local_identity_terms(
        repo_root=repo_root,
        extra_terms=args.deny_term,
        deny_file=deny_file,
        skip_local=args.skip_local_identity,
    )
    identity_regexes = build_identity_regexes(identity_terms)
    report.stats["local_identity_rules_loaded"] = len(identity_regexes)

    audit_license_file(repo_root, report)
    audit_tracked_files(repo_root, identity_regexes, report)
    audit_dataset_dir(repo_root, dataset_dir, identity_regexes, report, required=full_mode)
    audit_models_dir(repo_root, models_dir, identity_regexes, report, required=full_mode)
    artifacts_map = audit_artifacts_sha256(
        repo_root,
        manifest_dir / "artifacts.sha256",
        report,
        full_mode=full_mode,
    )
    audit_provenance_chain(
        repo_root,
        manifest_dir / "provenance.json",
        artifacts_map,
        report,
        full_mode=full_mode,
    )
    audit_release_hygiene(repo_root, report, full_mode=full_mode)

    status = "PASS" if report.fail_count == 0 else "FAIL"
    print(f"[audit_release] status={status} mode={args.mode} fails={report.fail_count} warns={report.warn_count}")
    if args.verbose:
        print(json.dumps(report.stats, indent=2))

    for f in report.findings:
        print(f"  [{f.severity}] ({f.check}/{f.rule}) {f.location}: {f.message}")

    if args.json_report:
        out = {
            "status": status,
            "mode": args.mode,
            "fail_count": report.fail_count,
            "warn_count": report.warn_count,
            "stats": report.stats,
            "findings": [
                {
                    "check": f.check,
                    "severity": f.severity,
                    "rule": f.rule,
                    "location": f.location,
                    "message": f.message,
                }
                for f in report.findings
            ],
        }
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    return 0 if report.fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
