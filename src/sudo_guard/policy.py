"""Policy loading, validation, user/group authorization, and artifact SHA-256 verification."""

from __future__ import annotations

import grp
import hashlib
import json
import os
import pwd
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_POLICY_PATH = Path(os.environ.get("SUDO_GUARD_POLICY", "/opt/sudo-guard/policy.json"))
DEFAULT_SOCKET_PATH = Path(os.environ.get("SUDO_GUARD_SOCKET", "/run/sudo-guard/guard.sock"))
DEFAULT_LOG_PATH = Path(os.environ.get("SUDO_GUARD_LOG", "/var/log/sudo-guard/decisions.jsonl"))
DEFAULT_LLAMA_BIN = Path(os.environ.get("SUDO_GUARD_LLAMA_BIN", "/opt/sudo-guard/bin/llama-server"))
DEFAULT_LLAMA_LIB = Path(os.environ.get("SUDO_GUARD_LLAMA_LIB", "/opt/sudo-guard/bin"))

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
    "/opt/sudo-guard",
    "/etc/pam.d",
    "/etc/pam.conf",
    "/etc/sudoers",
    "/etc/sudoers.d",
    "/etc/sudo.conf",
    "/etc/ld.so.preload",
    "/etc/systemd/system/sudo-guard.service",
    "/etc/systemd/system/sudo-guard.service.d",
    "/usr/lib/systemd/system/sudo-guard.service",
    "/lib/systemd/system/sudo-guard.service",
    "/usr/local/bin/sudo-guard-ctl",
    "/var/log/sudo-guard",
    "/run/sudo-guard",
)

_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class PolicyError(ValueError):
    """Raised when policy configuration is invalid."""


class ArtifactVerificationError(RuntimeError):
    """Raised when required model/tokenizer/calibration artifacts fail SHA-256 verification."""


@dataclass
class ConfigCheckResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verified_artifacts: dict[str, str] = field(default_factory=dict)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_policy(path: Path | str = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    """Load and validate a sudo-guard policy JSON file."""
    policy_path = Path(path)
    try:
        raw = json.loads(policy_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PolicyError(f"Cannot read policy file {policy_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PolicyError(f"Invalid JSON in policy file {policy_path}: {exc}") from exc

    res = validate_policy(raw)
    if not res.ok:
        raise PolicyError("Invalid policy configuration: " + "; ".join(res.errors))
    return raw


def validate_policy(policy: Any, policy_path: Path | None = None) -> ConfigCheckResult:
    """Validate policy schema, security invariants, and optional file permissions."""
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(policy, dict):
        return ConfigCheckResult(ok=False, errors=["Policy must be a JSON object"])

    mode = policy.get("mode", "enforce")
    if mode not in {"enforce", "shadow"}:
        errors.append(f"'mode' must be 'enforce' or 'shadow', got {mode!r}")

    llm_host = policy.get("llm_host", "127.0.0.1")
    if not isinstance(llm_host, str) or llm_host not in LOOPBACK_HOSTS:
        errors.append(
            f"'llm_host' must be a loopback address ({sorted(LOOPBACK_HOSTS)}), got {llm_host!r}"
        )

    llm_port = policy.get("llm_port", 18731)
    if not _is_strict_int(llm_port) or not (1 <= llm_port <= 65535):
        errors.append(f"'llm_port' must be an integer in 1..65535, got {llm_port!r}")

    model_path = policy.get("model_path")
    if not isinstance(model_path, str) or not model_path:
        errors.append("'model_path' must be a non-empty file path string")

    model_alias = policy.get("model_alias")
    if not isinstance(model_alias, str) or not model_alias:
        errors.append("'model_alias' must be a non-empty string")

    sys1_enabled = policy.get("sys1_enabled", True)
    if not isinstance(sys1_enabled, bool):
        errors.append("'sys1_enabled' must be a boolean")
    elif sys1_enabled:
        sys1_dir = policy.get("sys1_model_dir")
        if not isinstance(sys1_dir, str) or not sys1_dir:
            errors.append("'sys1_model_dir' is required when 'sys1_enabled' is true")

    for thresh_key in ("sys1_t_allow", "sys1_t_deny"):
        if thresh_key in policy:
            val = policy[thresh_key]
            if not _is_number(val) or not (0.0 < float(val) <= 1.0):
                errors.append(f"'{thresh_key}' must be a number in (0.0, 1.0], got {val!r}")

    for int_key, min_val in (
        ("sys1_threads", 1),
        ("llm_threads", 1),
        ("llm_ctx_size", 512),
        ("max_script_bytes", 0),
    ):
        if int_key in policy:
            val = policy[int_key]
            if not _is_strict_int(val) or val < min_val:
                errors.append(f"'{int_key}' must be an integer >= {min_val}, got {val!r}")

    timeout_seconds = policy.get("timeout_seconds", 25)
    if not _is_number(timeout_seconds) or float(timeout_seconds) <= 0:
        errors.append(f"'timeout_seconds' must be a positive number, got {timeout_seconds!r}")

    req_verify = policy.get("require_artifact_verification", True)
    if not isinstance(req_verify, bool):
        errors.append("'require_artifact_verification' must be a boolean")
    elif req_verify:
        manifest_path = policy.get("artifact_manifest_path")
        if not isinstance(manifest_path, str) or not manifest_path:
            errors.append(
                "'artifact_manifest_path' must be set when 'require_artifact_verification' is true"
            )
    else:
        warnings.append("Artifact SHA-256 verification is disabled ('require_artifact_verification': false)")

    allow_users = policy.get("allow_users", [])
    allow_groups = policy.get("allow_groups", [])
    if not isinstance(allow_users, list) or not all(isinstance(u, str) and u for u in allow_users):
        errors.append("'allow_users' must be a list of non-empty usernames")
    if not isinstance(allow_groups, list) or not all(isinstance(g, str) and g for g in allow_groups):
        errors.append("'allow_groups' must be a list of non-empty group names")
    if isinstance(allow_users, list) and isinstance(allow_groups, list) and not allow_users and not allow_groups:
        warnings.append("Both 'allow_users' and 'allow_groups' are empty; no user will be auto-approved")

    protected_paths = policy.get("protected_paths", [])
    if not isinstance(protected_paths, list) or not all(
        isinstance(p, str) and p.startswith("/") for p in protected_paths
    ):
        errors.append("'protected_paths' must be a list of absolute paths")

    if "notify_desktop" in policy and not isinstance(policy["notify_desktop"], bool):
        errors.append("'notify_desktop' must be a boolean")

    if policy_path is not None and policy_path.exists():
        try:
            st = os.stat(policy_path)
            if st.st_mode & stat.S_IWOTH:
                errors.append(f"Policy file {policy_path} is world-writable (insecure permissions)")
            if st.st_mode & stat.S_IWGRP:
                warnings.append(f"Policy file {policy_path} is group-writable")
        except OSError as exc:
            warnings.append(f"Could not stat policy file {policy_path}: {exc}")

    return ConfigCheckResult(ok=len(errors) == 0, errors=errors, warnings=warnings)


def user_allowed_by_policy(username: str, policy: dict[str, Any]) -> bool:
    """Return True if `username` is eligible for sudo-guard evaluation via allow_users or allow_groups."""
    if not username:
        return False

    allow_users = set(policy.get("allow_users") or [])
    allow_groups = set(policy.get("allow_groups") or [])
    if not allow_users and not allow_groups:
        return False

    try:
        pw = pwd.getpwnam(username)
    except KeyError:
        return False

    if username in allow_users:
        return True

    if not allow_groups:
        return False

    try:
        primary_group = grp.getgrgid(pw.pw_gid).gr_name
        if primary_group in allow_groups:
            return True
    except KeyError:
        pass

    for g in grp.getgrall():
        if g.gr_name in allow_groups and username in g.gr_mem:
            return True

    return False


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a regular file without following symlinks on final component."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ArtifactVerificationError(f"Cannot safely open artifact {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ArtifactVerificationError(f"Artifact {path} is not a regular file")
        if st.st_mode & stat.S_IWOTH:
            raise ArtifactVerificationError(f"Artifact {path} is world-writable")
        h = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=True) as f:
            fd = -1  # owned by file object now
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def parse_artifact_manifest(manifest_path: Path) -> dict[str, str]:
    """Safely open (O_NOFOLLOW, regular, non-world-writable) and parse a checksum manifest."""
    if not manifest_path.exists() and not manifest_path.is_symlink():
        raise ArtifactVerificationError(f"Artifact checksum manifest not found: {manifest_path}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(manifest_path), flags)
    except OSError as exc:
        raise ArtifactVerificationError(
            f"Cannot safely open artifact manifest {manifest_path}: {exc}"
        ) from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ArtifactVerificationError(f"Artifact manifest {manifest_path} is not a regular file")
        if st.st_mode & stat.S_IWOTH:
            raise ArtifactVerificationError(f"Artifact manifest {manifest_path} is world-writable")
        with os.fdopen(fd, "rb", closefd=True) as f:
            fd = -1
            text = f.read().decode("utf-8")
    except ArtifactVerificationError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise ArtifactVerificationError(
            f"Cannot read artifact manifest {manifest_path}: {exc}"
        ) from exc
    finally:
        if fd >= 0:
            os.close(fd)

    stripped = text.strip()
    if not stripped:
        raise ArtifactVerificationError(f"Artifact checksum manifest is empty: {manifest_path}")

    entries: dict[str, str] = {}
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ArtifactVerificationError(f"Invalid JSON manifest {manifest_path}: {exc}") from exc
        if isinstance(data, dict) and isinstance(data.get("artifacts"), list):
            for item in data["artifacts"]:
                if isinstance(item, dict) and item.get("path") and item.get("sha256"):
                    digest = str(item["sha256"]).lower()
                    if not _SHA256_HEX_RE.match(digest):
                        raise ArtifactVerificationError(f"Malformed SHA-256 in manifest for {item['path']}")
                    entries[str(item["path"])] = digest
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, str) and _SHA256_HEX_RE.match(v):
                    entries[str(k)] = v.lower()
                else:
                    raise ArtifactVerificationError(f"Malformed SHA-256 in manifest for {k!r}")
    else:
        for lineno, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            m = _SHA256_LINE_RE.match(s)
            if not m:
                raise ArtifactVerificationError(
                    f"Malformed checksum line {lineno} in {manifest_path}: {line!r}"
                )
            digest, rel_path = m.group(1).lower(), m.group(2).strip()
            entries[rel_path] = digest

    if not entries:
        raise ArtifactVerificationError(f"No checksum entries found in {manifest_path}")
    return entries


def _resolve_expected_hash(artifact: Path, manifest_path: Path, entries: dict[str, str]) -> str | None:
    """Match an artifact path against manifest entries (exact, relative to manifest dir, or unique suffix)."""
    candidates = [str(artifact), str(artifact.resolve())]
    try:
        candidates.append(str(artifact.relative_to(manifest_path.parent)))
    except ValueError:
        pass
    try:
        candidates.append(str(artifact.resolve().relative_to(manifest_path.parent.resolve())))
    except ValueError:
        pass

    for key in candidates:
        if key in entries:
            return entries[key]

    # Unique relative suffix match (e.g. "modernbert/model.onnx" or unique basename)
    parts = artifact.parts
    for depth in (2, 1):
        if len(parts) >= depth:
            suffix = "/".join(parts[-depth:])
            matched = [
                digest
                for k, digest in entries.items()
                if k == suffix or k.endswith("/" + suffix)
            ]
            if len(matched) == 1:
                return matched[0]
            if len(matched) > 1:
                if len(set(matched)) == 1:
                    return matched[0]
                raise ArtifactVerificationError(
                    f"Ambiguous manifest entries matching {artifact} (suffix {suffix!r})"
                )
    return None


def required_runtime_artifacts(policy: dict[str, Any]) -> list[Path]:
    """List all runtime model/tokenizer/calibration files required by policy."""
    artifacts: list[Path] = []
    if policy.get("sys1_enabled", True):
        mb_dir = Path(str(policy["sys1_model_dir"]))
        artifacts.extend([
            mb_dir / "model.onnx",
            mb_dir / "tokenizer.json",
            mb_dir / "calibration.json",
        ])
    model_path = policy.get("model_path")
    if model_path:
        artifacts.append(Path(str(model_path)))
    return artifacts


def verify_artifacts(policy: dict[str, Any]) -> dict[str, str]:
    """Verify SHA-256 of all required ONNX/tokenizer/calibration/GGUF artifacts against manifest.

    Fails closed by raising ArtifactVerificationError on any missing manifest, missing entry,
    symlink/non-regular file, world-writable artifact, or SHA-256 mismatch.
    """
    if not policy.get("require_artifact_verification", True):
        return {}

    manifest_raw = policy.get("artifact_manifest_path")
    if not manifest_raw:
        raise ArtifactVerificationError(
            "require_artifact_verification is enabled but artifact_manifest_path is not configured"
        )
    manifest_path = Path(str(manifest_raw))
    entries = parse_artifact_manifest(manifest_path)

    verified: dict[str, str] = {}
    for artifact in required_runtime_artifacts(policy):
        if not artifact.exists():
            raise ArtifactVerificationError(f"Required runtime artifact missing: {artifact}")
        expected = _resolve_expected_hash(artifact, manifest_path, entries)
        if expected is None:
            raise ArtifactVerificationError(
                f"Required runtime artifact {artifact} is missing from checksum manifest {manifest_path}"
            )
        actual = compute_file_sha256(artifact)
        if actual != expected:
            raise ArtifactVerificationError(
                f"SHA-256 mismatch for {artifact}: expected {expected}, got {actual}"
            )
        verified[str(artifact)] = actual
    return verified
