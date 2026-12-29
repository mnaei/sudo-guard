"""Policy loading, validation, user/group authorization, and artifact SHA-256 verification."""

from __future__ import annotations

import grp
import hashlib
import json
import os
import posixpath
import pwd
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_POLICY_PATH = Path(os.environ.get("SUDO_SAFEGUARD_POLICY", "/opt/sudo-safeguard/policy.json"))
DEFAULT_SOCKET_PATH = Path(os.environ.get("SUDO_SAFEGUARD_SOCKET", "/run/sudo-safeguard/safeguard.sock"))
DEFAULT_LOG_PATH = Path(os.environ.get("SUDO_SAFEGUARD_LOG", "/var/log/sudo-safeguard/decisions.jsonl"))
DEFAULT_LLAMA_BIN = Path(os.environ.get("SUDO_SAFEGUARD_LLAMA_BIN", "/opt/sudo-safeguard/bin/llama-server"))
DEFAULT_LLAMA_LIB = Path(os.environ.get("SUDO_SAFEGUARD_LLAMA_LIB", "/opt/sudo-safeguard/bin"))

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

DEFAULT_PROTECTED_PATHS: tuple[str, ...] = (
    "/opt/sudo-safeguard",
    "/etc/pam.d",
    "/etc/pam.conf",
    "/etc/sudoers",
    "/etc/sudoers.d",
    "/etc/sudo.conf",
    "/etc/ld.so.preload",
    "/etc/systemd/system/sudo-safeguard.service",
    "/etc/systemd/system/sudo-safeguard.service.d",
    "/usr/lib/systemd/system/sudo-safeguard.service",
    "/lib/systemd/system/sudo-safeguard.service",
    "/usr/local/bin/sudo-safeguard-ctl",
    "/var/log/sudo-safeguard",
    "/run/sudo-safeguard",
)

_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

VALID_POLICY_RULE_ACTIONS = frozenset({"allow", "warn", "deny"})
ALLOWED_POLICY_RULE_KEYS = frozenset({
    "name",
    "action",
    "binary",
    "argv_prefix",
    "cwd_prefix",
    "users",
    "target_users",
    "reason",
})
_INTERACTIVE_SHELL_MARKERS = frozenset({"<interactive-root-shell>", "<interactive-shell>"})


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
    """Load and validate a sudo-safeguard policy JSON file."""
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

    if "sys1_model_file" in policy:
        model_file = policy["sys1_model_file"]
        if (
            not isinstance(model_file, str)
            or not model_file
            or "\x00" in model_file
            or "/" in model_file
            or "\\" in model_file
            or ".." in model_file
            or not model_file.endswith(".onnx")
        ):
            errors.append(
                f"'sys1_model_file' must be a clean relative '*.onnx' filename, got {model_file!r}"
            )

    for thresh_key in ("sys1_t_allow", "sys1_t_deny"):
        if thresh_key in policy and policy[thresh_key] is not None:
            val = policy[thresh_key]
            if not _is_number(val) or not (0.0 < float(val) <= 1.0):
                errors.append(f"'{thresh_key}' must be null or a number in (0.0, 1.0], got {val!r}")

    for int_key, min_val in (
        ("sys1_threads", 1),
        ("llm_threads", 1),
        ("llm_ctx_size", 512),
        ("max_script_bytes", 0),
        ("circuit_breaker_consecutive_denies", 1),
        ("circuit_breaker_window_denies", 1),
    ):
        if int_key in policy:
            val = policy[int_key]
            if not _is_strict_int(val) or val < min_val:
                errors.append(f"'{int_key}' must be an integer >= {min_val}, got {val!r}")

    for pos_num_key in ("circuit_breaker_window_seconds", "circuit_breaker_cooldown_seconds"):
        if pos_num_key in policy:
            val = policy[pos_num_key]
            if not _is_number(val) or float(val) <= 0.0:
                errors.append(f"'{pos_num_key}' must be a positive number, got {val!r}")

    if "circuit_breaker_log_coalesce_seconds" in policy:
        val = policy["circuit_breaker_log_coalesce_seconds"]
        if not _is_number(val) or float(val) < 0.0 or float(val) > 3600.0:
            errors.append(
                f"'circuit_breaker_log_coalesce_seconds' must be a number in [0, 3600], got {val!r}"
            )

    for bool_key in ("circuit_breaker_enabled", "deny_untrusted_script_owner"):
        if bool_key in policy and not isinstance(policy[bool_key], bool):
            errors.append(f"'{bool_key}' must be a boolean")

    if "policy_rules" in policy:
        raw_rules = policy["policy_rules"]
        if not isinstance(raw_rules, list):
            errors.append("'policy_rules' must be a list of rule objects")
        else:
            seen_rule_names: set[str] = set()
            for idx, rule in enumerate(raw_rules):
                rprefix = f"policy_rules[{idx}]"
                if not isinstance(rule, dict):
                    errors.append(f"'{rprefix}' must be an object")
                    continue
                unknown = sorted(set(rule.keys()) - ALLOWED_POLICY_RULE_KEYS)
                if unknown:
                    errors.append(f"'{rprefix}' has unknown key(s): {unknown}")
                rname = rule.get("name")
                if not isinstance(rname, str) or not rname.strip():
                    errors.append(f"'{rprefix}.name' must be a non-empty string")
                elif rname in seen_rule_names:
                    warnings.append(f"Duplicate policy_rules name {rname!r}")
                else:
                    seen_rule_names.add(rname)

                raction = rule.get("action")
                if not isinstance(raction, str) or raction.lower() not in VALID_POLICY_RULE_ACTIONS:
                    errors.append(
                        f"'{rprefix}.action' must be one of {sorted(VALID_POLICY_RULE_ACTIONS)}, got {raction!r}"
                    )

                has_scope = False
                if "binary" in rule:
                    rb = rule["binary"]
                    if not isinstance(rb, str) or not rb.strip() or "\x00" in rb:
                        errors.append(f"'{rprefix}.binary' must be a non-empty string")
                    else:
                        has_scope = True

                if "argv_prefix" in rule:
                    ap = rule["argv_prefix"]
                    if not isinstance(ap, list) or not ap or not all(
                        isinstance(x, str) and bool(x) and "\x00" not in x for x in ap
                    ):
                        errors.append(f"'{rprefix}.argv_prefix' must be a non-empty list of non-empty strings")
                    else:
                        has_scope = True

                if "cwd_prefix" in rule:
                    cp = rule["cwd_prefix"]
                    if not isinstance(cp, str) or not cp.startswith("/") or "\x00" in cp:
                        errors.append(f"'{rprefix}.cwd_prefix' must be an absolute path string")
                    else:
                        has_scope = True

                if not has_scope:
                    errors.append(
                        f"'{rprefix}' must specify at least one scope predicate ('binary', 'argv_prefix', or 'cwd_prefix')"
                    )

                for list_key in ("users", "target_users"):
                    if list_key in rule:
                        lv = rule[list_key]
                        if not isinstance(lv, list) or not lv or not all(
                            isinstance(x, str) and bool(x) for x in lv
                        ):
                            errors.append(f"'{rprefix}.{list_key}' must be a non-empty list of strings")

                if "reason" in rule and not isinstance(rule["reason"], str):
                    errors.append(f"'{rprefix}.reason' must be a string")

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

    if "notify_tty" in policy and not isinstance(policy["notify_tty"], bool):
        errors.append("'notify_tty' must be a boolean")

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
    """Return True if `username` is eligible for sudo-safeguard evaluation via allow_users or allow_groups."""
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
        model_file = str(policy.get("sys1_model_file") or "model.onnx")
        artifacts.extend([
            mb_dir / model_file,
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


def _extract_effective_cwd(req: dict[str, Any]) -> str:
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
        if last_chdir.startswith("/"):
            return posixpath.normpath(last_chdir)
        if cwd:
            return posixpath.normpath(posixpath.join(cwd, last_chdir))
        return posixpath.normpath(last_chdir)
    return posixpath.normpath(cwd) if cwd else ""


def _rule_matches_binary(rule_binary: str, resolved_binary: str, unwrapped_argv: list[str]) -> bool:
    if not unwrapped_argv:
        return False
    cmd0 = unwrapped_argv[0]
    if rule_binary.startswith("/"):
        if not resolved_binary:
            return False
        norm_rule = posixpath.normpath(rule_binary)
        norm_res = posixpath.normpath(resolved_binary)
        if norm_res == norm_rule:
            return True
        try:
            if os.path.exists(norm_rule) and os.path.realpath(norm_rule) == norm_res:
                return True
        except OSError:
            pass
        return False

    # Bare basename: if resolved_binary is known, both resolved_binary and argv[0] basenames must match
    if resolved_binary:
        return Path(resolved_binary).name == rule_binary and Path(cmd0).name == rule_binary
    return Path(cmd0).name == rule_binary


def _rule_matches_argv_prefix(
    prefix: list[str],
    resolved_binary: str,
    unwrapped_argv: list[str],
) -> bool:
    if len(unwrapped_argv) < len(prefix):
        return False
    first_pat = prefix[0]
    first_actual = unwrapped_argv[0]
    if first_pat.startswith("/"):
        norm_pat = posixpath.normpath(first_pat)
        if posixpath.normpath(first_actual) != norm_pat:
            if not (resolved_binary and posixpath.normpath(resolved_binary) == norm_pat):
                return False
    else:
        if Path(first_actual).name != first_pat:
            return False
        if resolved_binary and Path(resolved_binary).name != first_pat:
            return False

    for pat_arg, actual_arg in zip(prefix[1:], unwrapped_argv[1:], strict=False):
        if actual_arg != pat_arg:
            return False
    return True


def _rule_matches_cwd_prefix(cwd_prefix: str, eff_cwd: str) -> bool:
    if not eff_cwd or not eff_cwd.startswith("/"):
        return False
    norm_prefix = posixpath.normpath(cwd_prefix)
    norm_cwd = posixpath.normpath(eff_cwd)
    if norm_prefix == "/":
        return True
    return norm_cwd == norm_prefix or norm_cwd.startswith(norm_prefix + "/")


def evaluate_policy_rules(req: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any] | None:
    """Evaluate declarative operator `policy_rules` (first-match-wins).

    SECURITY INVARIANT: Must ONLY be called AFTER immutable Stage 0 (`self_protect`),
    Stage 0.5 (`ast_guard`), and `circuit_breaker` have all passed.
    """
    rules = policy.get("policy_rules")
    if not isinstance(rules, list) or not rules:
        return None

    from sudo_safeguard.self_protect import unwrap_command_wrappers

    target_argv: list[str] = [str(x) for x in (req.get("target_argv") or [])]
    if not target_argv:
        return None

    base_cwd = _extract_effective_cwd(req)
    unwrapped_argv, eff_cwd, _ = unwrap_command_wrappers(target_argv, cwd=base_cwd)
    if not unwrapped_argv:
        return None

    resolved_binary = str(req.get("resolved_binary") or "")
    user = str(req.get("user") or "")
    target_user = str(req.get("target_user") or "root")
    is_interactive = unwrapped_argv[0] in _INTERACTIVE_SHELL_MARKERS
    has_unsafe_snippet = any(
        bool(sc.get("truncated") or sc.get("is_symlink") or sc.get("world_writable"))
        for sc in (req.get("script_snippets") or [])
    )

    for rule in rules:
        if not isinstance(rule, dict):
            continue
        action = str(rule.get("action") or "").lower()
        name = str(rule.get("name") or "unnamed")
        if action not in VALID_POLICY_RULE_ACTIONS:
            continue

        # Never allow declarative `allow` rules to auto-approve interactive shells or unsafe/truncated scripts
        if action == "allow" and (is_interactive or has_unsafe_snippet):
            continue

        if "users" in rule and user not in rule["users"]:
            continue
        if "target_users" in rule and target_user not in rule["target_users"]:
            continue
        if "binary" in rule and not _rule_matches_binary(str(rule["binary"]), resolved_binary, unwrapped_argv):
            continue
        if "argv_prefix" in rule and not _rule_matches_argv_prefix(
            [str(x) for x in rule["argv_prefix"]],
            resolved_binary,
            unwrapped_argv,
        ):
            continue
        if "cwd_prefix" in rule and not _rule_matches_cwd_prefix(str(rule["cwd_prefix"]), eff_cwd):
            continue

        default_reasons = {
            "allow": f"Matched operator allow policy rule '{name}'.",
            "warn": f"Matched operator warn policy rule '{name}'; manual password required.",
            "deny": f"Matched operator deny policy rule '{name}'; manual password required.",
        }
        verdict_map = {"allow": ("ALLOW", "low"), "warn": ("WARN", "medium"), "deny": ("DENY", "high")}
        verdict, risk = verdict_map[action]
        reason = str(rule.get("reason") or default_reasons[action]).strip() or default_reasons[action]
        return {
            "verdict": verdict,
            "risk": risk,
            "reason": reason,
            "source": f"policy-rule:{name}",
            "stage": "policy_rule",
            "rule_name": name,
        }

    return None


def check_other_privilege_elevators(root_prefix: Path | str = "/") -> list[str]:
    """Return non-fatal advisory warnings for alternative privilege elevators not covered by sudo-safeguard."""
    root = Path(root_prefix)
    warnings: list[str] = []

    # 1. systemd run0
    run0_bins = [root / "usr/bin/run0", root / "bin/run0"]
    if any(p.exists() for p in run0_bins):
        pam_run0 = root / "etc/pam.d/systemd-run0"
        if pam_run0.is_file():
            try:
                content = pam_run0.read_text(encoding="utf-8", errors="replace")
                if "sudo-safeguard" not in content and "pam_sudo_safeguard" not in content:
                    warnings.append(
                        "Alternative privilege elevator detected: /usr/bin/run0 is installed and "
                        "/etc/pam.d/systemd-run0 does not invoke sudo-safeguard."
                    )
            except OSError:
                warnings.append(
                    "Alternative privilege elevator detected: /usr/bin/run0 is installed "
                    "(could not read /etc/pam.d/systemd-run0 to verify sudo-safeguard coverage)."
                )
        else:
            warnings.append(
                "Alternative privilege elevator detected: /usr/bin/run0 is installed; "
                "run0 uses systemd-run0 PAM/polkit rather than /etc/pam.d/sudo."
            )

    # 2. OpenDoas (doas)
    doas_bins = [root / "usr/bin/doas", root / "usr/local/bin/doas", root / "bin/doas"]
    if any(p.exists() for p in doas_bins):
        warnings.append(
            "Alternative privilege elevator detected: doas binary is installed; "
            "sudo-safeguard only audits sudo PAM sessions."
        )

    # 3. Custom Polkit rules in /etc/polkit-1/rules.d
    polkit_dir = root / "etc/polkit-1/rules.d"
    if polkit_dir.is_dir():
        try:
            custom_rules = sorted(p.name for p in polkit_dir.glob("*.rules") if p.is_file())
            if custom_rules:
                warnings.append(
                    f"Custom Polkit rules detected in /etc/polkit-1/rules.d ({len(custom_rules)} "
                    "file(s)); pkexec/polkit privilege elevations are not audited by sudo-safeguard."
                )
        except PermissionError:
            pass
        except OSError:
            pass

    return warnings
