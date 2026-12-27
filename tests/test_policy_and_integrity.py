"""Tests for policy validation, user/group authorization, and startup artifact SHA-256 verification."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from sudo_safeguard.policy import (
    ArtifactVerificationError,
    user_allowed_by_policy,
    validate_policy,
    verify_artifacts,
)
from tests.conftest import create_artifact_bundle


def test_example_policy_is_valid(example_policy: dict[str, Any]) -> None:
    res = validate_policy(example_policy)
    assert res.ok is True, f"Errors: {res.errors}"


def test_validate_policy_rejects_insecure_configurations(example_policy: dict[str, Any], tmp_path: Path) -> None:
    # Non-loopback host rejected
    bad_host = {**example_policy, "llm_host": "0.0.0.0"}
    assert validate_policy(bad_host).ok is False

    # Invalid mode rejected
    bad_mode = {**example_policy, "mode": "permissive"}
    assert validate_policy(bad_mode).ok is False

    # Invalid threshold rejected
    bad_thresh = {**example_policy, "sys1_t_allow": 1.5}
    assert validate_policy(bad_thresh).ok is False

    # World-writable policy file rejected
    ww_policy = tmp_path / "policy.json"
    ww_policy.write_text(json.dumps(example_policy), encoding="utf-8")
    os.chmod(ww_policy, 0o666)
    res_ww = validate_policy(example_policy, policy_path=ww_policy)
    assert res_ww.ok is False
    assert any("world-writable" in e for e in res_ww.errors)


def test_user_allowed_by_policy() -> None:
    assert user_allowed_by_policy("root", {"allow_users": ["root"], "allow_groups": []}) is True
    assert user_allowed_by_policy("root", {"allow_users": [], "allow_groups": ["root"]}) is True
    assert user_allowed_by_policy("root", {"allow_users": [], "allow_groups": []}) is False
    assert user_allowed_by_policy("definitely_nonexistent_user_xyz", {"allow_users": ["definitely_nonexistent_user_xyz"], "allow_groups": []}) is False


def test_verify_artifacts_passes_on_valid_manifest_and_json_manifest(tmp_path: Path) -> None:
    policy, manifest_path, files = create_artifact_bundle(tmp_path)
    verified = verify_artifacts(policy)
    assert len(verified) == 4

    # Also test JSON manifest format
    json_manifest = tmp_path / "models" / "artifacts.json"
    json_manifest.write_text(
        json.dumps({"artifacts": [{"path": k, "sha256": v} for k, v in verified.items()]}),
        encoding="utf-8",
    )
    policy["artifact_manifest_path"] = str(json_manifest)
    verified_json = verify_artifacts(policy)
    assert len(verified_json) == 4


def test_verify_artifacts_fails_closed_on_tampering_missing_or_symlink(tmp_path: Path) -> None:
    policy, manifest_path, files = create_artifact_bundle(tmp_path)

    # 1. Flip 1 byte in ONNX model -> must fail closed!
    onnx_path = files["modernbert/model.onnx"]
    orig_onnx = onnx_path.read_bytes()
    onnx_path.write_bytes(orig_onnx + b"X")
    with pytest.raises(ArtifactVerificationError, match="SHA-256 mismatch"):
        verify_artifacts(policy)
    onnx_path.write_bytes(orig_onnx)

    # 2. Tamper GGUF weights -> must fail closed!
    gguf_path = files["qwen08b-sudo-guard-v1-q8_0.gguf"]
    orig_gguf = gguf_path.read_bytes()
    gguf_path.write_bytes(b"TAMPERED-WEIGHTS")
    with pytest.raises(ArtifactVerificationError, match="SHA-256 mismatch"):
        verify_artifacts(policy)
    gguf_path.write_bytes(orig_gguf)

    # 3. World-writable artifact -> must fail closed!
    os.chmod(gguf_path, 0o666)
    with pytest.raises(ArtifactVerificationError, match="world-writable"):
        verify_artifacts(policy)
    os.chmod(gguf_path, 0o640)

    # 4. Symlink artifact -> refused via O_NOFOLLOW!
    alt_gguf = tmp_path / "alt.gguf"
    alt_gguf.write_bytes(orig_gguf)
    gguf_path.unlink()
    os.symlink(alt_gguf, gguf_path)
    with pytest.raises(ArtifactVerificationError, match="Cannot safely open artifact"):
        verify_artifacts(policy)
    gguf_path.unlink()
    gguf_path.write_bytes(orig_gguf)

    # 5. World-writable manifest -> must fail closed (#20.9)!
    os.chmod(manifest_path, 0o666)
    with pytest.raises(ArtifactVerificationError, match="world-writable"):
        verify_artifacts(policy)
    os.chmod(manifest_path, 0o640)

    # 6. Symlink manifest -> refused via O_NOFOLLOW (#20.9)!
    alt_manifest = tmp_path / "alt.sha256"
    alt_manifest.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
    manifest_path.unlink()
    os.symlink(alt_manifest, manifest_path)
    with pytest.raises(ArtifactVerificationError, match="Cannot safely open artifact manifest"):
        verify_artifacts(policy)
    manifest_path.unlink()

    # 7. Missing manifest -> must fail closed!
    with pytest.raises(ArtifactVerificationError, match="manifest not found"):
        verify_artifacts(policy)
