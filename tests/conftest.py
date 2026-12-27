"""Shared pytest fixtures for sudo-safeguard v1.0 test suite."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def example_policy() -> dict[str, Any]:
    return json.loads((REPO_ROOT / "policy.example.json").read_text(encoding="utf-8"))


def make_request(**overrides: Any) -> dict[str, Any]:
    """Create a valid v1.0 request payload with generic non-PII defaults."""
    base: dict[str, Any] = {
        "schema_version": 1,
        "user": "alice",
        "target_user": "root",
        "sudo_flags": [],
        "env_overrides": [],
        "sudo_argv": ["sudo", "apt-get", "update"],
        "target_argv": ["apt-get", "update"],
        "resolved_binary": "/usr/bin/apt-get",
        "cwd": "/home/alice",
        "tty": "/dev/pts/1",
        "stdin_is_pipe": False,
        "ancestry": ["sudo(1234)", "bash(1200)"],
        "script_snippets": [],
    }
    base.update(overrides)
    return base


def create_artifact_bundle(base_dir: Path) -> tuple[dict[str, Any], Path, dict[str, Path]]:
    """Create dummy ONNX/tokenizer/calibration/GGUF artifacts and a matching sha256 manifest."""
    models_dir = base_dir / "models"
    mb_dir = models_dir / "modernbert"
    mb_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "modernbert/model.onnx": mb_dir / "model.onnx",
        "modernbert/tokenizer.json": mb_dir / "tokenizer.json",
        "modernbert/calibration.json": mb_dir / "calibration.json",
        "qwen08b-sudo-guard-v1-q8_0.gguf": models_dir / "qwen08b-sudo-guard-v1-q8_0.gguf",
    }
    files["modernbert/model.onnx"].write_bytes(b"fake-onnx-model-bytes-v1")
    files["modernbert/tokenizer.json"].write_text('{"version": "1.0"}', encoding="utf-8")
    files["modernbert/calibration.json"].write_text(
        json.dumps({"temperature": 2.765, "t_allow": 0.94, "t_deny": 0.97, "id2label": {"0": "ALLOW", "1": "WARN", "2": "DENY"}}),
        encoding="utf-8",
    )
    files["qwen08b-sudo-guard-v1-q8_0.gguf"].write_bytes(b"GGUF-fake-model-weights-v1")

    manifest_path = models_dir / "artifacts.sha256"
    lines = []
    for rel, path in files.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    policy = json.loads((REPO_ROOT / "policy.example.json").read_text(encoding="utf-8"))
    policy["sys1_model_dir"] = str(mb_dir)
    policy["model_path"] = str(files["qwen08b-sudo-guard-v1-q8_0.gguf"])
    policy["artifact_manifest_path"] = str(manifest_path)
    policy["audit_log_path"] = str(base_dir / "decisions.jsonl")
    return policy, manifest_path, files
