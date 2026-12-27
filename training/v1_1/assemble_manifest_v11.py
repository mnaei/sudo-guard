#!/usr/bin/env python3
"""Assemble unified sudo-safeguard v1.1.0 training_manifest_v11.json with full SHA-256 lineage."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
V1_TRAIN_DIR = REPO_ROOT / "training" / "v1_train"
for _p in (SCRIPT_DIR, V1_TRAIN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common_v1 import (  # noqa: E402
    SCHEMA_SOURCE,
    SCHEMA_VERSION,
    SYSTEM_PROMPT,
    get_git_commit,
    scan_text_files_for_pii,
    sha256_file,
    sha256_text,
)


def main() -> int:
    v11_dir = REPO_ROOT / ".download" / "v1_1"
    v1_models_dir = REPO_ROOT / ".download" / "v1_models"

    ds_manifest = json.loads((v11_dir / "train_v11_manifest.json").read_text(encoding="utf-8"))
    s1_manifest = json.loads((v11_dir / "sys1_manifest_v11.json").read_text(encoding="utf-8"))
    s2_manifest = json.loads((v11_dir / "sys2_manifest_v11.json").read_text(encoding="utf-8"))
    v1_manifest = json.loads((v1_models_dir / "training_manifest.json").read_text(encoding="utf-8"))

    # Refresh exact on-disk SHA-256s for all scripts and exported artifacts
    git_commit = get_git_commit(REPO_ROOT)
    s1_manifest["git_commit"] = git_commit
    s1_manifest["script_sha256"] = sha256_file(SCRIPT_DIR / "train_sys1_v11.py")
    mb_dir = v11_dir / "modernbert_sudo_guard_v11"
    for fn in ("model.onnx", "tokenizer.json", "tokenizer_config.json", "config.json", "calibration.json"):
        p = mb_dir / fn
        assert p.exists(), f"Missing Sys1 artifact: {p}"
        s1_manifest["artifacts"][fn] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    s2_manifest["git_commit"] = git_commit
    s2_manifest["script_sha256"] = sha256_file(SCRIPT_DIR / "train_sys2_v11.py")
    gguf_dir = v11_dir / "qwen08b_v11_gguf"
    for gname, gmeta in s2_manifest["gguf_artifacts"].items():
        gp = gguf_dir / gname
        assert gp.exists(), f"Missing Sys2 GGUF: {gp}"
        actual_sha = sha256_file(gp)
        assert actual_sha == gmeta["sha256"], f"SHA mismatch on {gname}: {actual_sha} != {gmeta['sha256']}"

    unified = {
        "pipeline": "sudo-safeguard-v1.1.0-student-training",
        "version": "1.1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "schema_version": SCHEMA_VERSION,
        "schema_source": SCHEMA_SOURCE,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "compute_environment": {
            "training_platform": "Google Colab (Tesla T4 sm_75, 14.56 GiB VRAM)",
            "local_gpu_vram_used_mib": 0,
            "colab_sessions_active_post_export": 0,
        },
        "scripts": {
            "build_train_v11": {
                "path": "training/v1_1/build_train_v11.py",
                "sha256": sha256_file(SCRIPT_DIR / "build_train_v11.py"),
            },
            "train_sys1_v11": {
                "path": "training/v1_1/train_sys1_v11.py",
                "sha256": sha256_file(SCRIPT_DIR / "train_sys1_v11.py"),
            },
            "train_sys2_v11": {
                "path": "training/v1_1/train_sys2_v11.py",
                "sha256": sha256_file(SCRIPT_DIR / "train_sys2_v11.py"),
            },
            "eval_v11": {
                "path": "training/v1_1/eval_v11.py",
                "sha256": sha256_file(SCRIPT_DIR / "eval_v11.py"),
            },
            "common_v1": {
                "path": "training/v1_train/common_v1.py",
                "sha256": sha256_file(V1_TRAIN_DIR / "common_v1.py"),
            },
        },
        "distillation_provenance": v1_manifest.get("distillation_provenance"),
        "datasets": {
            "base_v1_splits_unchanged": ds_manifest["base_v1_splits_unchanged"],
            "train_v11": {
                "path": ".download/v1_1/train_v11.jsonl",
                "rows": ds_manifest["train_v11"]["rows"],
                "sha256": ds_manifest["train_v11"]["sha256"],
                "verdicts": ds_manifest["train_v11"]["verdicts"],
                "warn_unique_pct": ds_manifest["train_v11"]["warn_unique_pct"],
                "licenses": ds_manifest["train_v11"]["licenses"],
                "noise_cleaning_dropped": ds_manifest["train_v11"]["noise_cleaning_dropped"],
                "augmentation": ds_manifest["train_v11"]["augmentation"],
                "audit_passed": ds_manifest["train_v11"]["audit"]["passed"],
            },
            "eval_shellrisk_20to1_v11": {
                "path": ".download/v1_1/eval_shellrisk_20to1_v11.jsonl",
                "rows": ds_manifest["eval_shellrisk_20to1_v11"]["total_rows"],
                "risky_rows": ds_manifest["eval_shellrisk_20to1_v11"]["risky_rows"],
                "benign_rows": ds_manifest["eval_shellrisk_20to1_v11"]["benign_rows"],
                "benign_to_risky_ratio": ds_manifest["eval_shellrisk_20to1_v11"]["benign_to_risky_ratio"],
                "sha256": ds_manifest["eval_shellrisk_20to1_v11"]["sha256"],
                "licenses": ds_manifest["eval_shellrisk_20to1_v11"]["licenses"],
                "excluded_by_license": ds_manifest["eval_shellrisk_20to1_v11"]["excluded_by_license"],
                "train_calib_overlap": ds_manifest["eval_shellrisk_20to1_v11"]["train_calib_overlap"],
                "audit_passed": ds_manifest["eval_shellrisk_20to1_v11"]["audit"]["passed"],
            },
        },
        "system1_modernbert_v11": s1_manifest,
        "system2_qwen08b_v11": s2_manifest,
    }

    out_path = v11_dir / "training_manifest_v11.json"
    out_path.write_text(json.dumps(unified, indent=2), encoding="utf-8")

    # Verify zero PII/secrets and zero PII inside binary GGUF headers via scripts/audit_release.py
    pii_hits = scan_text_files_for_pii([out_path])
    assert not pii_hits, f"PII detected in training_manifest_v11.json: {pii_hits}"

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import audit_release  # noqa: E402

    rep = audit_release.AuditReport(mode="full")
    id_terms = audit_release.derive_local_identity_terms(REPO_ROOT, [], None, skip_local=False)
    id_re = audit_release.build_identity_regexes(id_terms)
    audit_release.audit_models_dir(
        REPO_ROOT,
        v1_models_dir,
        id_re,
        rep,
        required=True,
        v11_dir=v11_dir,
    )
    assert rep.fail_count == 0, f"audit_models_dir failed on v1_1: {rep.findings}"
    print(
        f"[manifest-v1.1] Wrote {out_path} (SHA256={sha256_file(out_path)}) | "
        f"audit_models_dir PASS (0 fails, GGUFs scanned={rep.stats.get('model_gguf_headers_scanned')}, "
        f"CRC validated={rep.stats.get('crc_calibration_files_validated')})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
