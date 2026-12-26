# End-to-End Traceability & Cryptographic Provenance

`sudo-guard` v1.0 is designed so that **every model weight, calibration file, dataset split, evaluation metric, and runtime prompt** can be independently audited from raw open-source inputs all the way to the deployed binary artifacts on disk.

---

## 1. Provenance Graph

```mermaid
flowchart LR
    U["Upstream Open Datasets<br/>(Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0)<br/>+ Synthetic Red-Team Generator"] --> D1["Raw & Deduplicated Splits<br/>all_raw_v1.jsonl<br/>(zero PII, zero leakage)"]
    D1 --> T["Open-License 3-Teacher Ensemble<br/>+ Tie-Breaker (distillation-permitted TOS)"]
    T --> D2["Consensus Splits (SHA-256 pinned)<br/>train / calib / eval_standard / eval_redteam"]
    B1["Base Model: ModernBERT-base<br/>(Apache-2.0, pinned HF revision)"] --> M1["System 1 ONNX + Tokenizer + calibration.json<br/>(SHA-256 pinned)"]
    B2["Base Model: Qwen3.5<br/>(Apache-2.0, pinned HF revision)"] --> M2["System 2 SFT + LoRA-DPO GGUF<br/>(SHA-256 pinned)"]
    D2 --> M1
    D2 --> M2
    M1 --> E["Local CPU-Only Evaluation<br/>eval_standard + eval_redteam<br/>(eval_summary.json SHA-256 pinned)"]
    M2 --> E
    E --> P["manifests/provenance.json<br/>+ manifests/artifacts.sha256"]
    P --> G["scripts/audit_release.py<br/>(Zero-Tolerance Automated Release Gate)"]
```

---

## 2. Canonical Manifests

Two tracked manifests under `manifests/` form the root of trust for every release:

### A. `manifests/artifacts.sha256`
Standard `sha256sum`-compatible manifest covering:
- All v1.0 pipeline scripts (`training/v1_data/*.py`, `training/v1_train/*.py`, `scripts/audit_release.py`)
- Core runtime contract (`src/sudo_guard/schema.py`)
- All v1.0 dataset files (`all_raw_v1.jsonl`, `train_consensus.jsonl`, `calib_consensus.jsonl`, `eval_standard_consensus.jsonl`, `eval_redteam_consensus.jsonl`, `license_audit.json`)
- Teacher labeling & tie-breaking outputs
- Exported System 1 artifacts (`model.onnx`, `tokenizer.json`, `tokenizer_config.json`, `config.json`, `calibration.json`)
- Exported System 2 artifacts (`*.gguf` quantizations)
- Training manifest (`training_manifest.json`) and evaluation summaries (`eval_summary.json`, `eval_report.html`)

Verify all local artifacts directly with standard tooling or via the audit gate:

```bash
sha256sum -c manifests/artifacts.sha256
```

### B. `manifests/provenance.json`
Structured JSON lineage graph (`schema_version: 1`) recording:
- `project` — release version and SPDX license (`Apache-2.0`)
- `repo` — exact 40-character git commit SHA of the audited source tree
- `runtime_contract` — `payload_schema_version` (`1`), exact `system_prompt_sha256`, and `sys1_formatter_spec`
- `base_models[]` — every student base model with Hugging Face repo ID, pinned commit `revision`, and approved SPDX license
- `upstream_datasets[]` — every included upstream dataset with source URL/repo, pinned revision/date, approved SPDX license, and row contribution
- `excluded_sources[]` — transparent audit record of candidate datasets or models **explicitly excluded** due to incompatible licenses (e.g., Llama 3.1 distillation restrictions, NC/SA/GPL/unlicensed sources) so reviewers can verify they contribute 0 rows and 0 labels
- `teacher_models[]` — every teacher model with exact Hugging Face repo, GGUF filename, revision/SHA-256, license (or documented `distillation_permitted: true` + `tos_reference` for the API tie-breaker), and output JSONL SHA-256
- `datasets.splits` — `train`, `calib`, `eval_standard`, `eval_redteam` paths, exact row counts, class balances, zero-overlap verification stats, and SHA-256 digests
- `scripts` — exact repo-relative paths and SHA-256 digests of data, training, evaluation, and audit scripts
- `models` — each exported student artifact linked cryptographically to:
  - `base_model` (key into `base_models[]`)
  - `teacher_models[]` (keys into `teacher_models[]`)
  - `dataset_splits` (exact SHA-256s of `train` and `calib`)
  - `training_script` + `training_script_sha256` + `training_git_commit`
  - `seed`, `hyperparameters`, `package_versions`
  - `path` + `sha256`
  - `eval_report_sha256` (linked to `evaluation.reports`)
- `evaluation.reports` — paths, SHA-256 digests, and headline metrics of all local CPU-only evaluation outputs

---

## 3. License Compliance Policy

To ensure the entire `sudo-guard` v1.0 release (code + dataset + weights) can be freely audited, redistributed, and used commercially under **Apache-2.0**, `scripts/audit_release.py` enforces an allowlist of compatible open-source SPDX licenses for every base model, open-weight teacher, and upstream dataset:

- **Allowed:** `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `CC-BY-4.0`, `CC0-1.0`
- **Excluded:** Non-commercial (`CC-BY-NC-*`), copyleft/share-alike (`GPL-*`, `CC-BY-SA-*`), model-family distillation restrictions (e.g., Llama Community License §1(b)(v) restricting non-Llama distillation), and unlicensed or `license: other` repos.

Excluded v0.2 prototype sources (such as Llama-3.1-licensed teachers or unlicensed community merges) are documented in `manifests/provenance.json` under `excluded_sources[]` and verified to have zero participation in v1.0.

---

## 4. Automated Release Audit Gate (`scripts/audit_release.py`)

Before any release tag, GitHub push, or Hugging Face Hub upload, run:

```bash
# Full release bundle audit (code + datasets + models + checksums + provenance chain)
python3 scripts/audit_release.py --mode full --verbose

# Lightweight CI audit (when large .download/ weights & datasets are not present)
python3 scripts/audit_release.py --mode code-only --verbose
```

### Enforced Zero-Tolerance Checks
1. **Zero PII & Secrets (Tracked & Working-Tree Files):** Scans all repo files for personal usernames/hostnames (derived dynamically at runtime without hardcoding private strings in source), non-generic `/home/<user>` / `/Users/<user>` paths, private emails, private git remote domains, local workspace/secret paths, PEM private keys, JWTs, and cloud/LLM API keys.
2. **Zero PII, Valid Schema & Zero Leakage (Datasets):** Parses every line of every v1.0 `.jsonl` split, verifies valid JSON, zero PII/secrets, approved `source_license`, and independently asserts **0 overlapping normalized commands** across `train`, `calib`, `eval_standard`, and `eval_redteam`.
3. **Exported Model & GGUF Header Inspection:** Audits `config.json`, `tokenizer.json` metadata, `tokenizer_config.json`, `calibration.json`, `training_manifest.json`, `eval_summary.json`, and parses binary **GGUF v2/v3 KV metadata headers** (including `tokenizer.chat_template` and `general.*` fields) to verify zero PII/secret leakage inside exported weights.
4. **License Verification:** Validates top-level Apache-2.0 `LICENSE` and every license entry in `manifests/provenance.json`.
5. **SHA-256 Integrity:** Recomputes on-disk SHA-256 for every file in `manifests/artifacts.sha256` and verifies exact equality.
6. **Unbroken Provenance Chain:** Confirms every model weight in `manifests/provenance.json` resolves to verified base-model revisions, dataset split SHA-256s, teacher outputs, training script SHA-256 + git commit, seeds, hyperparameters, and evaluation report SHA-256s, with zero drift against `manifests/artifacts.sha256`.
7. **Runtime / Training Parity:** Confirms `src/sudo_guard/schema.py` `SCHEMA_VERSION` and `SYSTEM_PROMPT` SHA-256 match `manifests/provenance.json`.
8. **Release Hygiene:** Confirms all required open-source docs and manifests exist and contain zero unresolved placeholder markers (pending-training/eval markers or dummy zero hashes).

---

## 5. Runtime Verification on Deployed Hosts

Traceability extends onto production endpoints:
- `sudo-guardd` verifies SHA-256 digests of its local ONNX, tokenizer, calibration, and GGUF files at startup and refuses to run on mismatch.
- `sudo-guard-ctl verify-log` verifies the SHA-256 hash chain of `/var/log/sudo-guard/decisions.jsonl` from genesis to head.
- `sudo-guard-ctl check-config` validates `policy.json` schema, permissions, and referenced artifact digests prior to restart.
