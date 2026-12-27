# End-to-End Traceability & Cryptographic Provenance

`sudo-safeguard` is designed so that **every model weight, Conformal Risk Control calibration file, dataset split, Python dependency, evaluation metric, and runtime prompt** can be independently audited from raw open-source inputs all the way to the deployed binary artifacts on disk.

---

## 1. Provenance Graph

```mermaid
flowchart LR
    U["Upstream Open Datasets<br/>(Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0)<br/>+ Synthetic Red-Team & v1.1 Targeted Augmentation"] --> D1["Raw & Deduplicated Splits<br/>all_raw_v1.jsonl + train_v11.jsonl<br/>(zero PII, zero leakage)"]
    D1 --> T["Open-License 3-Teacher Ensemble<br/>+ Tie-Breaker (distillation-permitted TOS)"]
    T --> D2["Consensus & External Splits (SHA-256 pinned)<br/>train / train_v11 / calib / eval_standard / eval_redteam / shellrisk_20to1"]
    B1["Base Model: ModernBERT-base<br/>(Apache-2.0, pinned HF revision)"] --> M1["System 1 ONNX + Tokenizer + CRC calibration.json<br/>(SHA-256 pinned)"]
    B2["Base Model: Qwen3.5<br/>(Apache-2.0, pinned HF revision)"] --> M2["System 2 Distilled GGUF<br/>(SHA-256 pinned)"]
    D2 --> M1
    D2 --> M2
    M1 --> E["Local CPU-Only Evaluation (0 MiB GPU)<br/>v1.0 vs v1.1 + 20:1 ShellRisk-Bench<br/>(eval_summary_v11.json SHA-256 pinned)"]
    M2 --> E
    E --> P["manifests/provenance.json<br/>+ manifests/artifacts.sha256"]
    P --> G["scripts/audit_release.py<br/>(Zero-Tolerance Automated Release Gate)"]
```

---

## 2. Canonical Manifests

Two tracked manifests under `manifests/` form the root of trust for every release:

### A. `manifests/artifacts.sha256`
Standard `sha256sum`-compatible manifest covering:
- Core runtime contract (`src/sudo_safeguard/schema.py`) and release audit gate (`scripts/audit_release.py`)
- All v1.0 and v1.1 data, training, and evaluation scripts (`training/v1_data/*.py`, `training/v1_train/*.py`, `training/v1_1/*.py`)
- Audited dataset files (`all_raw_v1.jsonl`, `train_consensus_v1.jsonl`, `calib_consensus_v1.jsonl`, `eval_standard_consensus_v1.jsonl`, `eval_redteam_consensus_v1.jsonl`, `train_v11.jsonl`, external 20:1 `ShellRisk-Bench` evaluation slice, `license_audit.json`)
- Teacher labeling & tie-breaking outputs
- Exported System 1 artifacts (`model.onnx`, optional parity-verified `model.int8.onnx`, `tokenizer.json`, `tokenizer_config.json`, `config.json`, CRC `calibration.json`)
- Exported System 2 artifacts (`*.gguf` quantizations)
- Training manifests (`training_manifest.json`, `training_manifest_v11.json`) and CPU-only evaluation summaries (`eval_summary_v1.json`, `eval_summary_v11.json`, `eval_errors_*.json`, `eval_report_*.html`)

Verify all local artifacts directly with standard tooling or via the audit gate:

```bash
sha256sum -c manifests/artifacts.sha256
```

### B. `manifests/provenance.json`
Structured JSON lineage graph (`schema_version: 1`) recording:
- `project` — release version and SPDX license (`Apache-2.0`)
- `repo` — exact 40-character git commit SHA of the audited source tree
- `runtime_contract` — `payload_schema_version` (`1`), exact `system_prompt_sha256`, and System 1 tokenizer/truncation contract
- `base_models[]` — every student base model with Hugging Face repo ID, pinned commit `revision`, and approved SPDX license
- `upstream_datasets[]` — every included upstream dataset with source URL/repo, pinned revision, approved SPDX license, and row contribution
- `excluded_sources[]` — transparent audit record of candidate datasets, models, and dependencies **explicitly excluded** due to incompatible licenses (e.g., `bashlex` GPL-3.0, `GTFOBins` GPL-3.0, Llama Community License §1(b)(v), NC/SA/unlicensed sources) so reviewers can verify they contribute 0 rows, 0 labels, and 0 runtime imports
- `teacher_models[]` — every teacher model with exact Hugging Face repo, GGUF filename, revision/SHA-256, license (or documented `distillation_permitted: true` + `tos_reference` for the API teacher/tie-breaker), and output JSONL SHA-256
- `datasets.splits` — `train`, `train_v11`, `calib`, `eval_standard`, `eval_redteam`, and external benchmark split paths, exact row counts, class balances, zero-overlap verification stats, and SHA-256 digests
- `scripts` — exact repo-relative paths and SHA-256 digests of data, training, evaluation, and audit scripts
- `models` — each exported student artifact (and every `companion_artifacts` file) linked cryptographically to:
  - `base_model` (key into `base_models[]`)
  - `teacher_models[]` (keys into `teacher_models[]`)
  - `dataset_splits` (exact SHA-256s of training and calibration splits)
  - `training_script` + `training_script_sha256` + `training_git_commit`
  - `seed`, `hyperparameters`, `onnx_parity` / CRC calibration stats
  - `path` + `sha256`
  - `eval_report_sha256` (linked to `evaluation.reports`)
- `evaluation.reports` — paths, SHA-256 digests, and headline metrics of all local CPU-only evaluation outputs

---

## 3. License Compliance Policy

To ensure the entire `sudo-safeguard` release (runtime code + Python dependencies + datasets + weights) can be freely audited, redistributed, and used commercially under **Apache-2.0**, `scripts/audit_release.py` enforces an allowlist of compatible permissive SPDX licenses across **code dependencies, base models, open-weight teachers, and upstream datasets**:

- **Allowed SPDX Licenses:** `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `CC-BY-4.0`, `CC0-1.0`
- **Audited Runtime/Dev Python Dependencies (`pyproject.toml`):** `tree-sitter` (`MIT`), `tree-sitter-bash` (`MIT`), `onnxruntime` (`MIT`), `tokenizers` (`Apache-2.0`), `numpy` (`BSD-3-Clause`), `pytest` (`MIT`), `ruff` (`MIT`), `setuptools` (`MIT`).
- **Explicitly Forbidden / Excluded:** Copyleft packages (`GPL-*`, `AGPL-*`, `LGPL-*` — including `idank/bashlex`, `GTFOBins`), non-commercial (`CC-BY-NC-*`), share-alike (`CC-BY-SA-*`), model-family distillation restrictions (e.g., Llama Community License §1(b)(v) restricting non-Llama distillation), and unlicensed or `license: other` repos.

Excluded sources are documented in `manifests/provenance.json` under `excluded_sources[]` and in [NOTICE](NOTICE), and verified to have zero participation in the release.

---

## 4. Automated Release Audit Gate (`scripts/audit_release.py`)

Before any release tag, GitHub push, or Hugging Face Hub upload, run:

```bash
# Full release bundle audit (code + deps + datasets + models + CRC + checksums + provenance chain)
python3 scripts/audit_release.py --mode full --verbose

# Lightweight CI audit (when large .download/ weights & datasets are not present)
python3 scripts/audit_release.py --mode code-only --verbose
```

### Enforced Zero-Tolerance Checks
1. **Zero PII & Secrets (Tracked & Working-Tree Files):** Scans all repo files for personal usernames/hostnames (derived dynamically at runtime without hardcoding private strings in source), non-generic `/home/<user>` / `/Users/<user>` paths, private emails, private git remote domains, local workspace/secret paths, PEM private keys, JWTs, and cloud/LLM API keys.
2. **Automated `pyproject.toml` Dependency License Check (New in v1.1):** Parses `[build-system].requires`, `[project].dependencies`, and all `[project.optional-dependencies]` groups; verifies `[project].license == "Apache-2.0"`; explicitly rejects GPL/AGPL packages (including `bashlex`); and requires every dependency to appear in the audited permissive SPDX allowlist.
3. **Zero PII, Valid Schema & Zero Cross-Split Leakage (v1.0 & v1.1 Datasets):** Parses every line of every `.jsonl` file across `.download/v1_data/` and `.download/v1_1/`, verifies valid JSON, zero PII/secrets, approved `source_license`, zero excluded sources, and independently asserts **0 overlapping normalized commands** between training splits (`train_consensus_v1`, `train_v11`) and every held-out/external split (`calib`, `eval_standard`, `eval_redteam`, external 20:1 `ShellRisk-Bench`).
4. **Exported Model, GGUF Header & CRC Calibration Inspection:** Audits `config.json`, `tokenizer.json` metadata, `tokenizer_config.json`, `calibration.json`, `training_manifest*.json`, `eval_summary*.json`, and binary **GGUF v2/v3 KV metadata headers** under both `.download/v1_models/` and `.download/v1_1/` for zero PII/secret leakage, and validates **Split-Conformal Risk Control (CRC)** fields (`calibration_method`, `conformal_alpha`, `conformal_t_allow`, `conformal_t_deny`, `empirical_risk_bound`, `temperature`, `ece`) on every v1.1 `calibration.json`.
5. **License & Attribution Verification:** Validates top-level Apache-2.0 `LICENSE`, `NOTICE` (including `CC-BY-4.0` Enes Deniz / Zenodo DOI, `MIT` `data/bash/LICENSE`, and `tree-sitter` / `tree-sitter-bash` notices), and every license entry in `manifests/provenance.json`.
6. **SHA-256 Integrity:** Recomputes on-disk SHA-256 for every file in `manifests/artifacts.sha256` and verifies exact equality.
7. **Unbroken Provenance Chain:** Confirms every model weight and `companion_artifacts` entry in `manifests/provenance.json` resolves to verified base-model revisions, dataset split SHA-256s, teacher outputs, training script SHA-256 + git commit, seeds, hyperparameters, and evaluation report SHA-256s, with zero drift against `manifests/artifacts.sha256`.
8. **Runtime / Training Parity:** Confirms `src/sudo_safeguard/schema.py` `SCHEMA_VERSION` and `SYSTEM_PROMPT` SHA-256 match `manifests/provenance.json`.
9. **Release Hygiene:** Confirms all required open-source docs, hardening examples (`examples/`), `CHANGELOG.md`, `docs/HARDENING_AND_SANDBOXING.md`, and manifests exist and contain zero unresolved placeholder markers.

---

## 5. Runtime Verification on Deployed Hosts

Traceability extends onto production endpoints:
- `sudo-safeguardd` verifies SHA-256 digests of its local ONNX (`model.onnx` or configured `sys1_model_file`), tokenizer, calibration, and GGUF files at startup and refuses to run on mismatch.
- `sudo-safeguard-ctl verify-log` verifies the SHA-256 hash chain of `/var/log/sudo-safeguard/decisions.jsonl` from genesis to head.
- `sudo-safeguard-ctl check-config --verify-artifacts` validates `policy.json` schema, permissions, multi-elevator advisories, and referenced artifact digests prior to restart.
- `sudo-safeguard-ctl explain <command...>` exposes the full Stage 0 / Stage 0.5 AST decomposition, matched policy rules, and calibrated model decision trace.
