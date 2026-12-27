# Public Release Checklist (`sudo-safeguard` v1.1)

This checklist must be completed **before** pushing code to public GitHub or uploading dataset/model artifacts to Hugging Face Hub.

---

## 1. Zero-Tolerance Automated Audit Gate

Run the full release gate against the finalized local repository, v1.0/v1.1 dataset splits, and exported model artifacts:

```bash
python3 scripts/audit_release.py --mode full --verbose --json-report /tmp/sudo-safeguard-v1.1-audit.json
sha256sum -c manifests/artifacts.sha256
```

**Required result:** `status=PASS`, `fails=0`, `warns=0`, exit code `0`.

Verify all checks passed:
- [ ] Zero personal identifiers, local hostnames, non-generic `/home/<user>` paths, private emails, or secret/API-key patterns across all tracked files, dataset JSONLs, model configs/tokenizers, and binary GGUF metadata headers.
- [ ] Automated `pyproject.toml` dependency license audit passes with 100% permissive SPDX packages (`tree-sitter` MIT, `tree-sitter-bash` MIT, `onnxruntime` MIT, `tokenizers` Apache-2.0, `numpy` BSD-3-Clause, `pytest` MIT, `ruff` MIT; **zero** GPL/AGPL packages such as `bashlex`).
- [ ] Zero cross-split leakage (`0` overlapping normalized commands across `train` / `train_v11`, `calib`, `eval_standard`, `eval_redteam`, and the external 20:1 `ShellRisk-Bench` evaluation slice).
- [ ] Split-Conformal Risk Control (CRC) fields in v1.1 `calibration.json` (`calibration_method`, `conformal_alpha`, `conformal_t_allow`, `conformal_t_deny`, `empirical_risk_bound`, `temperature`, `ece`) pass schema and range validation.
- [ ] Every base model, open-weight teacher, and upstream dataset in `manifests/provenance.json` uses an approved permissive SPDX license (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `CC-BY-4.0`, `CC0-1.0`), with zero excluded sources (`bashlex`, `GTFOBins`, `InternalAllTheThings`, `Foundation-Sec`, `Qwensploit`, `Grok`).
- [ ] `LICENSE` (Apache-2.0), `NOTICE` (preserving CC-BY-4.0 attribution for `Enes Deniz (AltaySec)` / DOI `10.5281/zenodo.21378693`, MIT `TellinaTool/nl2bash` `data/bash/LICENSE`, and MIT `tree-sitter` / `tree-sitter-bash`), `CHANGELOG.md`, `docs/HARDENING_AND_SANDBOXING.md`, and `examples/` (`sudoers-noexec.example`, `pam-sudo-u2f.example`, `policy.strict.json`) are present and validated.
- [ ] Every SHA-256 digest in `manifests/artifacts.sha256` and `manifests/provenance.json` (including `companion_artifacts`) matches disk with zero drift and zero unresolved placeholder markers.
- [ ] Runtime `src/sudo_safeguard/schema.py` `SCHEMA_VERSION` and `SYSTEM_PROMPT` SHA-256 match `manifests/provenance.json`.
- [ ] Full automated test suite and linter pass (`pytest tests/ -v`, `ruff check src/ tests/`, `bash -n install.sh uninstall.sh`, `visudo -cf examples/sudoers-noexec.example`).

---

## 2. Clean Squashed Public Git Export (Critical!)

> **WARNING — Do NOT push raw private development git history to a public remote.**
> Pre-v1.0 local prototype commits contained workstation-specific usernames, paths, and legacy scripts that were removed prior to open-source release.

Before pushing to a public repository, export the audited working tree as a clean public commit (or tag atop the clean public branch):

```bash
# Example: build a clean public-release orphan branch from the audited v1.1.0 tree
git checkout --orphan public-v1.1.0
git rm -rf --cached .
git add -A
# Re-verify zero PII/secrets on the clean tree before committing
python3 scripts/audit_release.py --mode full --verbose
git commit -m "Release sudo-safeguard v1.1.0"

# Sanity-check commit cleanliness
git log --oneline
```

Wait for explicit maintainer approval before running `git push` to any public remote.

---

## 3. Hugging Face Hub Release Bundles (Dataset & Models)

Prepare two clean staging directories (verified with `scripts/audit_release.py`) before any manual upload:

1. **Dataset repo (`sudo-safeguard-v1-dataset` / `v1.1.0` revision):**
   - `README.md` (copy of `DATASET_CARD.md`)
   - `LICENSE`, `NOTICE`, `CHANGELOG.md`
   - `train_consensus_v1.jsonl`, `train_v11.jsonl`, `calib_consensus_v1.jsonl`, `eval_standard_consensus_v1.jsonl`, `eval_redteam_consensus_v1.jsonl`, `eval_shellrisk_20to1_v11.jsonl`
   - `manifests/provenance.json` and `manifests/artifacts.sha256`
2. **Model repo (`sudo-safeguard-v1-models` / `v1.1.0` revision):**
   - `README.md` (copy of `MODEL_CARD.md`)
   - `LICENSE`, `NOTICE`, `CHANGELOG.md`
   - `modernbert_sudo_guard_v11/` (`model.onnx`, optional verified `model.int8.onnx`, `tokenizer.json`, `tokenizer_config.json`, `config.json`, CRC `calibration.json`)
   - System 2 GGUF quantizations (`qwen08b-sudo-guard-v1.1-q8_0.gguf`, `qwen08b-sudo-guard-v1.1-q4_k_m.gguf`, plus optional v1.0 `2B` tiers)
   - `training_manifest_v11.json`, `eval_summary_v11.json`, `eval_errors_v11.json`, `eval_report_v11.html`, `manifests/provenance.json`, `manifests/artifacts.sha256`

Wait for explicit maintainer sign-off before uploading to Hugging Face Hub.
