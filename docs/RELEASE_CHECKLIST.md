# Public Release Checklist (`sudo-guard` v1.0)

This checklist must be completed **before** pushing code to public GitHub or uploading dataset/model artifacts to Hugging Face Hub.

---

## 1. Zero-Tolerance Automated Audit Gate

Run the full release gate against the finalized local repository, v1.0 dataset splits, and exported model artifacts:

```bash
python3 scripts/audit_release.py --mode full --verbose --json-report /tmp/sudo-guard-v1-audit.json
sha256sum -c manifests/artifacts.sha256
```

**Required result:** `status=PASS`, `fails=0`, exit code `0`.

Verify all checks passed:
- [ ] Zero personal identifiers, local hostnames, non-generic `/home/<user>` paths, private emails, or secret/API-key patterns across all tracked files, dataset JSONLs, model configs/tokenizers, and binary GGUF metadata headers.
- [ ] Zero cross-split leakage (`0` overlapping commands across `train`, `calib`, `eval_standard`, and `eval_redteam`).
- [ ] Every base model, open-weight teacher, and upstream dataset in `manifests/provenance.json` uses an approved permissive SPDX license (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `CC-BY-4.0`, `CC0-1.0`), with zero excluded sources (`GTFOBins`, `InternalAllTheThings`, `Foundation-Sec`, `Qwensploit`).
- [ ] `LICENSE` (Apache-2.0) and `NOTICE` (preserving CC-BY-4.0 attribution for `Enes Deniz (AltaySec)` / DOI `10.5281/zenodo.21378693` and MIT `TellinaTool/nl2bash` `data/bash/LICENSE` evidence) are present and complete.
- [ ] Every SHA-256 digest in `manifests/artifacts.sha256` and `manifests/provenance.json` matches disk with zero drift and zero unresolved placeholder markers.
- [ ] Runtime `src/sudo_guard/schema.py` `SCHEMA_VERSION` and `SYSTEM_PROMPT` SHA-256 match `manifests/provenance.json`.
- [ ] Full automated test suite passes (`pytest -q`).

---

## 2. Clean Squashed Public Git Export (Critical!)

> **WARNING — Do NOT push the raw private development git history to a public remote.**
> Pre-v1.0 local prototype commits contain workstation-specific usernames, paths, and legacy scripts that were intentionally removed in v1.0.

Before pushing to a public repository, export the audited v1.0 working tree as a **clean, single squashed initial commit** on an orphan branch (or from a clean export directory):

```bash
# Example: build a clean public-release orphan branch from the audited v1.0 tree
git checkout --orphan public-v1.0.0
git rm -rf --cached .
git add -A
# Re-verify zero PII/secrets on the clean tree before committing
python3 scripts/audit_release.py --mode full --verbose
git commit -m "Release sudo-guard v1.0.0"

# Sanity-check that the public commit history has exactly 1 commit and zero legacy blobs
git log --oneline
git rev-list --count HEAD   # must be 1
```

Wait for explicit maintainer approval before running `git push` to any public remote.

---

## 3. Hugging Face Hub Release Bundles (Dataset & Models)

Prepare two clean staging directories (verified with `scripts/audit_release.py`) before any manual upload:

1. **Dataset repo (`sudo-guard-v1-dataset`):**
   - `README.md` (copy of `DATASET_CARD.md`)
   - `LICENSE` and `NOTICE`
   - `train_consensus_v1.jsonl`, `calib_consensus_v1.jsonl`, `eval_standard_consensus_v1.jsonl`, `eval_redteam_consensus_v1.jsonl`
   - `manifests/provenance.json` and `manifests/artifacts.sha256`
2. **Model repo (`sudo-guard-v1-models`):**
   - `README.md` (copy of `MODEL_CARD.md`)
   - `LICENSE` and `NOTICE`
   - `modernbert_sudo_guard/` (`model.onnx`, `tokenizer.json`, `tokenizer_config.json`, `config.json`, `calibration.json`)
   - System 2 GGUF quantizations (`qwen08b-sudo-guard-v1-q8_0.gguf`, `qwen08b-sudo-guard-v1-q4_k_m.gguf`, `qwen2b-sudo-guard-v1-q8_0.gguf`, `qwen2b-sudo-guard-v1-q4_k_m.gguf`)
   - `training_manifest.json`, `eval_summary_v1.json`, `eval_errors_v1.json`, `eval_report_v1.html`, `manifests/provenance.json`, `manifests/artifacts.sha256`

Wait for explicit maintainer sign-off before uploading to Hugging Face Hub.
