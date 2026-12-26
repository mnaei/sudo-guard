# Reproducibility Guide (`sudo-guard` v1.0)

This guide documents how to reproduce every artifact in `sudo-guard` v1.0 from scratch — dataset construction, open-license teacher distillation, tie-breaking, System 1 & System 2 training, calibration, export, CPU-only evaluation, and automated release auditing.

---

## 1. Prerequisites & Environment

- **OS:** Linux x86_64 (tested on Ubuntu 26.04, Debian, Fedora, Arch)
- **Python:** 3.11+ managed via [`uv`](https://docs.astral.sh/uv/)
- **Local Runtime (CPU-Only):** `onnxruntime`, `tokenizers==0.21.4`, `numpy`, and CPU-only `llama-server` from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
- **GPU Training / Distillation:** Single NVIDIA GPU (e.g., Colab T4 15 GB, L4 24 GB, or A100) for teacher labeling and student fine-tuning
- **Optional Synthetic/Tie-Break API:** `DEEPSEEK_API_KEY` environment variable (DeepSeek Open Platform TOS §4.2 explicitly permits distillation). Never hardcode or commit API keys.

### Core Runtime & Test Setup

```bash
git clone <repo-url> sudo-guard
cd sudo-guard
uv venv
uv pip install -e ".[dev]"
pytest -q
```

---

## 2. Step 1 — Build Clean v1.0 Dataset (`training/v1_data/`)

1. Review `manifests/provenance.json` and `.download/v1_data/license_audit.json` confirming every upstream dataset is strictly `Apache-2.0`, `MIT`, or `CC-BY-4.0` (zero `GPL-3.0`, zero unlicensed sources).
2. Run the v1.0 dataset construction and red-team synthesis pipeline:

   ```bash
   python3 training/v1_data/build_dataset_v1.py --out-dir .download/v1_data
   ```

3. Verify strict invariants (zero PII, schema v1 validity, zero exact/normalized cross-split overlap, template-family separation):

   ```bash
   python3 scripts/audit_release.py --mode code-only --dataset-dir .download/v1_data
   ```

---

## 3. Step 2 — Open-License 3-Teacher Distillation (`training/v1_train/`)

Distillation uses three distinct open-license / distillation-permitted teacher families (`unsloth/Qwen3.6-35B-A3B-GGUF` Apache-2.0, `unsloth/Ministral-3-14B-Instruct-2512-GGUF` Apache-2.0, and `deepseek-v4-pro` under DeepSeek Open Platform TOS §4.2; exact revisions and GGUF SHA-256s are pinned in `manifests/provenance.json`):

```bash
# Open-weight Teachers #1 & #2 via llama-server (GPU)
python3 training/v1_train/distill_teachers_v1.py \
  --input .download/v1_data/all_raw_v1.jsonl \
  --out-dir .download/v1_models/distill_work

# Teacher #3 via DeepSeek Open Platform API (TOS §4.2)
export DEEPSEEK_API_KEY="..."   # read from env or --api-key-file; never commit
python3 training/v1_data/label_deepseek_teacher.py \
  --input .download/v1_data/all_raw_v1.jsonl \
  --out .download/v1_data/teacher_deepseek_v4_pro.jsonl
```

Key deterministic settings:
- `llama-server` launched with `--kv-unified`, `--reasoning off`, `temperature=0.0`, and the exact `RESPONSE_SCHEMA` JSON grammar from `src/sudo_guard/schema.py`.
- Resumable JSONL checkpointing records per-row teacher repo, revision, GGUF SHA-256, verdict, risk, reason, and latency.

---

## 4. Step 3 — Boundary Disagreement Tie-Breaking (`training/v1_data/`)

Resolve `ALLOW` vs `WARN`/`DENY` teacher boundary disagreements via `deepseek-v4-pro` (`thinking=enabled`, `max_tokens=4096`) and materialize the four consensus splits (`train_consensus_v1.jsonl`, `calib_consensus_v1.jsonl`, `eval_standard_consensus_v1.jsonl`, `eval_redteam_consensus_v1.jsonl`):

```bash
export DEEPSEEK_API_KEY="..."   # read from env or --api-key-file; never commit
python3 training/v1_data/tiebreak_v1.py \
  --teachers .download/v1_models/distill_work/teacher_labels_3x_v1.jsonl \
  --data-dir .download/v1_data
```

---

## 5. Step 4 — Train & Export Students (`training/v1_train/`)

```bash
# Offline parity & manifest smoke tests first
./training/v1_train/reproduce.sh smoke

# Train System 1 (ModernBERT-base) + System 2 (Qwen3.5-0.8B / Qwen3.5-2B)
USE_HUB_KERNELS=NO python3 training/v1_train/train_students_v1.py \
  --data-dir .download/v1_data \
  --out-dir .download/v1_models
```

### Critical Training & Export Invariants
1. **Runtime/Training Parity:** `train_students_v1.py` imports (or mirrors bit-for-bit) `SYSTEM_PROMPT`, `canonical_payload_view()`, and `format_classifier_text()` from `src/sudo_guard/schema.py`.
2. **System 1 (`answerdotai/ModernBERT-base` → FP32 ONNX):**
   - Focal loss (`gamma=1.0`, `label_smoothing=0.01`, `dropout=0.1`) with asymmetric safety class weights `[1.0, 1.4, 1.8]` penalizing false-ALLOW on threats.
   - Temperature scaling (`T=2.765`, post-T `ECE=0.01882`) + risk-controlled thresholds (`t_allow=0.94`, `t_deny=0.97`) fitted strictly on `calib_consensus_v1.jsonl` (`N=1,000`, never on `eval_*`).
   - Exported to FP32 ONNX with `torch.onnx.export(..., dynamo=True, opset_version=18)` and `attn_implementation="eager"` (`onnxscript` required). **Do not use dynamic INT8 quantization**, which degrades ModernBERT GeGLU logits.
   - Verify ONNX vs PyTorch parity on 100 `calib` rows (`100/100` exact prediction agreement, `max_prob_diff <= 1e-3`) prior to packaging.
   - Local runtime requires `tokenizers==0.21.4` with `tok.enable_truncation(max_length=512)`.
3. **System 2 (`Qwen/Qwen3.5-0.8B` & `Qwen/Qwen3.5-2B` → SFT + Held-Out-Gated LoRA-DPO → GGUF):**
   - Set `USE_HUB_KERNELS=NO` before importing `transformers` on Turing (`sm_75`) GPUs to avoid GatedDeltaNet kernel hangs; gate `bf16` on `compute_capability >= 8` (use `fp16=True` + `adamw_8bit` on T4).
   - Stage 1 SFT with up-weighting on `117` mined System 1 train-only mistakes (`0` calib/eval leakage).
   - Stage 2 train-only LoRA-DPO candidates are gated strictly on held-out `calib_consensus_v1.jsonl` composite score (for v1.0, the gate retained the higher-composite SFT checkpoints for both `0.8B` and `2B`).
   - Converted via `llama.cpp` `convert_hf_to_gguf.py` (`f16`) and quantized via `llama-quantize` to `Q8_0` and `Q4_K_M`.
4. **Manifest Emission:** Writes `.download/v1_models/training_manifest.json` capturing exact package versions, `seed=42`, hyperparameters, dataset split SHA-256s, and exported artifact SHA-256s.

Exact seeds, hyperparameters, and package versions for the published v1.0 release are pinned in `manifests/provenance.json`.

---

## 6. Step 5 — Local CPU-Only Evaluation (`training/v1_train/eval_v1.py`)

Run evaluation strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, 0 MiB GPU VRAM) at below-normal priority:

```bash
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 training/v1_train/eval_v1.py \
  --data-dir .download/v1_data \
  --models-dir .download/v1_models
```

Outputs `eval_summary_v1.json`, `eval_errors_v1.json`, and `eval_report_v1.html` under `.download/v1_models/`.

---

## 7. Step 6 — Cryptographic Audit Gate

Verify end-to-end SHA-256 provenance, zero PII/secrets, approved licenses, GGUF metadata cleanliness, runtime prompt parity, and zero cross-split leakage:

```bash
python3 scripts/audit_release.py --mode full --verbose
sha256sum -c manifests/artifacts.sha256
```

A release is only valid when `scripts/audit_release.py --mode full` exits with code `0` (`fails=0`).
