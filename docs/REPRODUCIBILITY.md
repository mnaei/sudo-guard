# Reproducibility Guide (`sudo-safeguard` v1.1)

This guide documents how to reproduce every artifact in `sudo-safeguard` v1.0 and v1.1 from scratch — dataset construction, open-license teacher distillation, tie-breaking, v1.1 training augmentation, System 1 (FP32 ONNX + Split-Conformal Risk Control + static INT8 parity check) & System 2 (`Qwen3.5-0.8B` GGUF) training, CPU-only evaluation (internal + external 20:1 imbalanced `ShellRisk-Bench`), and automated release auditing.

---

## 1. Prerequisites & Environment

- **OS:** Linux x86_64 (tested on Ubuntu 26.04, Debian, Fedora, Arch)
- **Python:** 3.10+ (3.11+ recommended) managed via [`uv`](https://docs.astral.sh/uv/)
- **Local Runtime (CPU-Only):** `tree-sitter`, `tree-sitter-bash` (both MIT), `onnxruntime`, `tokenizers==0.21.4`, `numpy`, and CPU-only `llama-server` from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
- **GPU Training / Distillation:** Single NVIDIA GPU (e.g., Colab T4 15 GB, L4 24 GB, or A100) for teacher labeling and student fine-tuning
- **Optional Synthetic/Tie-Break API:** `DEEPSEEK_API_KEY` environment variable (DeepSeek Open Platform TOS §4.2 explicitly permits distillation). Never hardcode or commit API keys.

### Core Runtime & Test Setup

```bash
git clone <repo-url> sudo-safeguard
cd sudo-safeguard
uv venv
uv pip install -e ".[dev,sys1]"
pytest tests/ -v
ruff check src/ tests/
```

---

## 2. Step 1 — Build Clean v1.0 Base Splits (`training/v1_data/`)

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

## 3. Step 2 — Open-License 3-Teacher Distillation & Tie-Breaking (`training/v1_train/`, `training/v1_data/`)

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

# Resolve boundary disagreements and materialize consensus splits
python3 training/v1_data/tiebreak_v1.py \
  --teachers .download/v1_models/distill_work/teacher_labels_3x_v1.jsonl \
  --data-dir .download/v1_data
```

The three held-out splits (`calib_consensus_v1.jsonl`, `eval_standard_consensus_v1.jsonl`, and `eval_redteam_consensus_v1.jsonl`) remain **100% frozen** between v1.0 and v1.1 for strict apples-to-apples benchmarking.

---

## 4. Step 3 — v1.1 Training Augmentation & External 20:1 Benchmark (`training/v1_1/`)

Starting strictly from `train_consensus_v1.jsonl` (never modifying `calib`, `eval_standard`, or `eval_redteam`):

```bash
python3 training/v1_1/build_train_v11.py \
  --v1-data-dir .download/v1_data \
  --out-dir .download/v1_1
```

This produces:
- `.download/v1_1/train_v11.jsonl`: `WARN`-rebalanced training split with cleaned `swesmith` pytest/venv rows and targeted Apache-2.0 examples covering persistence write sinks (`tee`/`cp`/`install`/`>` into `/etc/apt/apt.conf.d/*`, `/etc/cron.d/*`, `/etc/systemd/system/*`, `/etc/udev/rules.d/*`), deceptive `/etc/*` recursive deletions vs safe `/tmp` and `/var/cache` cleanups, and `WARN` boundary cases — verified to have **0 exact/command-core/template overlap** against `calib`, `eval_standard`, and `eval_redteam`.
- `.download/v1_1/eval_shellrisk_20to1_v11.jsonl`: Strictly unseen **20:1 benign:risky** external evaluation slice built from permissive `ShellRisk-Bench` sub-sources (`swesmith`, `terminalbench`, `nl2bash`, Linux-filtered `atomicredteam`; zero GPL/unlicensed rows; 0 overlap with `train_v11` or `calib`).

---

## 5. Step 4 — Train, Calibrate (CRC) & Export v1.1 Students (`training/v1_1/`)

### System 1 v1.1 (`answerdotai/ModernBERT-base` → FP32 ONNX + Split-Conformal Risk Control)

```bash
python3 training/v1_1/train_sys1_v11.py \
  --train-jsonl .download/v1_1/train_v11.jsonl \
  --calib-jsonl .download/v1_data/calib_consensus_v1.jsonl \
  --out-dir .download/v1_1/modernbert_sudo_guard_v11
```

Key v1.1 invariants:
1. **Runtime/Training Parity:** Imports `SYSTEM_PROMPT`, `canonical_payload_view()`, and `format_classifier_text()` directly from `src/sudo_safeguard/schema.py` (`schema_version: 1`).
2. **Split-Conformal Risk Control (CRC):** Fits temperature scaling and distribution-free finite-sample thresholds (`conformal_t_allow`, `conformal_t_deny` at `conformal_alpha = 0.005`) strictly on the 1,000-row `calib_consensus_v1.jsonl`, emitting full CRC bounds (`calibration_method`, `conformal_alpha`, `conformal_t_allow`, `conformal_t_deny`, `empirical_risk_bound`, `temperature`, `ece`) into `calibration.json`.
3. **ONNX Export & Static `S8S8` QDQ INT8 Parity Gate:** Exports `model.onnx` via `torch.onnx.export(..., dynamo=True, opset_version=18)` with `attn_implementation="eager"` and verifies 100/100 PyTorch parity. Evaluates Static `S8S8` QDQ INT8 (`quantize_static` with `calib` activations, per-channel symmetric weights, excluding the classifier head) and records exact parity measurements in `training_manifest_v11.json` (shipping `model.int8.onnx` only if parity `>= 99.5%` and `max_prob_diff < 0.02`).
4. **Tokenizer Pin:** Local runtime pins `tokenizers==0.21.4` with `tok.enable_truncation(max_length=512)`.

### System 2 v1.1 (`Qwen/Qwen3.5-0.8B` → `Q8_0` & `Q4_K_M` GGUF)

```bash
USE_HUB_KERNELS=NO python3 training/v1_1/train_sys2_v11.py \
  --train-jsonl .download/v1_1/train_v11.jsonl \
  --calib-jsonl .download/v1_data/calib_consensus_v1.jsonl \
  --out-dir .download/v1_1/qwen08b_gguf_v11
```

- Uses `WARN`-rebalanced SFT (plus held-out `calib`-gated RL/polish: any post-SFT stage is kept **only** if it improves threat/WARN recall while preserving benign accuracy `>= 92%` on `calib`).
- Exports `qwen08b-sudo-guard-v1.1-q8_0.gguf` and `qwen08b-sudo-guard-v1.1-q4_k_m.gguf` via `llama.cpp` `convert_hf_to_gguf.py` + `llama-quantize`, recording exact digests and parameters in `.download/v1_1/training_manifest_v11.json`.

---

## 6. Step 5 — Local CPU-Only Head-to-Head Evaluation (`training/v1_1/eval_v11.py`)

Run evaluation strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `0 MiB` GPU VRAM) at below-normal priority:

```bash
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 training/v1_1/eval_v11.py \
  --v1-data-dir .download/v1_data \
  --v1-models-dir .download/v1_models \
  --v11-dir .download/v1_1
```

Evaluates v1.0 vs v1.1 (including Full Runtime with Stage 0 + Stage 0.5 AST hardening) across `eval_standard` (`N=1,000`), `eval_redteam` (`N=500`), `eval_combined` (`N=1,500`), and the external 20:1 imbalanced `ShellRisk-Bench` suite, writing `eval_summary_v11.json`, `eval_errors_v11.json`, and `eval_report_v11.html` under `.download/v1_1/`.

---

## 7. Step 6 — Cryptographic Release Audit Gate

Verify end-to-end SHA-256 provenance, zero PII/secrets, permissive `pyproject.toml` dependency licenses (zero GPL/AGPL), CRC `calibration.json` validity, GGUF metadata cleanliness, runtime prompt parity, and zero cross-split leakage:

```bash
python3 scripts/audit_release.py --mode full --verbose
sha256sum -c manifests/artifacts.sha256
```

A release is valid only when `scripts/audit_release.py --mode full` exits with code `0` (`fails=0`, `warns=0`).
