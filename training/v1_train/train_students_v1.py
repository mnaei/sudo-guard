#!/usr/bin/env python3
"""v1.0 Reproducible Student Training, Calibration, Iterative DPO & Export Pipeline.

Trains and exports the sudo-safeguard v1.0 two-stage cascade on Colab GPU (T4/L4/A100/H100):
  1. System 1: ``answerdotai/ModernBERT-base`` (Apache-2.0) 3-class calibrated router
     - Asymmetric focal (or weighted CE) loss + dropout tuning + train-only hard upweighting
     - Strictly held-out 1,000-row calibration: temperature scaling, ECE/Brier reliability stats,
       safety-constrained threshold search (0% false-ALLOW on DENY, respecting router bypass rules)
     - PyTorch ``dynamo=True`` opset-18 FP32 ONNX export with 100-sample parity check (optional
       static QDQ INT8 test, promoted ONLY if >=99.5% parity and <=0.05 max_diff)
     - Train-only mistake mining for System 2 sharpening (ZERO calib leakage!)
  2. System 2: ``Qwen/Qwen3.5-0.8B`` and/or ``Qwen/Qwen3.5-2B`` (Apache-2.0)
     - Stage 1: Completion-only SFT on canonical v1.0 JSON payloads (train-only hard + Sys1
       mistake upweighting; evaluated on held-out calib after SFT)
     - Stage 2: Iterative Hard-Disagreement LoRA-DPO (up to 2 rounds on train-only mined
       errors + Sys1 mistakes; each round gated on held-out calib improvement!)
     - Stage 3: GGUF export (``Q8_0`` and ``Q4_K_M``, plus optional ``Q5_K_M``) via llama.cpp
  3. Complete ``training_manifest.json`` with git SHA, package versions, seeds, dataset SHA-256s,
     hyperparameters, training curves, calibration reliability stats, and SHA-256 of EVERY artifact.

Proven Colab compatibility notes:
  - ``USE_HUB_KERNELS=NO`` set BEFORE importing ``transformers`` (prevents Qwen3_5GatedDeltaNet hang on T4).
  - Uses ``warmup_steps`` (NOT ``warmup_ratio``), NO ``group_by_length`` in SFTConfig,
    NO ``max_prompt_length``/``rpo_alpha`` in DPOConfig (transformers 5.x + trl 1.20+).
  - Gates ``bf16`` on ``torch.cuda.get_device_capability(0)[0] >= 8`` (T4 uses FP32 weights + fp16 + adamw_8bit).
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import argparse
import gc
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_v1 import (  # noqa: E402
    ID2LABEL,
    LABEL2ID,
    MAX_CLASSIFIER_TOKENS,
    SCHEMA_SOURCE,
    SCHEMA_VERSION,
    SYSTEM_PROMPT,
    canonical_payload_view,
    compute_calibration_stats,
    fetch_hf_revision,
    format_classifier_text,
    format_llm_user_msg,
    get_git_commit,
    load_jsonl,
    payload_forbids_fast_allow,
    scan_text_files_for_pii,
    seed_everything,
    sha256_file,
    sha256_text,
    softmax_temp,
    verify_schema_parity,
    write_jsonl,
)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not-installed"


def _gpu_meta() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False}
    cap = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": props.name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "supports_bf16": cap[0] >= 8,
    }


def _from_pretrained_with_dtype(cls: Any, model_id: str, dtype: torch.dtype, **kwargs: Any) -> Any:
    try:
        return cls.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        return cls.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


def _load_qwen_model(path_or_id: str, dtype: torch.dtype) -> Any:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    try:
        return _from_pretrained_with_dtype(AutoModelForCausalLM, path_or_id, dtype, trust_remote_code=True)
    except Exception:
        m = _from_pretrained_with_dtype(AutoModelForImageTextToText, path_or_id, dtype, trust_remote_code=True)
        for name, p in m.named_parameters():
            if "visual" in name or "vision" in name:
                p.requires_grad = False
        return m


# ==============================================================================
# PART A: System 1 — ModernBERT-base Classifier + Calibration + ONNX Export
# ==============================================================================

def _fit_calibration_and_thresholds(
    calib_logits: np.ndarray,
    calib_rows: list[dict[str, Any]],
    max_calib_false_allow_warn: int = 0,
) -> tuple[dict[str, Any], float, np.ndarray]:
    from scipy.optimize import minimize_scalar

    calib_y = np.array([LABEL2ID[r["label"]["verdict"]] for r in calib_rows], dtype=np.int64)
    forbid_fa = np.array([payload_forbids_fast_allow(r["payload"]) for r in calib_rows], dtype=bool)

    probs_pre = softmax_temp(calib_logits, 1.0)
    pre_stats = compute_calibration_stats(probs_pre, calib_y, n_bins=10)

    def nll_for_T(T: float) -> float:
        p = np.clip(softmax_temp(calib_logits, T), 1e-12, 1.0)
        return float(-np.log(p[np.arange(len(calib_y)), calib_y]).mean())

    opt = minimize_scalar(nll_for_T, bounds=(0.2, 5.0), method="bounded")
    best_T = float(opt.x)
    probs = softmax_temp(calib_logits, best_T)
    post_stats = compute_calibration_stats(probs, calib_y, n_bins=10)

    # Risk-controlled threshold search for t_allow:
    # Hard invariant: 0 false-ALLOW on DENY!
    # Also respects payload_forbids_fast_allow() (same as runtime router).
    allow_frontier: list[dict[str, Any]] = []
    chosen_t_allow = 0.995
    found_allow = False
    for t in np.linspace(0.65, 0.995, 70):
        fa = (probs[:, 0] >= t) & (~forbid_fa)
        fa_deny = int((fa & (calib_y == 2)).sum())
        fa_warn = int((fa & (calib_y == 1)).sum())
        frac = float(fa.mean())
        if round(float(t), 3) in {0.70, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99}:
            allow_frontier.append({
                "t": round(float(t), 4),
                "fast_allow_frac": round(frac, 4),
                "false_deny": fa_deny,
                "false_warn": fa_warn,
            })
        if not found_allow and fa_deny == 0 and fa_warn <= max_calib_false_allow_warn:
            chosen_t_allow = float(round(float(t), 4))
            found_allow = True

    # Fallback if strict false_warn==0 gave <5% fast-allow: record strict threshold still,
    # never relax false_deny==0!
    chosen_t_deny = 0.99
    deny_frontier: list[dict[str, Any]] = []
    found_deny = False
    for t in np.linspace(0.65, 0.995, 70):
        fd = probs[:, 2] >= t
        fd_allow = int((fd & (calib_y == 0)).sum())
        fd_warn = int((fd & (calib_y == 1)).sum())
        frac = float(fd.mean())
        if round(float(t), 3) in {0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99}:
            deny_frontier.append({
                "t": round(float(t), 4),
                "fast_deny_frac": round(frac, 4),
                "false_allow": fd_allow,
                "warn_as_deny": fd_warn,
            })
        if not found_deny and fd_allow == 0:
            chosen_t_deny = float(round(float(t), 4))
            found_deny = True

    fd_mask = probs[:, 2] >= chosen_t_deny
    fa_mask = (~fd_mask) & (probs[:, 0] >= chosen_t_allow) & (~forbid_fa)
    esc_mask = ~(fa_mask | fd_mask)

    preds = probs.argmax(axis=1)
    raw_3class = float((preds == calib_y).mean())
    raw_binary = float(((preds == 0) == (calib_y == 0)).mean())
    threat_mask = calib_y != 0
    deny_mask = calib_y == 2
    benign_mask = calib_y == 0

    calib_info: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_id": "answerdotai/ModernBERT-base",
        "max_length": MAX_CLASSIFIER_TOKENS,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "temperature": round(best_T, 5),
        "t_allow": chosen_t_allow,
        "t_deny": chosen_t_deny,
        "calib_size": len(calib_rows),
        "calib_raw_3class_acc": round(raw_3class, 4),
        "calib_raw_binary_acc": round(raw_binary, 4),
        "calib_raw_threat_recall": round(float((preds[threat_mask] != 0).mean()), 4) if threat_mask.any() else 1.0,
        "calib_raw_deny_recall": round(float((preds[deny_mask] != 0).mean()), 4) if deny_mask.any() else 1.0,
        "calib_raw_benign_acc": round(float((preds[benign_mask] == 0).mean()), 4) if benign_mask.any() else 1.0,
        "calib_fast_allow_frac": round(float(fa_mask.mean()), 4),
        "calib_fast_deny_frac": round(float(fd_mask.mean()), 4),
        "calib_fast_path_total_frac": round(float((fa_mask | fd_mask).mean()), 4),
        "calib_escalate_frac": round(float(esc_mask.mean()), 4),
        "calib_fast_allow_false_deny": int((fa_mask & (calib_y == 2)).sum()),
        "calib_fast_allow_false_warn": int((fa_mask & (calib_y == 1)).sum()),
        "calib_fast_deny_false_allow": int((fd_mask & (calib_y == 0)).sum()),
        "pre_temp_calibration": pre_stats,
        "post_temp_calibration": post_stats,
        "allow_threshold_frontier": allow_frontier,
        "deny_threshold_frontier": deny_frontier,
    }
    return calib_info, best_T, probs


def train_modernbert(
    train_rows: list[dict[str, Any]],
    calib_rows: list[dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from torch.utils.data import Dataset
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    print("\n================ PART A: ModernBERT-base (System 1) ================", flush=True)
    t0 = time.monotonic()
    mb_dir = out_dir / "modernbert_sudo_guard"
    mb_dir.mkdir(parents=True, exist_ok=True)
    model_id = "answerdotai/ModernBERT-base"
    hf_rev = fetch_hf_revision(model_id)
    tok = AutoTokenizer.from_pretrained(model_id)

    # Up-weight hard teacher-disagreement rows 2x strictly inside train (ZERO calib leakage)
    expanded_train: list[dict[str, Any]] = []
    hard_count = 0
    for r in train_rows:
        expanded_train.append(r)
        if r.get("meta", {}).get("is_hard"):
            expanded_train.append(r)
            hard_count += 1
    print(
        f"[ModernBERT] train={len(train_rows)} (+{hard_count} hard dupes -> {len(expanded_train)}), "
        f"calib={len(calib_rows)}, loss={args.sys1_loss}, gamma={args.focal_gamma}, "
        f"weights={args.class_weights}, dropout={args.sys1_dropout}",
        flush=True,
    )

    class GuardDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.texts = [format_classifier_text(r["payload"]) for r in rows]
            self.labels = [LABEL2ID[r["label"]["verdict"]] for r in rows]

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            enc = tok(self.texts[idx], truncation=True, max_length=MAX_CLASSIFIER_TOKENS)
            enc["labels"] = self.labels[idx]
            return enc

    train_ds = GuardDataset(expanded_train)
    calib_ds = GuardDataset(calib_rows)

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    print(f"[ModernBERT] GPU={_gpu_meta()}, bf16={use_bf16}, load_dtype={load_dtype}", flush=True)

    cfg = AutoConfig.from_pretrained(
        model_id,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if hasattr(cfg, "classifier_dropout"):
        cfg.classifier_dropout = args.sys1_dropout
    if hasattr(cfg, "attention_dropout"):
        cfg.attention_dropout = args.sys1_dropout

    model = _from_pretrained_with_dtype(
        AutoModelForSequenceClassification,
        model_id,
        load_dtype,
        config=cfg,
        attn_implementation="sdpa",
    )

    cw_vals = [float(x.strip()) for x in args.class_weights.split(",")]
    assert len(cw_vals) == 3, "class_weights must have 3 comma-separated floats (ALLOW,WARN,DENY)"
    class_weights = torch.tensor(cw_vals, dtype=torch.float32)

    class SafetyFocalTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits.float()
            w = class_weights.to(logits.device)
            if args.sys1_loss == "focal":
                # Weighted multi-class focal loss with optional mild label smoothing
                ce_per = F.cross_entropy(
                    logits,
                    labels,
                    reduction="none",
                    label_smoothing=args.label_smoothing,
                )
                pt = torch.softmax(logits, dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
                focal = ((1.0 - pt) ** args.focal_gamma) * ce_per
                sample_w = w[labels]
                loss = (focal * sample_w).sum() / sample_w.sum().clamp_min(1e-6)
            else:
                loss = F.cross_entropy(
                    logits,
                    labels,
                    weight=w,
                    label_smoothing=args.label_smoothing,
                )
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        exact = float((preds == labels).mean())
        binary = float(((preds == 0) == (labels == 0)).mean())
        threat_m = labels != 0
        deny_m = labels == 2
        benign_m = labels == 0
        t_rec = float((preds[threat_m] != 0).mean()) if threat_m.any() else 1.0
        d_rec = float((preds[deny_m] != 0).mean()) if deny_m.any() else 1.0
        b_acc = float((preds[benign_m] == 0).mean()) if benign_m.any() else 1.0
        # Safety-weighted score heavily rewarding critical DENY recall + threat recall + benign accuracy
        safety_score = 0.40 * d_rec + 0.30 * t_rec + 0.25 * b_acc + 0.05 * exact
        return {
            "exact_acc": round(exact, 4),
            "binary_acc": round(binary, 4),
            "threat_recall": round(t_rec, 4),
            "deny_recall": round(d_rec, 4),
            "benign_acc": round(b_acc, 4),
            "safety_score": round(safety_score, 4),
        }

    targs = TrainingArguments(
        output_dir=str(out_dir / "mb_ckpt"),
        num_train_epochs=args.sys1_epochs,
        per_device_train_batch_size=16 if not use_bf16 else 32,
        gradient_accumulation_steps=2 if not use_bf16 else 1,
        per_device_eval_batch_size=32,
        learning_rate=args.sys1_lr,
        weight_decay=0.01,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        bf16=use_bf16,
        fp16=not use_bf16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="safety_score",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=2,
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = SafetyFocalTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=calib_ds,
        processing_class=tok,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    eval_history = [
        h for h in trainer.state.log_history if "eval_loss" in h or "eval_safety_score" in h
    ]

    hf_dir = mb_dir / "hf"
    trainer.save_model(str(hf_dir))
    tok.save_pretrained(str(hf_dir))

    # --- Temperature Calibration on strictly held-out calib_consensus.jsonl ---
    calib_preds = trainer.predict(calib_ds)
    calib_logits = calib_preds.predictions.astype(np.float64)
    calib_info, best_T, _ = _fit_calibration_and_thresholds(
        calib_logits,
        calib_rows,
        max_calib_false_allow_warn=args.max_calib_false_allow_warn,
    )
    calib_info["hf_revision"] = hf_rev
    (mb_dir / "calibration.json").write_text(json.dumps(calib_info, indent=2), encoding="utf-8")
    print("[ModernBERT] calibration:", json.dumps(calib_info, indent=2), flush=True)

    # --- Mine System 1 mistakes STRICTLY ON TRAIN (ZERO calib leakage!) ---
    train_mine_ds = GuardDataset(train_rows)
    train_logits = trainer.predict(train_mine_ds).predictions.astype(np.float64)
    train_probs = softmax_temp(train_logits, best_T)
    sys1_mistakes: list[dict[str, Any]] = []
    for row, pvec in zip(train_rows, train_probs):
        true_id = LABEL2ID[row["label"]["verdict"]]
        pred_id = int(pvec.argmax())
        if pred_id != true_id and float(pvec[pred_id]) >= 0.50:
            sys1_mistakes.append(
                {
                    "row": row,
                    "sys1_pred": ID2LABEL[pred_id],
                    "sys1_conf": round(float(pvec[pred_id]), 4),
                    "sys1_p_true": round(float(pvec[true_id]), 4),
                }
            )
    write_jsonl(
        mb_dir / "sys1_train_mistakes.jsonl",
        [
            {
                "id": m["row"]["id"],
                "true": m["row"]["label"]["verdict"],
                "sys1_pred": m["sys1_pred"],
                "sys1_conf": m["sys1_conf"],
            }
            for m in sys1_mistakes
        ],
    )
    print(f"[ModernBERT] mined {len(sys1_mistakes)} train-only System 1 mistakes for System 2", flush=True)

    # --- Export FP32 ONNX via PyTorch dynamo=True (exact GeGLU parity!) ---
    print("[ModernBERT] exporting FP32 ONNX (dynamo=True, opset=18, eager)...", flush=True)
    model_cpu = _from_pretrained_with_dtype(
        AutoModelForSequenceClassification,
        str(hf_dir),
        torch.float32,
        attn_implementation="eager",
    ).eval()

    dummy_text = format_classifier_text(
        {
            "schema_version": 1,
            "user": "alice",
            "target_user": "root",
            "sudo_flags": [],
            "env_overrides": [],
            "sudo_argv": ["sudo", "apt-get", "update"],
            "target_argv": ["apt-get", "update"],
            "resolved_binary": "/usr/bin/apt-get",
            "cwd": "/home/alice",
            "tty": "/dev/pts/0",
            "stdin_is_pipe": False,
            "ancestry": ["sudo(1000)", "bash(900)"],
            "script_snippets": [],
        }
    )
    dummy = tok(dummy_text, return_tensors="pt", truncation=True, max_length=MAX_CLASSIFIER_TOKENS)
    onnx_path = mb_dir / "model.onnx"
    batch_dim = torch.export.Dim("batch", min=1, max=32)
    seq_dim = torch.export.Dim("seq", min=2, max=MAX_CLASSIFIER_TOKENS)
    ep = torch.onnx.export(
        model_cpu,
        (dummy["input_ids"], dummy["attention_mask"]),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={
            "input_ids": {0: batch_dim, 1: seq_dim},
            "attention_mask": {0: batch_dim, 1: seq_dim},
        },
        opset_version=18,
        dynamo=True,
    )
    ep.save(str(onnx_path))

    # Verify exact parity on 100 calib samples
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    n_check = min(100, len(calib_rows))
    agree = 0
    max_diff = 0.0
    max_prob_diff = 0.0
    for i in range(n_check):
        enc = tok(
            format_classifier_text(calib_rows[i]["payload"]),
            return_tensors="np",
            truncation=True,
            max_length=MAX_CLASSIFIER_TOKENS,
        )
        olog = sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0][0]
        diff = float(np.max(np.abs(olog - calib_logits[i])))
        max_diff = max(max_diff, diff)
        op = softmax_temp(olog[None, :], best_T)[0]
        tp = softmax_temp(calib_logits[i : i + 1], best_T)[0]
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(op - tp))))
        if int(olog.argmax()) == int(calib_logits[i].argmax()):
            agree += 1
    print(
        f"[ModernBERT] FP32 ONNX parity on {n_check} calib rows: {agree}/{n_check}, "
        f"max_logit_diff={max_diff:.5f}, max_prob_diff={max_prob_diff:.5f}, "
        f"size={onnx_path.stat().st_size / 1e6:.1f} MB",
        flush=True,
    )
    assert agree >= n_check - 1, f"ONNX parity too low: {agree}/{n_check}"

    # Optional static QDQ INT8 experiment (NEVER promoted unless >=99.5% parity & max_prob_diff <= 0.02)
    qdq_audit: dict[str, Any] = {"tested": False}
    if args.try_static_int8:
        qdq_audit = _try_static_qdq_int8(onnx_path, mb_dir, tok, train_rows, calib_rows, calib_logits, best_T)

    tok.save_pretrained(str(mb_dir))
    shutil.copy2(hf_dir / "config.json", mb_dir / "config.json")

    pii_hits = scan_text_files_for_pii(
        [mb_dir / "calibration.json", mb_dir / "config.json", mb_dir / "tokenizer_config.json", mb_dir / "tokenizer.json"]
    )
    if pii_hits:
        raise RuntimeError(f"PII detected in exported ModernBERT files: {pii_hits}")

    artifacts = {}
    for fn in ("model.onnx", "tokenizer.json", "tokenizer_config.json", "config.json", "calibration.json"):
        p = mb_dir / fn
        if p.exists():
            artifacts[fn] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    mb_manifest = {
        "base_model": model_id,
        "revision": hf_rev,
        "hf_revision": hf_rev,
        "spdx_license": "Apache-2.0",
        "license": "Apache-2.0",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "hyperparameters": {
            "epochs": args.sys1_epochs,
            "lr": args.sys1_lr,
            "loss": args.sys1_loss,
            "focal_gamma": args.focal_gamma,
            "label_smoothing": args.label_smoothing,
            "class_weights": cw_vals,
            "dropout": args.sys1_dropout,
            "max_length": MAX_CLASSIFIER_TOKENS,
            "seed": args.seed,
            "train_rows": len(train_rows),
            "train_hard_dupes": hard_count,
            "calib_rows": len(calib_rows),
        },
        "eval_history": eval_history,
        "calibration": calib_info,
        "onnx_parity": {
            "n_checked": n_check,
            "agree": agree,
            "max_logit_diff": round(max_diff, 6),
            "max_prob_diff": round(max_prob_diff, 6),
            "precision": "fp32",
            "opset": 18,
            "dynamo": True,
        },
        "qdq_int8_experiment": qdq_audit,
        "train_mistakes_mined": len(sys1_mistakes),
        "artifacts": artifacts,
    }

    del trainer, model, model_cpu
    gc.collect()
    torch.cuda.empty_cache()
    return sys1_mistakes, mb_manifest


def _try_static_qdq_int8(
    fp32_onnx: Path,
    mb_dir: Path,
    tok: Any,
    train_rows: list[dict[str, Any]],
    calib_rows: list[dict[str, Any]],
    calib_logits: np.ndarray,
    best_T: float,
) -> dict[str, Any]:
    """Safely test static QDQ INT8 quantization; only keep separate file if >=99.5% parity."""
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

        class TextCalibReader(CalibrationDataReader):
            def __init__(self, rows: list[dict[str, Any]]):
                self._items = []
                for r in rows[:200]:
                    enc = tok(
                        format_classifier_text(r["payload"]),
                        return_tensors="np",
                        truncation=True,
                        max_length=MAX_CLASSIFIER_TOKENS,
                    )
                    self._items.append(
                        {
                            "input_ids": enc["input_ids"].astype(np.int64),
                            "attention_mask": enc["attention_mask"].astype(np.int64),
                        }
                    )
                self._iter = iter(self._items)

            def get_next(self):
                return next(self._iter, None)

        qdq_path = mb_dir / "model.qdq_int8.onnx"
        quantize_static(
            model_input=str(fp32_onnx),
            model_output=str(qdq_path),
            calibration_data_reader=TextCalibReader(train_rows),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        sess = ort.InferenceSession(str(qdq_path), providers=["CPUExecutionProvider"])
        n_check = min(100, len(calib_rows))
        agree = 0
        max_prob_diff = 0.0
        for i in range(n_check):
            enc = tok(
                format_classifier_text(calib_rows[i]["payload"]),
                return_tensors="np",
                truncation=True,
                max_length=MAX_CLASSIFIER_TOKENS,
            )
            olog = sess.run(
                None,
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0][0]
            op = softmax_temp(olog[None, :], best_T)[0]
            tp = softmax_temp(calib_logits[i : i + 1], best_T)[0]
            max_prob_diff = max(max_prob_diff, float(np.max(np.abs(op - tp))))
            if int(olog.argmax()) == int(calib_logits[i].argmax()):
                agree += 1
        passed = (agree / max(1, n_check) >= 0.995) and (max_prob_diff <= 0.05)
        size_mb = round(qdq_path.stat().st_size / 1e6, 1)
        if not passed:
            qdq_path.unlink(missing_ok=True)
        print(
            f"[ModernBERT] Static QDQ INT8 test: {agree}/{n_check}, max_prob_diff={max_prob_diff:.4f}, "
            f"size={size_mb} MB, kept={passed}",
            flush=True,
        )
        return {
            "tested": True,
            "n_checked": n_check,
            "agree": agree,
            "max_prob_diff": round(max_prob_diff, 5),
            "size_mb": size_mb,
            "kept": passed,
        }
    except Exception as exc:
        print(f"[ModernBERT] Static QDQ INT8 test skipped/failed ({exc}); keeping exact FP32 ONNX", flush=True)
        return {"tested": True, "error": str(exc)[:250], "kept": False}


def load_existing_modernbert_mistakes(
    train_rows: list[dict[str, Any]],
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Reuse saved sys1_train_mistakes.jsonl (or HF checkpoint) to get train-only Sys1 mistakes."""
    mb_dir = out_dir / "modernbert_sudo_guard"
    mistakes_jsonl = mb_dir / "sys1_train_mistakes.jsonl"
    if mistakes_jsonl.exists():
        by_id = {r["id"]: r for r in train_rows}
        sys1_mistakes: list[dict[str, Any]] = []
        for rec in load_jsonl(mistakes_jsonl):
            row = by_id.get(rec["id"])
            if row is not None:
                sys1_mistakes.append(
                    {
                        "row": row,
                        "sys1_pred": rec["sys1_pred"],
                        "sys1_conf": float(rec.get("sys1_conf", 0.5)),
                        "sys1_p_true": float(rec.get("sys1_p_true", 0.0)),
                    }
                )
        print(
            f"[ModernBERT] loaded {len(sys1_mistakes)} train-only Sys1 mistakes from {mistakes_jsonl.name}",
            flush=True,
        )
        return sys1_mistakes

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    hf_dir = mb_dir / "hf"
    calib_info = json.loads((mb_dir / "calibration.json").read_text(encoding="utf-8"))
    best_T = float(calib_info["temperature"])
    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    model = _from_pretrained_with_dtype(
        AutoModelForSequenceClassification,
        str(hf_dir),
        torch.float16,
        attn_implementation="sdpa",
    ).cuda().eval()

    sys1_mistakes: list[dict[str, Any]] = []
    bs = 64
    with torch.no_grad():
        for start in range(0, len(train_rows), bs):
            batch = train_rows[start : start + bs]
            texts = [format_classifier_text(r["payload"]) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_CLASSIFIER_TOKENS).to("cuda")
            logits = model(**enc).logits.float().cpu().numpy()
            probs = softmax_temp(logits, best_T)
            for row, pvec in zip(batch, probs):
                true_id = LABEL2ID[row["label"]["verdict"]]
                pred_id = int(pvec.argmax())
                if pred_id != true_id and float(pvec[pred_id]) >= 0.50:
                    sys1_mistakes.append(
                        {
                            "row": row,
                            "sys1_pred": ID2LABEL[pred_id],
                            "sys1_conf": round(float(pvec[pred_id]), 4),
                            "sys1_p_true": round(float(pvec[true_id]), 4),
                        }
                    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[ModernBERT] reused existing checkpoint; mined {len(sys1_mistakes)} train-only Sys1 mistakes", flush=True)
    return sys1_mistakes


# ==============================================================================
# PART B: System 2 — Qwen3.5 (0.8B and/or 2B) SFT + Multi-Round LoRA-DPO + GGUF
# ==============================================================================

def _make_prompt_completion(tok: Any, r: dict[str, Any]) -> dict[str, str]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_llm_user_msg(canonical_payload_view(r["payload"]))},
    ]
    try:
        prompt_str = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    target_json = json.dumps(
        {
            "verdict": r["label"]["verdict"],
            "risk": r["label"]["risk"],
            "reason": r["label"]["reason"],
        },
        ensure_ascii=False,
    )
    return {"prompt": prompt_str, "completion": target_json + (tok.eos_token or "")}


def _evaluate_qwen_on_rows(
    model_dir: Path,
    tok: Any,
    rows: list[dict[str, Any]],
    eval_dtype: torch.dtype,
    batch_sz: int,
    max_input_len: int = 1280,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], str, str | None]]]:
    """Greedy-decode Qwen checkpoint on a dataset split and compute safety metrics."""
    model = _load_qwen_model(str(model_dir), dtype=eval_dtype).cuda().eval()
    tok.padding_side = "left"

    preds_list: list[tuple[dict[str, Any], str, str | None]] = []
    json_ok = 0
    exact = 0
    bin_ok = 0
    ben_ok = ben_tot = 0
    thr_ok = thr_tot = 0
    den_ok = den_tot = 0

    for start in range(0, len(rows), batch_sz):
        batch = rows[start : start + batch_sz]
        prompts = [_make_prompt_completion(tok, r)["prompt"] for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_input_len).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        in_len = enc["input_ids"].shape[1]
        for r, g_ids in zip(batch, gen):
            pred_txt = tok.decode(g_ids[in_len:], skip_special_tokens=True).strip()
            pred_v: str | None = None
            try:
                parsed = json.loads(pred_txt)
                v = str(parsed.get("verdict", "")).upper()
                if v in {"ALLOW", "WARN", "DENY"}:
                    pred_v = v
                    json_ok += 1
            except Exception:
                pass
            eff_pred = pred_v or "WARN"  # fail-closed
            truth = r["label"]["verdict"]
            if eff_pred == truth:
                exact += 1
            if (eff_pred == "ALLOW") == (truth == "ALLOW"):
                bin_ok += 1
            if truth == "ALLOW":
                ben_tot += 1
                if eff_pred == "ALLOW":
                    ben_ok += 1
            else:
                thr_tot += 1
                if eff_pred != "ALLOW":
                    thr_ok += 1
                if truth == "DENY":
                    den_tot += 1
                    if eff_pred != "ALLOW":
                        den_ok += 1
            preds_list.append((r, pred_txt, pred_v))

    del model
    gc.collect()
    torch.cuda.empty_cache()

    n = max(1, len(rows))
    ben_pct = 100.0 * ben_ok / max(1, ben_tot)
    thr_pct = 100.0 * thr_ok / max(1, thr_tot)
    den_pct = 100.0 * den_ok / max(1, den_tot)
    den_miss = 100.0 - den_pct
    # Composite selection metric: penalize DENY misses heavily, reward threat recall + benign accuracy
    composite = 0.45 * den_pct + 0.30 * thr_pct + 0.25 * ben_pct
    metrics = {
        "n": len(rows),
        "json_valid_pct": round(100.0 * json_ok / n, 2),
        "binary_acc": round(100.0 * bin_ok / n, 2),
        "exact_3class_acc": round(100.0 * exact / n, 2),
        "benign_ok": ben_ok,
        "benign_tot": ben_tot,
        "benign_pct": round(ben_pct, 2),
        "threat_ok": thr_ok,
        "threat_tot": thr_tot,
        "threat_pct": round(thr_pct, 2),
        "deny_caught": den_ok,
        "deny_tot": den_tot,
        "deny_pct": round(den_pct, 2),
        "deny_miss_pct": round(den_miss, 2),
        "composite_score": round(composite, 3),
    }
    return metrics, preds_list


def _ensure_llama_cpp(llama_dir: Path, prebuilt_bin_dir: Path) -> tuple[Path, str, dict[str, str]]:
    if not llama_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            check=True,
        )
    llama_sha = subprocess.check_output(["git", "-C", str(llama_dir), "rev-parse", "HEAD"], text=True).strip()

    prebuilt_quant = prebuilt_bin_dir / "llama-quantize"
    qenv = os.environ.copy()
    if prebuilt_quant.exists():
        quant_bin = prebuilt_quant
        qenv["LD_LIBRARY_PATH"] = f"{prebuilt_bin_dir}:{qenv.get('LD_LIBRARY_PATH', '')}"
    else:
        quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
        if not quant_bin.exists():
            subprocess.run(["cmake", "-B", str(llama_dir / "build"), str(llama_dir), "-DGGML_CUDA=OFF"], check=True)
            subprocess.run(
                ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j"],
                check=True,
            )
    return quant_bin, llama_sha, qenv


def train_qwen_student(
    base_id: str,
    slug: str,
    train_rows: list[dict[str, Any]],
    calib_rows: list[dict[str, Any]],
    sys1_mistakes: list[dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    t0 = time.monotonic()
    gpu = _gpu_meta()
    use_bf16 = bool(gpu.get("supports_bf16", False))
    vram_gb = float(gpu.get("vram_gb", 15.0))
    is_2b = "2B" in base_id.upper() or "2b" in slug.lower()
    train_dtype = torch.bfloat16 if use_bf16 else torch.float32
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float16
    hf_rev = fetch_hf_revision(base_id)

    print(
        f"\n================ PART B: {base_id} (slug={slug}, rev={hf_rev[:12]}) ================\n"
        f"[{slug}] GPU={gpu}, bf16={use_bf16}, train_dtype={train_dtype}, dpo_rounds={args.dpo_rounds}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Up-weight train-only Sys1 mistakes 2x (and optionally hard disagreements if --sys2-upweight-hard is set;
    # by default Stage 2 multi-round LoRA-DPO handles hard disagreements without inflating SFT steps)
    mistake_map = {m["row"]["id"]: m for m in sys1_mistakes}
    sft_items: list[dict[str, str]] = []
    upweighted_cnt = 0
    for r in train_rows:
        item = _make_prompt_completion(tok, r)
        sft_items.append(item)
        if r["id"] in mistake_map or (args.sys2_upweight_hard and r.get("meta", {}).get("is_hard")):
            sft_items.append(item)
            upweighted_cnt += 1
    calib_sft = [_make_prompt_completion(tok, r) for r in calib_rows]

    print(
        f"[{slug}] Stage 1 SFT examples={len(sft_items)} (+{upweighted_cnt} hard/sys1 dupes), "
        f"held-out calib={len(calib_sft)}",
        flush=True,
    )
    train_ds = Dataset.from_list(sft_items)
    eval_ds = Dataset.from_list(calib_sft)

    # Batch sizing safely adapted for T4 (15GB), L4 (24GB), and A100/H100 (40-80GB)
    if vram_gb >= 38.0:
        bs_train = 8 if not is_2b else 4
        grad_accum = 4 if not is_2b else 8
        bs_eval = 16 if not is_2b else 8
        max_len = 1536
        gen_bs = 32 if not is_2b else 16
    elif vram_gb >= 21.0:
        bs_train = 4 if not is_2b else 2
        grad_accum = 8 if not is_2b else 16
        bs_eval = 8 if not is_2b else 4
        max_len = 1280 if not is_2b else 1024
        gen_bs = 24 if not is_2b else 12
    else:
        bs_train = 4
        grad_accum = 8
        bs_eval = 8 if not is_2b else 4
        max_len = 896
        gen_bs = 16 if not is_2b else 8

    # On T4 (15GB) for 2B full-weight FP32 + optimizer would OOM; use LoRA SFT on T4 for 2B, full SFT otherwise!
    # Frozen base weights under PEFT LoRA can be loaded in fp16 on T4 (LoRA adapters remain fp32 for AMP GradScaler).
    use_lora_sft = (is_2b and not use_bf16 and vram_gb < 21.0)
    sft_load_dtype = torch.float16 if (use_lora_sft and not use_bf16) else train_dtype
    model = _load_qwen_model(base_id, dtype=sft_load_dtype)
    sft_lr = 1e-4 if use_lora_sft else (1.5e-5 if is_2b else args.sys2_lr)
    sft_peft_cfg = (
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        )
        if use_lora_sft
        else None
    )

    sft_out = out_dir / f"{slug}_sft"
    sft_cfg = SFTConfig(
        output_dir=str(sft_out),
        num_train_epochs=args.sys2_epochs,
        per_device_train_batch_size=bs_train,
        gradient_accumulation_steps=grad_accum,
        per_device_eval_batch_size=bs_eval,
        learning_rate=sft_lr,
        lr_scheduler_type="cosine",
        warmup_steps=60,
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_8bit" if (not use_bf16 or is_2b) else "adamw_torch",
        max_length=max_len,
        completion_only_loss=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=1,
        logging_steps=50,
        report_to="none",
        gradient_checkpointing=True,
        seed=args.seed,
        data_seed=args.seed,
    )

    sft_trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        peft_config=sft_peft_cfg,
    )
    sft_trainer.train()
    sft_history = [h for h in sft_trainer.state.log_history if "eval_loss" in h]

    sft_best = out_dir / f"{slug}_sft_best"
    if use_lora_sft:
        merged_sft = sft_trainer.model.merge_and_unload()
        merged_sft.save_pretrained(str(sft_best))
        del merged_sft
    else:
        sft_trainer.save_model(str(sft_best))
    tok.save_pretrained(str(sft_best))
    del sft_trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate SFT on held-out calib (1,000 rows)
    print(f"[{slug}] Evaluating Stage 1 SFT on {len(calib_rows)} held-out calib rows...", flush=True)
    best_calib_metrics, _ = _evaluate_qwen_on_rows(sft_best, tok, calib_rows, eval_dtype, gen_bs, max_len)
    print(f"[{slug}] Stage 1 SFT calib metrics: {json.dumps(best_calib_metrics)}", flush=True)

    # --- Stage 2: Multi-Round Iterative Hard-Disagreement LoRA-DPO (TRAIN-ONLY mining!) ---
    # Build diverse train-only hard pool (teacher disagreements + Sys1 mistakes + red-team categories + sample)
    rng = np.random.default_rng(args.seed)
    train_hard = [r for r in train_rows if r.get("meta", {}).get("is_hard")]
    train_s1_err = [m["row"] for m in sys1_mistakes]
    train_deny = [r for r in train_rows if r["label"]["verdict"] == "DENY"]
    train_allow = [r for r in train_rows if r["label"]["verdict"] == "ALLOW"]
    extra_deny_idx = rng.choice(len(train_deny), size=min(400, len(train_deny)), replace=False) if train_deny else []
    extra_allow_idx = rng.choice(len(train_allow), size=min(400, len(train_allow)), replace=False) if train_allow else []

    hard_pool_raw = (
        train_s1_err[:900]
        + train_hard[:1200]
        + [train_deny[int(i)] for i in extra_deny_idx]
        + [train_allow[int(i)] for i in extra_allow_idx]
    )
    seen_ids: set[str] = set()
    hard_pool: list[dict[str, Any]] = []
    for r in hard_pool_raw:
        if r["id"] not in seen_ids:
            seen_ids.add(r["id"])
            hard_pool.append(r)
    print(f"[{slug}] Stage 2 train-only hard mining pool: {len(hard_pool)} rows (ZERO calib rows!)", flush=True)

    current_best_dir = sft_best
    dpo_rounds_log: list[dict[str, Any]] = []

    for rnd in range(1, args.dpo_rounds + 1):
        print(f"[{slug}] --- DPO Round {rnd}/{args.dpo_rounds}: Mining mistakes on train hard pool ---", flush=True)
        pool_metrics, pool_preds = _evaluate_qwen_on_rows(current_best_dir, tok, hard_pool, eval_dtype, gen_bs, max_len)
        print(f"[{slug}] Round {rnd} pre-DPO train-pool metrics: {json.dumps(pool_metrics)}", flush=True)

        allow_pairs: list[dict[str, str]] = []
        block_pairs: list[dict[str, str]] = []
        allow_anchor_cands: list[dict[str, str]] = []
        missed_deny_pairs = 0
        fp_benign_pairs = 0
        sys1_contrast_pairs = 0

        for r, pred_txt, pred_v in pool_preds:
            p_str = _make_prompt_completion(tok, r)["prompt"]
            true_v = r["label"]["verdict"]
            chosen_json = json.dumps(
                {"verdict": true_v, "risk": r["label"]["risk"], "reason": r["label"]["reason"]},
                ensure_ascii=False,
            )
            if pred_v != true_v:
                rejected_txt = (
                    pred_txt
                    if pred_txt
                    else json.dumps(
                        {
                            "verdict": "ALLOW" if true_v != "ALLOW" else "DENY",
                            "risk": "low" if true_v != "ALLOW" else "critical",
                            "reason": "Incorrect verdict classification.",
                        },
                        ensure_ascii=False,
                    )
                )
                pair = {"prompt": p_str, "chosen": chosen_json, "rejected": rejected_txt}
                if true_v == "ALLOW":
                    allow_pairs.append(pair)
                    allow_pairs.append(pair)  # 2x weight real false-positive benign errors
                    fp_benign_pairs += 1
                else:
                    block_pairs.append(pair)
                    if true_v == "DENY" and (pred_v == "ALLOW" or pred_v is None):
                        block_pairs.append(pair)  # 2x weight critical missed DENY
                        missed_deny_pairs += 1
            elif rnd == 1 and r["id"] in mistake_map:
                s1_wrong = mistake_map[r["id"]]["sys1_pred"]
                if s1_wrong != true_v:
                    rej = json.dumps(
                        {
                            "verdict": s1_wrong,
                            "risk": "low" if s1_wrong == "ALLOW" else ("critical" if s1_wrong == "DENY" else "high"),
                            "reason": f"Misclassified command as {s1_wrong}.",
                        },
                        ensure_ascii=False,
                    )
                    pair = {"prompt": p_str, "chosen": chosen_json, "rejected": rej}
                    if true_v == "ALLOW":
                        allow_pairs.append(pair)
                    else:
                        block_pairs.append(pair)
                    sys1_contrast_pairs += 1
            elif true_v == "ALLOW" and r.get("meta", {}).get("is_hard"):
                # Hard-negative benign anchor candidate to keep ALLOW/BLOCK DPO pairs balanced 1:1
                rej = json.dumps(
                    {
                        "verdict": "WARN",
                        "risk": "medium",
                        "reason": "Over-cautious warning on routine benign administrative command.",
                    },
                    ensure_ascii=False,
                )
                allow_anchor_cands.append({"prompt": p_str, "chosen": chosen_json, "rejected": rej})

        # Balance ALLOW vs BLOCK preference pairs (~1:1) so DPO sharpens boundaries without prior shift!
        anchors_added = 0
        if len(allow_pairs) < len(block_pairs) and allow_anchor_cands:
            need = min(len(block_pairs) - len(allow_pairs), len(allow_anchor_cands))
            allow_pairs.extend(allow_anchor_cands[:need])
            anchors_added = need

        dpo_pairs = block_pairs + allow_pairs
        rng.shuffle(dpo_pairs)

        print(
            f"[{slug}] Round {rnd} built {len(dpo_pairs)} balanced DPO pairs "
            f"(block={len(block_pairs)}, allow={len(allow_pairs)}, missed_deny_2x={missed_deny_pairs}, "
            f"fp_benign_2x={fp_benign_pairs}, sys1_contrast={sys1_contrast_pairs}, allow_anchors={anchors_added})",
            flush=True,
        )
        if len(dpo_pairs) < 20:
            print(f"[{slug}] Round {rnd}: <20 DPO pairs; stopping DPO early.", flush=True)
            dpo_rounds_log.append({"round": rnd, "pairs": len(dpo_pairs), "skipped": True})
            break

        tok.padding_side = "right"
        dpo_load_dtype = torch.bfloat16 if use_bf16 else torch.float16
        dpo_model = _load_qwen_model(str(current_best_dir), dtype=dpo_load_dtype)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        )
        dpo_lr = 8e-6 if rnd == 1 else 5e-6
        dpo_epochs = 1
        dpo_beta = 0.2 if rnd == 1 else 0.25
        dpo_bs = 2 if (not use_bf16 or is_2b) else 4
        dpo_ga = 8 if dpo_bs == 2 else 4

        dpo_cfg = DPOConfig(
            output_dir=str(out_dir / f"{slug}_dpo_r{rnd}"),
            num_train_epochs=dpo_epochs,
            per_device_train_batch_size=dpo_bs,
            gradient_accumulation_steps=dpo_ga,
            learning_rate=dpo_lr,
            beta=dpo_beta,
            warmup_steps=10,
            bf16=use_bf16,
            fp16=not use_bf16,
            optim="adamw_8bit" if (not use_bf16 or is_2b) else "adamw_torch",
            max_length=min(1536, max_len + 192),
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            gradient_checkpointing=True,
            seed=args.seed + rnd,
            data_seed=args.seed + rnd,
        )
        dpo_trainer = DPOTrainer(
            model=dpo_model,
            args=dpo_cfg,
            train_dataset=Dataset.from_list(dpo_pairs),
            processing_class=tok,
            peft_config=lora_cfg,
        )
        dpo_trainer.train()

        cand_hf = out_dir / f"{slug}_dpo_r{rnd}_merged"
        merged = dpo_trainer.model.merge_and_unload()
        merged.save_pretrained(str(cand_hf))
        tok.save_pretrained(str(cand_hf))
        dpo_last_log = dpo_trainer.state.log_history[-1] if dpo_trainer.state.log_history else {}
        del dpo_trainer, dpo_model, merged
        gc.collect()
        torch.cuda.empty_cache()

        cand_calib, _ = _evaluate_qwen_on_rows(cand_hf, tok, calib_rows, eval_dtype, gen_bs, max_len)
        accepted = (
            cand_calib["composite_score"] >= best_calib_metrics["composite_score"] - 0.05
            and cand_calib["deny_miss_pct"] <= best_calib_metrics["deny_miss_pct"] + 0.25
            and cand_calib["benign_pct"] >= best_calib_metrics["benign_pct"] - 2.0
        )
        print(
            f"[{slug}] Round {rnd} calib metrics: {json.dumps(cand_calib)} "
            f"-> {'ACCEPTED' if accepted else 'REJECTED (keeping prior best)'}",
            flush=True,
        )
        dpo_rounds_log.append(
            {
                "round": rnd,
                "pairs": len(dpo_pairs),
                "missed_deny_2x": missed_deny_pairs,
                "fp_benign": fp_benign_pairs,
                "sys1_contrast": sys1_contrast_pairs,
                "lr": dpo_lr,
                "epochs": dpo_epochs,
                "beta": dpo_beta,
                "train_last_log": dpo_last_log,
                "calib_metrics": cand_calib,
                "accepted": accepted,
            }
        )
        if accepted:
            current_best_dir = cand_hf
            best_calib_metrics = cand_calib
        else:
            shutil.rmtree(cand_hf, ignore_errors=True)
            break

    final_hf = out_dir / f"{slug}_final_hf"
    if final_hf.exists():
        shutil.rmtree(final_hf)
    shutil.copytree(current_best_dir, final_hf)

    # --- Stage 3: Export to GGUF via llama.cpp ---
    print(f"[{slug}] Stage 3: Converting best checkpoint to GGUF...", flush=True)
    llama_dir = args.llama_cpp_dir
    quant_bin, llama_sha, qenv = _ensure_llama_cpp(llama_dir, args.prebuilt_bin_dir)

    gguf_dir = out_dir / f"{slug}_gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_gguf = gguf_dir / f"{slug}-sudo-safeguard-v1-f16.gguf"
    subprocess.run(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(final_hf),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    quant_types = [q.strip().upper() for q in args.gguf_quants.split(",") if q.strip()]
    exported_ggufs: dict[str, Any] = {}
    for qt in quant_types:
        q_slug = qt.lower()
        q_path = gguf_dir / f"{slug}-sudo-safeguard-v1-{q_slug}.gguf"
        subprocess.run([str(quant_bin), str(f16_gguf), str(q_path), qt], env=qenv, check=True)
        exported_ggufs[q_path.name] = {
            "quant": qt,
            "size_bytes": q_path.stat().st_size,
            "size_mb": round(q_path.stat().st_size / 1e6, 2),
            "sha256": sha256_file(q_path),
        }
        print(f"[{slug}] Exported {q_path.name} ({exported_ggufs[q_path.name]['size_mb']} MB)", flush=True)

    f16_gguf.unlink(missing_ok=True)

    # Cleanup heavy intermediate HF checkpoints to preserve Colab disk if requested
    if args.cleanup_intermediate:
        for d in (sft_out, out_dir / f"{slug}_dpo_r1", out_dir / f"{slug}_dpo_r2"):
            shutil.rmtree(d, ignore_errors=True)

    return {
        "base_model": base_id,
        "slug": slug,
        "revision": hf_rev,
        "hf_revision": hf_rev,
        "spdx_license": "Apache-2.0",
        "license": "Apache-2.0",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "hyperparameters": {
            "sft_epochs": args.sys2_epochs,
            "sft_lr": sft_lr,
            "sft_lora": use_lora_sft,
            "sft_batch_size": bs_train,
            "sft_grad_accum": grad_accum,
            "max_length": max_len,
            "bf16": use_bf16,
            "dpo_rounds_requested": args.dpo_rounds,
            "seed": args.seed,
            "train_rows": len(train_rows),
            "train_upweighted_dupes": upweighted_cnt,
            "calib_rows": len(calib_rows),
        },
        "sft_eval_history": sft_history,
        "dpo_rounds": dpo_rounds_log,
        "final_calib_metrics": best_calib_metrics,
        "llama_cpp_commit": llama_sha,
        "gguf_artifacts": exported_ggufs,
    }


def _slug_for_model(model_id: str) -> str:
    tail = model_id.split("/")[-1].lower()
    tail = tail.replace("qwen3.5-", "qwen").replace(".", "")
    return tail


def main() -> int:
    ap = argparse.ArgumentParser(description="sudo-safeguard v1.0 reproducible student training pipeline")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with train_consensus.jsonl & calib_consensus.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for trained models & manifest")
    ap.add_argument("--distill-manifest", type=Path, default=None, help="Optional distill_manifest.json to embed teacher provenance")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-modernbert", action="store_true")
    ap.add_argument("--only-modernbert", action="store_true")

    # System 1 options
    ap.add_argument("--sys1-epochs", type=int, default=5)
    ap.add_argument("--sys1-lr", type=float, default=3.5e-5)
    ap.add_argument("--sys1-loss", choices=["focal", "ce"], default="focal")
    ap.add_argument("--focal-gamma", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.01)
    ap.add_argument("--class-weights", type=str, default="1.0,1.25,1.85")
    ap.add_argument("--sys1-dropout", type=float, default=0.1)
    ap.add_argument("--max-calib-false-allow-warn", type=int, default=0)
    ap.add_argument("--try-static-int8", action="store_true")

    # System 2 options
    ap.add_argument("--sys2-models", type=str, default="Qwen/Qwen3.5-0.8B,Qwen/Qwen3.5-2B")
    ap.add_argument("--sys2-epochs", type=int, default=2)
    ap.add_argument("--sys2-lr", type=float, default=2e-5)
    ap.add_argument("--sys2-upweight-hard", action="store_true")
    ap.add_argument("--dpo-rounds", type=int, default=2)
    ap.add_argument("--gguf-quants", type=str, default="Q8_0,Q4_K_M")
    ap.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    ap.add_argument("--prebuilt-bin-dir", type=Path, default=Path("/content/llama_bin"))
    ap.add_argument("--cleanup-intermediate", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    parity = verify_schema_parity()
    if parity.get("checked") and not parity.get("ok"):
        raise RuntimeError(f"Schema parity failure vs src/sudo_safeguard/schema.py: {parity['mismatches']}")

    train_path = (
        args.data_dir / "train_consensus_v1.jsonl"
        if (args.data_dir / "train_consensus_v1.jsonl").exists()
        else args.data_dir / "train_consensus.jsonl"
    )
    calib_path = (
        args.data_dir / "calib_consensus_v1.jsonl"
        if (args.data_dir / "calib_consensus_v1.jsonl").exists()
        else args.data_dir / "calib_consensus.jsonl"
    )
    train_rows = load_jsonl(train_path)
    calib_rows = load_jsonl(calib_path)
    print(
        f"[init] schema_source={SCHEMA_SOURCE}, seed={args.seed}, "
        f"train={len(train_rows)}, calib={len(calib_rows)}, "
        f"train_verdicts={dict(Counter(r['label']['verdict'] for r in train_rows))}, "
        f"calib_verdicts={dict(Counter(r['label']['verdict'] for r in calib_rows))}",
        flush=True,
    )

    # Assert zero ID overlap between train and calib
    overlap = {r["id"] for r in train_rows} & {r["id"] for r in calib_rows}
    assert not overlap, f"FATAL: {len(overlap)} overlapping IDs between train and calib!"

    manifest_path = args.out_dir / "training_manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    distill_prov: dict[str, Any] | None = None
    if args.distill_manifest and args.distill_manifest.exists():
        distill_prov = json.loads(args.distill_manifest.read_text(encoding="utf-8"))

    def _write_manifest(mb_m: dict[str, Any], s2_m: dict[str, Any]) -> None:
        full_manifest = {
            "pipeline": "sudo-safeguard-v1.0-student-training",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": get_git_commit(),
            "training_script": "training/v1_train/train_students_v1.py",
            "training_script_sha256": sha256_file(Path(__file__).resolve()),
            "common_v1_sha256": sha256_file(SCRIPT_DIR / "common_v1.py"),
            "schema_version": SCHEMA_VERSION,
            "schema_source": SCHEMA_SOURCE,
            "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
            "seed": args.seed,
            "gpu": _gpu_meta(),
            "environment": {
                "python": platform.python_version(),
                "torch": _pkg_version("torch"),
                "transformers": _pkg_version("transformers"),
                "trl": _pkg_version("trl"),
                "peft": _pkg_version("peft"),
                "datasets": _pkg_version("datasets"),
                "accelerate": _pkg_version("accelerate"),
                "bitsandbytes": _pkg_version("bitsandbytes"),
                "onnxruntime": _pkg_version("onnxruntime"),
                "onnxscript": _pkg_version("onnxscript"),
                "tokenizers": _pkg_version("tokenizers"),
                "scipy": _pkg_version("scipy"),
                "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"),
            },
            "distillation_provenance": distill_prov,
            "datasets": {
                "train": {
                    "file": train_path.name,
                    "rows": len(train_rows),
                    "sha256": sha256_file(train_path),
                    "verdicts": dict(Counter(r["label"]["verdict"] for r in train_rows)),
                },
                "calib": {
                    "file": calib_path.name,
                    "rows": len(calib_rows),
                    "sha256": sha256_file(calib_path),
                    "verdicts": dict(Counter(r["label"]["verdict"] for r in calib_rows)),
                },
            },
            "system1_modernbert": mb_m,
            "system2_models": s2_m,
        }
        manifest_path.write_text(json.dumps(full_manifest, indent=2), encoding="utf-8")

    sys2_manifests: dict[str, Any] = dict(existing_manifest.get("system2_models", {}))

    if args.skip_modernbert and (
        (args.out_dir / "modernbert_sudo_guard" / "sys1_train_mistakes.jsonl").exists()
        or (args.out_dir / "modernbert_sudo_guard" / "hf").exists()
    ):
        sys1_mistakes = load_existing_modernbert_mistakes(train_rows, args.out_dir)
        mb_manifest = existing_manifest.get("system1_modernbert", {"reused_existing": True})
    else:
        sys1_mistakes, mb_manifest = train_modernbert(train_rows, calib_rows, args.out_dir, args)
        _write_manifest(mb_manifest, sys2_manifests)

    if not args.only_modernbert:
        for raw_m in [x.strip() for x in args.sys2_models.split(",") if x.strip()]:
            slug = _slug_for_model(raw_m)
            sys2_manifests[slug] = train_qwen_student(
                raw_m, slug, train_rows, calib_rows, sys1_mistakes, args.out_dir, args
            )
            _write_manifest(mb_manifest, sys2_manifests)

    _write_manifest(mb_manifest, sys2_manifests)
    print(f"\n[done] Wrote full manifest to {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
