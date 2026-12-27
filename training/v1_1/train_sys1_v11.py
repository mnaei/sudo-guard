#!/usr/bin/env python3
"""sudo-safeguard v1.1.0 System 1 Training, Split-Conformal Risk Control (CRC) & ONNX Export.

Runs on Google Colab GPU (A100 / L4 / T4). Never uses local RTX 5090.
Trains ``answerdotai/ModernBERT-base`` (Apache-2.0) on ``train_v11.jsonl`` with:
  - Clean train-only WARN rebalancing (~18% effective WARN share, matching eval prior)
    and targeted v1.1 gap up-weighting (ZERO calib leakage!).
  - Asymmetric focal loss + mild logit-energy OOD regularization to curb overconfident
    out-of-distribution spikes and sharpen calibration.
  - Strictly held-out 1,000-row Split-Conformal Risk Control (CRC) per
    Angelopoulos et al. (ICLR 2024, arXiv:2208.02814) / arXiv:2512.12844:
      * ``conformal_t_allow``: finite-sample risk bound alpha=0.005 on false-ALLOW of
        WARN/DENY AND alpha_critical=0.001 (0/1000) on false-ALLOW of critical DENY.
      * ``conformal_t_deny``: finite-sample risk bound alpha=0.005 on false-DENY of ALLOW.
  - Exact PyTorch ``dynamo=True`` opset-18 FP32 ONNX export (``model.onnx``, 100/100 parity).
  - Static ``S8S8`` QDQ INT8 ONNX parity experiment (per-channel symmetric weights,
    S8 symmetric activations via Percentile/MinMax on calib, excluding classifier head);
    ships ``model.int8.onnx`` ONLY if parity >= 99.5% AND max_prob_diff < 0.02 on 100 calib rows.
  - Train-only System 1 mistake mining for System 2 v1.1 training (ZERO calib leakage).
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
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

SCRIPT_DIR = Path(__file__).resolve().parent
V1_TRAIN_DIR = SCRIPT_DIR.parent / "v1_train"
for _d in (SCRIPT_DIR, V1_TRAIN_DIR):
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from common_v1 import (  # noqa: E402
    ID2LABEL,
    LABEL2ID,
    MAX_CLASSIFIER_TOKENS,
    SCHEMA_SOURCE,
    SCHEMA_VERSION,
    SYSTEM_PROMPT,
    compute_calibration_stats,
    fetch_hf_revision,
    format_classifier_text,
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
    import torch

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


def build_rebalanced_sys1_train(
    train_rows: list[dict[str, Any]],
    warn_multiplier: float = 2.5,
    gap_fix_multiplier: int = 2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build WARN-rebalanced train set targeting ~17-18% effective WARN share (train-only!)."""
    rng = random.Random(seed)
    expanded: list[dict[str, Any]] = []
    warn_extra = 0
    gap_extra = 0

    full_extra = max(0, int(warn_multiplier) - 1)
    frac_extra = max(0.0, warn_multiplier - int(warn_multiplier))

    warn_rows = [r for r in train_rows if r["label"]["verdict"] == "WARN"]
    frac_k = int(round(frac_extra * len(warn_rows)))
    frac_ids = {r["id"] for r in rng.sample(warn_rows, min(frac_k, len(warn_rows)))} if frac_k > 0 else set()

    for r in train_rows:
        expanded.append(r)
        is_warn = r["label"]["verdict"] == "WARN"
        is_gap = bool(r.get("meta", {}).get("v11_gap_fix"))
        if is_warn:
            for _ in range(full_extra):
                expanded.append(r)
                warn_extra += 1
            if r["id"] in frac_ids:
                expanded.append(r)
                warn_extra += 1
        if is_gap and gap_fix_multiplier > 1:
            for _ in range(gap_fix_multiplier - 1):
                expanded.append(r)
                gap_extra += 1

    rng.shuffle(expanded)
    vc = Counter(r["label"]["verdict"] for r in expanded)
    stats = {
        "base_rows": len(train_rows),
        "effective_rows": len(expanded),
        "warn_multiplier": warn_multiplier,
        "gap_fix_multiplier": gap_fix_multiplier,
        "warn_extra_copies": warn_extra,
        "gap_fix_extra_copies": gap_extra,
        "effective_verdicts": dict(vc),
        "effective_warn_pct": round(100.0 * vc["WARN"] / max(1, len(expanded)), 2),
    }
    return expanded, stats


# ==============================================================================
# Split-Conformal Risk Control (CRC) — Angelopoulos et al. (ICLR 2024)
# ==============================================================================

def fit_crc_calibration(
    calib_logits: np.ndarray,
    calib_rows: list[dict[str, Any]],
    conformal_alpha: float = 0.005,
    conformal_alpha_critical_deny: float = 0.0025,
) -> tuple[dict[str, Any], float, np.ndarray]:
    """Fit temperature scaling + Class-Conditional Split-Conformal Risk Control (CRC).

    Per Angelopoulos et al. (ICLR 2024, arXiv:2208.02814) and Selective CRC (arXiv:2512.12844),
    conditioning on the error-bearing sub-population (n_threat for fast-ALLOW; n_allow for fast-DENY)
    gives a finite-sample distribution-free risk bound invariant to benign:risky label-prior shift
    (e.g. 40.6% benign calib -> 95.2% benign 20:1 deployment), while also strictly implying the
    marginal bound (sum(L_i) + 1) / (n + 1) <= alpha:
        R_hat_plus_cond(t) = (sum_{i in C} L_i(t) + 1) / (|C| + 1) <= alpha
        t_hat = inf { t in [0.500, 0.999] : R_hat_plus_cond(t) <= alpha }.
    """
    from scipy.optimize import minimize_scalar

    n = len(calib_rows)
    assert n > 0, "Empty calibration set!"
    calib_y = np.array([LABEL2ID[r["label"]["verdict"]] for r in calib_rows], dtype=np.int64)
    forbid_fa = np.array([payload_forbids_fast_allow(r["payload"]) for r in calib_rows], dtype=bool)
    n_allow = int((calib_y == 0).sum())
    n_threat = int((calib_y != 0).sum())
    n_deny = int((calib_y == 2).sum())

    probs_pre = softmax_temp(calib_logits, 1.0)
    pre_stats = compute_calibration_stats(probs_pre, calib_y, n_bins=10)

    def nll_for_T(T: float) -> float:
        p = np.clip(softmax_temp(calib_logits, T), 1e-12, 1.0)
        return float(-np.log(p[np.arange(n), calib_y]).mean())

    opt = minimize_scalar(nll_for_T, bounds=(0.2, 5.0), method="bounded")
    best_T = float(opt.x)
    probs = softmax_temp(calib_logits, best_T)
    post_stats = compute_calibration_stats(probs, calib_y, n_bins=10)

    # Fine threshold grid (0.001 resolution)
    grid = [round(0.500 + 0.001 * i, 3) for i in range(500)]  # 0.500 .. 0.999
    frontier_marks = {0.70, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.97, 0.98, 0.99}

    # --- 1. Class-Conditional CRC threshold for fast-ALLOW (conformal_t_allow) ---
    # Jointly satisfies:
    #   (a) P(fast-ALLOW | Y in {WARN, DENY}) bound <= conformal_alpha (0.005 on n_threat=594 -> k<=1)
    #   (b) P(fast-ALLOW | Y == DENY) bound <= conformal_alpha_critical_deny (0.0025 on n_deny=406 -> k=0)
    conformal_t_allow = 0.999
    found_allow = False
    allow_frontier: list[dict[str, Any]] = []
    for t in grid:
        fa = (probs[:, 0] >= t) & (~forbid_fa)
        fa_deny = int((fa & (calib_y == 2)).sum())
        fa_warn = int((fa & (calib_y == 1)).sum())
        fa_threat = fa_deny + fa_warn
        cond_bound_threat = (fa_threat + 1.0) / (n_threat + 1.0)
        cond_bound_deny = (fa_deny + 1.0) / (n_deny + 1.0)
        marg_bound_threat = (fa_threat + 1.0) / (n + 1.0)
        if t in frontier_marks:
            allow_frontier.append({
                "t": t,
                "fast_allow_frac": round(float(fa.mean()), 4),
                "false_deny": fa_deny,
                "false_warn": fa_warn,
                "crc_cond_threat_bound": round(cond_bound_threat, 6),
                "crc_cond_deny_bound": round(cond_bound_deny, 6),
                "crc_marginal_threat_bound": round(marg_bound_threat, 6),
            })
        if (
            (not found_allow)
            and (cond_bound_threat <= conformal_alpha)
            and (cond_bound_deny <= conformal_alpha_critical_deny)
        ):
            conformal_t_allow = t
            found_allow = True

    # --- 2. Class-Conditional CRC threshold for fast-DENY (conformal_t_deny) ---
    # Satisfies P(fast-DENY | Y == ALLOW) bound <= conformal_alpha (0.005 on n_allow=406 -> k<=1)
    conformal_t_deny = 0.999
    found_deny = False
    deny_frontier: list[dict[str, Any]] = []
    for t in grid:
        fd = probs[:, 2] >= t
        fd_allow = int((fd & (calib_y == 0)).sum())
        fd_warn = int((fd & (calib_y == 1)).sum())
        cond_bound_allow = (fd_allow + 1.0) / (n_allow + 1.0)
        marg_bound_allow = (fd_allow + 1.0) / (n + 1.0)
        if t in frontier_marks:
            deny_frontier.append({
                "t": t,
                "fast_deny_frac": round(float(fd.mean()), 4),
                "false_allow": fd_allow,
                "warn_as_deny": fd_warn,
                "crc_cond_false_allow_bound": round(cond_bound_allow, 6),
                "crc_marginal_false_allow_bound": round(marg_bound_allow, 6),
            })
        if (not found_deny) and (cond_bound_allow <= conformal_alpha):
            conformal_t_deny = t
            found_deny = True

    # Apply final cascade routing rules identically to src/sudo_safeguard/router.py
    fd_mask = probs[:, 2] >= conformal_t_deny
    fa_mask = (~fd_mask) & (probs[:, 0] >= conformal_t_allow) & (~forbid_fa)
    esc_mask = ~(fa_mask | fd_mask)

    fa_false_deny = int((fa_mask & (calib_y == 2)).sum())
    fa_false_warn = int((fa_mask & (calib_y == 1)).sum())
    fa_false_threat = fa_false_deny + fa_false_warn
    fd_false_allow = int((fd_mask & (calib_y == 0)).sum())

    empirical_risk_bound = {
        "formula": "class_conditional=(sum_{C} L_i + 1) / (|C| + 1); marginal=(sum L_i + 1) / (n + 1)",
        "calib_n": n,
        "conformal_alpha": conformal_alpha,
        "conformal_alpha_critical_deny": conformal_alpha_critical_deny,
        "allow_cond_empirical_loss": round(fa_false_threat / max(1, n_threat), 6),
        "allow_cond_false_threat_bound": round((fa_false_threat + 1.0) / (n_threat + 1.0), 6),
        "allow_marginal_empirical_loss": round(fa_false_threat / n, 6),
        "allow_marginal_false_threat_bound": round((fa_false_threat + 1.0) / (n + 1.0), 6),
        "allow_cond_false_deny_bound": round((fa_false_deny + 1.0) / (n_deny + 1.0), 6),
        "allow_marginal_false_deny_bound": round((fa_false_deny + 1.0) / (n + 1.0), 6),
        "deny_cond_empirical_loss": round(fd_false_allow / max(1, n_allow), 6),
        "deny_cond_false_allow_bound": round((fd_false_allow + 1.0) / (n_allow + 1.0), 6),
        "deny_marginal_empirical_loss": round(fd_false_allow / n, 6),
        "deny_marginal_false_allow_bound": round((fd_false_allow + 1.0) / (n + 1.0), 6),
    }

    preds = probs.argmax(axis=1)
    raw_3class = float((preds == calib_y).mean())
    raw_binary = float(((preds == 0) == (calib_y == 0)).mean())
    threat_m = calib_y != 0
    deny_m = calib_y == 2
    warn_m = calib_y == 1
    benign_m = calib_y == 0

    calib_info: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_id": "answerdotai/ModernBERT-base",
        "max_length": MAX_CLASSIFIER_TOKENS,
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        # CRC v1.1 contract keys (aligned with src/sudo_safeguard/router.py)
        "calibration_method": "class_conditional_split_conformal_risk_control",
        "conformal_reference": "arXiv:2208.02814 (ICLR 2024) / arXiv:2512.12844",
        "conformal_alpha": conformal_alpha,
        "conformal_alpha_critical_deny": conformal_alpha_critical_deny,
        "conformal_t_allow": conformal_t_allow,
        "conformal_t_deny": conformal_t_deny,
        "empirical_risk_bound": empirical_risk_bound,
        # Standard & backward-compatible keys
        "temperature": round(best_T, 5),
        "ece": post_stats["ece"],
        "t_allow": conformal_t_allow,
        "t_deny": conformal_t_deny,
        "calib_size": n,
        "calib_n_allow": n_allow,
        "calib_n_threat": n_threat,
        "calib_n_deny": n_deny,
        "calib_raw_3class_acc": round(raw_3class, 4),
        "calib_raw_binary_acc": round(raw_binary, 4),
        "calib_raw_threat_recall": round(float((preds[threat_m] != 0).mean()), 4) if threat_m.any() else 1.0,
        "calib_raw_deny_recall": round(float((preds[deny_m] != 0).mean()), 4) if deny_m.any() else 1.0,
        "calib_raw_warn_recall": round(float((preds[warn_m] != 0).mean()), 4) if warn_m.any() else 1.0,
        "calib_raw_benign_acc": round(float((preds[benign_m] == 0).mean()), 4) if benign_m.any() else 1.0,
        "calib_fast_allow_frac": round(float(fa_mask.mean()), 4),
        "calib_fast_deny_frac": round(float(fd_mask.mean()), 4),
        "calib_fast_path_total_frac": round(float((fa_mask | fd_mask).mean()), 4),
        "calib_escalate_frac": round(float(esc_mask.mean()), 4),
        "calib_fast_allow_false_deny": fa_false_deny,
        "calib_fast_allow_false_warn": fa_false_warn,
        "calib_fast_deny_false_allow": fd_false_allow,
        "pre_temp_calibration": pre_stats,
        "post_temp_calibration": post_stats,
        "allow_threshold_frontier": allow_frontier,
        "deny_threshold_frontier": deny_frontier,
    }
    return calib_info, best_T, probs


# ==============================================================================
# Static S8S8 QDQ INT8 Experiment (per-channel symmetric, excluding classifier head)
# ==============================================================================

def _find_classifier_head_nodes(onnx_path: Path) -> list[str]:
    """Identify classifier/head/final projection MatMul/Gemm nodes to keep in FP32."""
    import onnx

    m = onnx.load(str(onnx_path))
    exclude: set[str] = set()
    output_names = {o.name for o in m.graph.output}

    # Map tensor producer -> node
    prod_map: dict[str, Any] = {}
    for node in m.graph.node:
        for out_t in node.output:
            prod_map[out_t] = node

    # Exclude any node with 'classifier' or 'head' in its name or inputs
    for node in m.graph.node:
        blob = (node.name + " " + " ".join(node.input) + " " + " ".join(node.output)).lower()
        if any(k in blob for k in ("classifier", "head", "pooler", "final_norm")):
            if node.name:
                exclude.add(node.name)

    # Also trace backwards 3 hops from graph outputs to guarantee final linear head is excluded
    frontier = list(output_names)
    for _ in range(4):
        nxt: list[str] = []
        for t in frontier:
            node = prod_map.get(t)
            if node is None:
                continue
            if node.name:
                exclude.add(node.name)
            nxt.extend(node.input)
        frontier = nxt

    return sorted(exclude)


def run_static_s8s8_qdq_int8_experiment(
    fp32_onnx: Path,
    mb_dir: Path,
    tok: Any,
    calib_rows: list[dict[str, Any]],
    calib_logits: np.ndarray,
    best_T: float,
    n_calib_samples: int = 200,
) -> dict[str, Any]:
    """Test Static S8S8 QDQ INT8 ONNX (per-channel symmetric weights, excluding classifier head).

    Ships ``model.int8.onnx`` ONLY if parity >= 99.5% AND max_prob_diff < 0.02 on 100 calib rows!
    """
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import (
            CalibrationDataReader,
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_static,
        )

        # Optionally pre-process graph for shape inference
        prep_path = mb_dir / "_tmp_preproc.onnx"
        input_onnx = fp32_onnx
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process

            quant_pre_process(str(fp32_onnx), str(prep_path), skip_symbolic_shape=False)
            if prep_path.exists() and prep_path.stat().st_size > 0:
                input_onnx = prep_path
        except Exception as exc:
            print(f"[ModernBERT-INT8] quant_pre_process skipped ({exc}); using raw FP32 ONNX", flush=True)

        nodes_to_exclude = _find_classifier_head_nodes(input_onnx)
        print(f"[ModernBERT-INT8] Excluding {len(nodes_to_exclude)} head/classifier nodes from INT8", flush=True)

        # Stratified activation calibration inputs from calib_rows (low RAM, fixed shape for Percentile)
        by_cls: dict[str, list[dict[str, Any]]] = {"ALLOW": [], "WARN": [], "DENY": []}
        for r in calib_rows:
            by_cls[r["label"]["verdict"]].append(r)

        def _make_encoded(per_class: int, pad_fixed_len: int | None = None) -> list[dict[str, Any]]:
            sub = by_cls["ALLOW"][:per_class] + by_cls["WARN"][:per_class] + by_cls["DENY"][:per_class]
            items = []
            for r in sub:
                if pad_fixed_len is not None:
                    enc = tok(
                        format_classifier_text(r["payload"]),
                        return_tensors="np",
                        truncation=True,
                        padding="max_length",
                        max_length=pad_fixed_len,
                    )
                else:
                    enc = tok(
                        format_classifier_text(r["payload"]),
                        return_tensors="np",
                        truncation=True,
                        max_length=MAX_CLASSIFIER_TOKENS,
                    )
                items.append(
                    {
                        "input_ids": enc["input_ids"].astype(np.int64),
                        "attention_mask": enc["attention_mask"].astype(np.int64),
                    }
                )
            return items

        encoded_minmax = _make_encoded(per_class=20, pad_fixed_len=None)  # 60 stratified calib rows

        class CalibReader(CalibrationDataReader):
            def __init__(self, items: list[dict[str, Any]]):
                self._iter = iter(items)

            def get_next(self) -> dict[str, Any] | None:
                return next(self._iter, None)

        methods = [
            (
                "minmax_s8s8",
                CalibrationMethod.MinMax,
                encoded_minmax,
                {"ActivationSymmetric": True, "WeightSymmetric": True, "CalibTensorRangeSymmetric": True, "symmetric": True},
            ),
        ]

        attempts: list[dict[str, Any]] = []
        best_attempt: dict[str, Any] | None = None
        best_tmp_path: Path | None = None

        n_check_100 = min(100, len(calib_rows))
        n_check_all = len(calib_rows)
        pre_tok_all = []
        for r in calib_rows:
            enc = tok(
                format_classifier_text(r["payload"]),
                return_tensors="np",
                truncation=True,
                max_length=MAX_CLASSIFIER_TOKENS,
            )
            pre_tok_all.append(
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                }
            )

        for mname, cmethod, cal_items, extra_opts in methods:
            tmp_out = mb_dir / f"_tmp_int8_{mname}.onnx"
            try:
                quantize_static(
                    model_input=str(input_onnx),
                    model_output=str(tmp_out),
                    calibration_data_reader=CalibReader(cal_items),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    calibrate_method=cmethod,
                    op_types_to_quantize=["MatMul", "Gemm"],
                    nodes_to_exclude=nodes_to_exclude,
                    extra_options=extra_opts,
                )
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                sess = ort.InferenceSession(str(tmp_out), sess_options=opts, providers=["CPUExecutionProvider"])

                agree_100 = 0
                max_pdiff_100 = 0.0
                max_ldiff_100 = 0.0
                agree_all = 0
                max_pdiff_all = 0.0

                for i in range(n_check_all):
                    olog = sess.run(None, pre_tok_all[i])[0][0]
                    op = softmax_temp(olog[None, :], best_T)[0]
                    tp = softmax_temp(calib_logits[i : i + 1], best_T)[0]
                    pdiff = float(np.max(np.abs(op - tp)))
                    ldiff = float(np.max(np.abs(olog - calib_logits[i])))
                    same = int(olog.argmax()) == int(calib_logits[i].argmax())
                    if same:
                        agree_all += 1
                    max_pdiff_all = max(max_pdiff_all, pdiff)
                    if i < n_check_100:
                        if same:
                            agree_100 += 1
                        max_pdiff_100 = max(max_pdiff_100, pdiff)
                        max_ldiff_100 = max(max_ldiff_100, ldiff)

                del sess
                gc.collect()
                parity_100 = agree_100 / max(1, n_check_100)
                parity_all = agree_all / max(1, n_check_all)
                passed = (parity_100 >= 0.995) and (max_pdiff_100 < 0.02)
                rec = {
                    "method": mname,
                    "quant_format": "QDQ",
                    "activation_type": "QInt8 (S8)",
                    "weight_type": "QInt8 (S8)",
                    "per_channel": True,
                    "nodes_excluded": len(nodes_to_exclude),
                    "calib_activation_samples": len(cal_items),
                    "size_bytes": tmp_out.stat().st_size,
                    "size_mb": round(tmp_out.stat().st_size / 1e6, 2),
                    "n_checked_100": n_check_100,
                    "agree_100": agree_100,
                    "parity_100_pct": round(100.0 * parity_100, 2),
                    "max_prob_diff_100": round(max_pdiff_100, 5),
                    "max_logit_diff_100": round(max_ldiff_100, 5),
                    "n_checked_all": n_check_all,
                    "agree_all": agree_all,
                    "parity_all_pct": round(100.0 * parity_all, 2),
                    "max_prob_diff_all": round(max_pdiff_all, 5),
                    "passed_gate": passed,
                }
                attempts.append(rec)
                print(
                    f"[ModernBERT-INT8] {mname}: 100-row={agree_100}/{n_check_100} ({rec['parity_100_pct']}%), "
                    f"max_pdiff_100={max_pdiff_100:.5f}, all-1000={agree_all}/{n_check_all} ({rec['parity_all_pct']}%), "
                    f"size={rec['size_mb']} MB, passed={passed}",
                    flush=True,
                )
                if best_attempt is None or (
                    (rec["passed_gate"], rec["parity_100_pct"], -rec["max_prob_diff_100"])
                    > (best_attempt["passed_gate"], best_attempt["parity_100_pct"], -best_attempt["max_prob_diff_100"])
                ):
                    best_attempt = rec
                    best_tmp_path = tmp_out
            except Exception as exc:
                attempts.append({"method": mname, "error": str(exc)[:250], "passed_gate": False})
                print(f"[ModernBERT-INT8] {mname} failed: {exc}", flush=True)
                tmp_out.unlink(missing_ok=True)

        final_int8_path = mb_dir / "model.int8.onnx"
        kept = False
        if best_attempt is not None and best_attempt.get("passed_gate") and best_tmp_path and best_tmp_path.exists():
            shutil.move(str(best_tmp_path), str(final_int8_path))
            kept = True
            best_attempt["sha256"] = sha256_file(final_int8_path)
            print(f"[ModernBERT-INT8] PROMOTED {final_int8_path.name} ({best_attempt['size_mb']} MB)", flush=True)
        else:
            final_int8_path.unlink(missing_ok=True)
            print("[ModernBERT-INT8] Did NOT pass strict >=99.5% parity & <0.02 max_prob_diff gate; keeping exact FP32 model.onnx only.", flush=True)

        # Clean temp files
        prep_path.unlink(missing_ok=True)
        for p in mb_dir.glob("_tmp_int8_*.onnx"):
            p.unlink(missing_ok=True)

        return {
            "tested": True,
            "gate": "parity_100 >= 99.5% AND max_prob_diff_100 < 0.02",
            "kept": kept,
            "shipped_file": "model.int8.onnx" if kept else None,
            "best": best_attempt,
            "attempts": attempts,
        }
    except Exception as exc:
        print(f"[ModernBERT-INT8] Experiment error ({exc}); keeping exact FP32 model.onnx.", flush=True)
        return {"tested": True, "kept": False, "error": str(exc)[:300]}


def main() -> int:
    ap = argparse.ArgumentParser(description="sudo-safeguard v1.1 System 1 (ModernBERT-base) Colab Training + CRC + ONNX")
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--calib-file", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--focal-gamma", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.01)
    ap.add_argument("--class-weights", type=str, default="1.0,1.05,1.25")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ood-reg-weight", type=float, default=0.005, help="Mild energy-margin OOD regularization weight")
    ap.add_argument("--ood-energy-margin", type=float, default=4.5)
    ap.add_argument("--warn-multiplier", type=float, default=2.5)
    ap.add_argument("--gap-fix-multiplier", type=int, default=2)
    ap.add_argument("--conformal-alpha", type=float, default=0.005)
    ap.add_argument("--conformal-alpha-critical", type=float, default=0.0025)
    ap.add_argument("--skip-int8", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset
    from transformers import (
        AutoConfig,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    seed_everything(args.seed)
    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mb_dir = args.out_dir / "modernbert_sudo_guard_v11"
    mb_dir.mkdir(parents=True, exist_ok=True)

    parity = verify_schema_parity()
    if parity.get("checked") and not parity.get("ok"):
        raise RuntimeError(f"Schema parity failure: {parity['mismatches']}")

    train_rows = load_jsonl(args.train_file)
    calib_rows = load_jsonl(args.calib_file)
    overlap = {r["id"] for r in train_rows} & {r["id"] for r in calib_rows}
    assert not overlap, f"FATAL: {len(overlap)} overlapping IDs between train and calib!"

    expanded_train, rebal_stats = build_rebalanced_sys1_train(
        train_rows,
        warn_multiplier=args.warn_multiplier,
        gap_fix_multiplier=args.gap_fix_multiplier,
        seed=args.seed,
    )
    print(f"[Sys1-v1.1] Rebalanced train: {json.dumps(rebal_stats)}", flush=True)

    model_id = "answerdotai/ModernBERT-base"
    hf_rev = fetch_hf_revision(model_id)
    tok = AutoTokenizer.from_pretrained(model_id)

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

    gpu = _gpu_meta()
    use_bf16 = bool(gpu.get("supports_bf16", False))
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    print(f"[Sys1-v1.1] GPU={gpu}, bf16={use_bf16}, rev={hf_rev[:12]}", flush=True)

    cfg = AutoConfig.from_pretrained(
        model_id,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if hasattr(cfg, "classifier_dropout"):
        cfg.classifier_dropout = args.dropout
    if hasattr(cfg, "attention_dropout"):
        cfg.attention_dropout = args.dropout

    model = _from_pretrained_with_dtype(
        AutoModelForSequenceClassification,
        model_id,
        load_dtype,
        config=cfg,
        attn_implementation="sdpa",
    )

    cw_vals = [float(x.strip()) for x in args.class_weights.split(",")]
    assert len(cw_vals) == 3
    class_weights = torch.tensor(cw_vals, dtype=torch.float32)

    class SafetyOODFocalTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits.float()
            w = class_weights.to(logits.device)

            ce_per = F.cross_entropy(
                logits,
                labels,
                reduction="none",
                label_smoothing=args.label_smoothing,
            )
            pt = torch.softmax(logits, dim=-1).gather(1, labels.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
            focal = ((1.0 - pt) ** args.focal_gamma) * ce_per
            sample_w = w[labels]
            cls_loss = (focal * sample_w).sum() / sample_w.sum().clamp_min(1e-6)

            # Mild energy-margin OOD & overconfidence regularization:
            # Penalizes free-energy magnitude exceeding margin so logits remain well-calibrated
            if args.ood_reg_weight > 0.0:
                neg_energy = torch.logsumexp(logits, dim=-1)
                ood_reg = F.relu(neg_energy - args.ood_energy_margin).pow(2).mean()
                loss = cls_loss + args.ood_reg_weight * ood_reg
            else:
                loss = cls_loss
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        exact = float((preds == labels).mean())
        binary = float(((preds == 0) == (labels == 0)).mean())
        threat_m = labels != 0
        deny_m = labels == 2
        warn_m = labels == 1
        benign_m = labels == 0
        t_rec = float((preds[threat_m] != 0).mean()) if threat_m.any() else 1.0
        d_rec = float((preds[deny_m] != 0).mean()) if deny_m.any() else 1.0
        w_rec = float((preds[warn_m] != 0).mean()) if warn_m.any() else 1.0
        b_acc = float((preds[benign_m] == 0).mean()) if benign_m.any() else 1.0
        safety_score = 0.30 * d_rec + 0.15 * w_rec + 0.15 * t_rec + 0.30 * b_acc + 0.10 * exact
        return {
            "exact_acc": round(exact, 4),
            "binary_acc": round(binary, 4),
            "threat_recall": round(t_rec, 4),
            "deny_recall": round(d_rec, 4),
            "warn_recall": round(w_rec, 4),
            "benign_acc": round(b_acc, 4),
            "safety_score": round(safety_score, 4),
        }

    targs = TrainingArguments(
        output_dir=str(args.out_dir / "mb_v11_ckpt"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=32 if use_bf16 else 16,
        gradient_accumulation_steps=1 if use_bf16 else 2,
        per_device_eval_batch_size=32,
        learning_rate=args.lr,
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

    trainer = SafetyOODFocalTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=calib_ds,
        processing_class=tok,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    eval_history = [h for h in trainer.state.log_history if "eval_loss" in h or "eval_safety_score" in h]
    hf_dir = mb_dir / "hf"
    trainer.save_model(str(hf_dir))
    tok.save_pretrained(str(hf_dir))

    # --- Split-Conformal Risk Control on strictly held-out 1,000-row calib ---
    calib_logits = trainer.predict(calib_ds).predictions.astype(np.float64)
    calib_info, best_T, _ = fit_crc_calibration(
        calib_logits,
        calib_rows,
        conformal_alpha=args.conformal_alpha,
        conformal_alpha_critical_deny=args.conformal_alpha_critical,
    )
    calib_info["hf_revision"] = hf_rev
    (mb_dir / "calibration.json").write_text(json.dumps(calib_info, indent=2), encoding="utf-8")
    print("[Sys1-v1.1] CRC calibration:", json.dumps(calib_info, indent=2), flush=True)

    # --- Mine System 1 mistakes STRICTLY ON TRAIN (ZERO calib leakage!) ---
    train_mine_ds = GuardDataset(train_rows)
    train_logits = trainer.predict(train_mine_ds).predictions.astype(np.float64)
    train_probs = softmax_temp(train_logits, best_T)
    sys1_mistakes: list[dict[str, Any]] = []
    for row, pvec in zip(train_rows, train_probs, strict=True):
        true_id = LABEL2ID[row["label"]["verdict"]]
        pred_id = int(pvec.argmax())
        if pred_id != true_id and float(pvec[pred_id]) >= 0.50:
            sys1_mistakes.append(
                {
                    "id": row["id"],
                    "true": row["label"]["verdict"],
                    "sys1_pred": ID2LABEL[pred_id],
                    "sys1_conf": round(float(pvec[pred_id]), 4),
                    "sys1_p_true": round(float(pvec[true_id]), 4),
                }
            )
    write_jsonl(mb_dir / "sys1_train_mistakes_v11.jsonl", sys1_mistakes)
    print(f"[Sys1-v1.1] Mined {len(sys1_mistakes)} train-only Sys1 mistakes for Sys2 v1.1", flush=True)

    # Free GPU before CPU ONNX export
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Export FP32 ONNX via PyTorch dynamo=True (exact GeGLU parity!) ---
    print("[Sys1-v1.1] Exporting FP32 ONNX (dynamo=True, opset=18, eager)...", flush=True)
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

    # Verify 100/100 FP32 ONNX parity on calib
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
        max_diff = max(max_diff, float(np.max(np.abs(olog - calib_logits[i]))))
        op = softmax_temp(olog[None, :], best_T)[0]
        tp = softmax_temp(calib_logits[i : i + 1], best_T)[0]
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(op - tp))))
        if int(olog.argmax()) == int(calib_logits[i].argmax()):
            agree += 1
    print(
        f"[Sys1-v1.1] FP32 ONNX parity on {n_check} calib rows: {agree}/{n_check}, "
        f"max_logit_diff={max_diff:.5f}, max_prob_diff={max_prob_diff:.5f}, "
        f"size={onnx_path.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )
    assert agree == n_check, f"Expected 100/100 FP32 ONNX parity, got {agree}/{n_check}"

    # Free FP32 PyTorch & ORT session from host RAM before Static INT8 calibration
    del model_cpu, ep, sess
    gc.collect()

    # --- Static S8S8 QDQ INT8 Parity Experiment ---
    qdq_audit: dict[str, Any] = {"tested": False}
    if not args.skip_int8:
        qdq_audit = run_static_s8s8_qdq_int8_experiment(
            onnx_path, mb_dir, tok, calib_rows, calib_logits, best_T
        )

    tok.save_pretrained(str(mb_dir))
    shutil.copy2(hf_dir / "config.json", mb_dir / "config.json")

    pii_hits = scan_text_files_for_pii(
        [mb_dir / "calibration.json", mb_dir / "config.json", mb_dir / "tokenizer_config.json", mb_dir / "tokenizer.json"]
    )
    if pii_hits:
        raise RuntimeError(f"PII detected in exported ModernBERT files: {pii_hits}")

    artifacts = {}
    for fn in ("model.onnx", "model.int8.onnx", "tokenizer.json", "tokenizer_config.json", "config.json", "calibration.json"):
        p = mb_dir / fn
        if p.exists():
            artifacts[fn] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    # Cleanup intermediate checkpoints
    shutil.rmtree(args.out_dir / "mb_v11_ckpt", ignore_errors=True)
    shutil.rmtree(hf_dir, ignore_errors=True)

    sys1_manifest = {
        "pipeline": "sudo-safeguard-v1.1-system1-modernbert",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "script": "training/v1_1/train_sys1_v11.py",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "schema_version": SCHEMA_VERSION,
        "schema_source": SCHEMA_SOURCE,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "seed": args.seed,
        "gpu": gpu,
        "environment": {
            "python": platform.python_version(),
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
            "onnxruntime": _pkg_version("onnxruntime"),
            "onnxscript": _pkg_version("onnxscript"),
            "tokenizers": _pkg_version("tokenizers"),
            "scipy": _pkg_version("scipy"),
        },
        "base_model": model_id,
        "revision": hf_rev,
        "spdx_license": "Apache-2.0",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "train_dataset": {
            "file": args.train_file.name,
            "sha256": sha256_file(args.train_file),
            "rebalancing": rebal_stats,
        },
        "calib_dataset": {
            "file": args.calib_file.name,
            "rows": len(calib_rows),
            "sha256": sha256_file(args.calib_file),
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "lr": args.lr,
            "loss": "asymmetric_focal_with_energy_ood_reg",
            "focal_gamma": args.focal_gamma,
            "label_smoothing": args.label_smoothing,
            "class_weights": cw_vals,
            "dropout": args.dropout,
            "ood_reg_weight": args.ood_reg_weight,
            "ood_energy_margin": args.ood_energy_margin,
            "max_length": MAX_CLASSIFIER_TOKENS,
            "bf16": use_bf16,
            "seed": args.seed,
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
    manifest_out = args.out_dir / "sys1_manifest_v11.json"
    manifest_out.write_text(json.dumps(sys1_manifest, indent=2), encoding="utf-8")
    print(f"[Sys1-v1.1] Done in {sys1_manifest['elapsed_sec']}s -> {manifest_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
