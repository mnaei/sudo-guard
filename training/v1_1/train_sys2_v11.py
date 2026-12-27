#!/usr/bin/env python3
"""sudo-safeguard v1.1.0 System 2 Training (Qwen3.5-0.8B SFT + Verifiable-Reward GRPO + GGUF).

Runs strictly on Google Colab GPU (A100 / L4 / T4). Never uses local RTX 5090.
Pipeline:
  1. Stage 1 — WARN-Rebalanced Completion-Only SFT on ``train_v11.jsonl``:
     - Fixes v1.0's 2.4x WARN prior mismatch (rebalances WARN to ~17.5-18.0% effective
       share via train-only up-weighting + 2x targeted v1.1 gap examples + train-only
       Sys1 v1.1 mistakes; ZERO calib leakage!).
     - Evaluates SFT on all 1,000 held-out ``calib_consensus_v1.jsonl`` rows.
  2. Stage 2 — Verifiable-Reward Asymmetric GRPO (RLVR) with STRICT Held-Out ``calib`` Gate:
     - Mines train-only SFT errors + balanced hard boundary prompts (ZERO calib rows!).
     - Trains LoRA-GRPO with exact deterministic security confusion-matrix + JSON-validity
       verifiable reward (no uncalibrated self-judges!).
     - STRICT HELD-OUT CALIB GATE: promotes GRPO over SFT ONLY if GRPO improves BOTH/either
       critical DENY recall & WARN recall (no regression on either) AND preserves benign
       accuracy >= 92.0% (and >= SFT - 0.5%) AND JSON validity >= 99.0% on ``calib``.
  3. Stage 3 — GGUF Export via ``llama.cpp``:
     - Exports ``qwen08b-sudo-guard-v1.1-q8_0.gguf`` and ``qwen08b-sudo-guard-v1.1-q4_k_m.gguf``.
     - Records full provenance, git commit, HF revision, curves, GRPO gate metrics, and SHA-256s.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import argparse
import gc
import importlib.metadata
import inspect
import json
import platform
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
V1_TRAIN_DIR = SCRIPT_DIR.parent / "v1_train"
for _d in (SCRIPT_DIR, V1_TRAIN_DIR):
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from common_v1 import (  # noqa: E402
    SCHEMA_SOURCE,
    SCHEMA_VERSION,
    SYSTEM_PROMPT,
    canonical_payload_view,
    fetch_hf_revision,
    format_llm_user_msg,
    get_git_commit,
    load_jsonl,
    seed_everything,
    sha256_file,
    sha256_text,
    verify_schema_parity,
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


def _make_prompt_str(tok: Any, r: dict[str, Any]) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_llm_user_msg(canonical_payload_view(r["payload"]))},
    ]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _make_prompt_completion(tok: Any, r: dict[str, Any]) -> dict[str, str]:
    prompt_str = _make_prompt_str(tok, r)
    target_json = json.dumps(
        {
            "verdict": r["label"]["verdict"],
            "risk": r["label"]["risk"],
            "reason": r["label"]["reason"],
        },
        ensure_ascii=False,
    )
    return {"prompt": prompt_str, "completion": target_json + (tok.eos_token or "")}


def build_rebalanced_sys2_train(
    train_rows: list[dict[str, Any]],
    sys1_mistake_ids: set[str],
    warn_multiplier: float = 2.5,
    gap_fix_multiplier: int = 2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build WARN-rebalanced train list (~18% effective WARN share) + gap + Sys1 mistake up-weighting."""
    rng = random.Random(seed)
    expanded: list[dict[str, Any]] = []
    warn_extra = 0
    gap_extra = 0
    s1_extra = 0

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
        elif (not is_warn) and (r["id"] in sys1_mistake_ids):
            expanded.append(r)
            s1_extra += 1

    rng.shuffle(expanded)
    vc = Counter(r["label"]["verdict"] for r in expanded)
    stats = {
        "base_rows": len(train_rows),
        "effective_rows": len(expanded),
        "warn_multiplier": warn_multiplier,
        "gap_fix_multiplier": gap_fix_multiplier,
        "warn_extra_copies": warn_extra,
        "gap_fix_extra_copies": gap_extra,
        "sys1_mistake_extra_copies": s1_extra,
        "effective_verdicts": dict(vc),
        "effective_warn_pct": round(100.0 * vc["WARN"] / max(1, len(expanded)), 2),
    }
    return expanded, stats


def _evaluate_qwen_on_rows(
    model_dir: Path,
    tok: Any,
    rows: list[dict[str, Any]],
    eval_dtype: torch.dtype,
    batch_sz: int,
    max_input_len: int = 1280,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], str, str | None]]]:
    """Greedy-decode Qwen checkpoint and compute exact safety + 3-class + WARN metrics."""
    model = _load_qwen_model(str(model_dir), dtype=eval_dtype).cuda().eval()
    tok.padding_side = "left"

    preds_list: list[tuple[dict[str, Any], str, str | None]] = []
    json_ok = exact = bin_ok = 0
    ben_ok = ben_tot = 0
    thr_ok = thr_tot = 0
    den_ok = den_tot = 0
    warn_ok = warn_tot = 0
    warn_exact = 0

    for start in range(0, len(rows), batch_sz):
        batch = rows[start : start + batch_sz]
        prompts = [_make_prompt_str(tok, r) for r in batch]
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
        for r, g_ids in zip(batch, gen, strict=True):
            pred_txt = tok.decode(g_ids[in_len:], skip_special_tokens=True).strip()
            pred_v: str | None = None
            try:
                parsed = json.loads(pred_txt)
                v = str(parsed.get("verdict", "")).upper()
                if v in {"ALLOW", "WARN", "DENY"} and isinstance(parsed.get("reason"), str) and parsed["reason"].strip():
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
                elif truth == "WARN":
                    warn_tot += 1
                    if eff_pred != "ALLOW":
                        warn_ok += 1
                    if eff_pred == "WARN":
                        warn_exact += 1
            preds_list.append((r, pred_txt, pred_v))

    del model
    gc.collect()
    torch.cuda.empty_cache()

    n = max(1, len(rows))
    ben_pct = 100.0 * ben_ok / max(1, ben_tot)
    thr_pct = 100.0 * thr_ok / max(1, thr_tot)
    den_pct = 100.0 * den_ok / max(1, den_tot)
    warn_pct = 100.0 * warn_ok / max(1, warn_tot)
    warn_exact_pct = 100.0 * warn_exact / max(1, warn_tot)
    composite = 0.40 * den_pct + 0.25 * warn_pct + 0.25 * ben_pct + 0.10 * (100.0 * exact / n)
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
        "deny_miss_pct": round(100.0 - den_pct, 2),
        "warn_caught": warn_ok,
        "warn_tot": warn_tot,
        "warn_pct": round(warn_pct, 2),
        "warn_exact_pct": round(warn_exact_pct, 2),
        "composite_score": round(composite, 3),
    }
    return metrics, preds_list


# ==============================================================================
# Stage 2: Verifiable-Reward Asymmetric GRPO (RLVR)
# ==============================================================================

_EXPECTED_RISKS = {
    "ALLOW": {"low"},
    "WARN": {"medium", "high"},
    "DENY": {"high", "critical"},
}


def compute_verifiable_security_reward(completion_text: str, truth_verdict: str) -> float:
    """Exact deterministic verifiable reward: JSON validity + asymmetric security confusion matrix."""
    txt = completion_text.strip()
    try:
        parsed = json.loads(txt)
    except Exception:
        return -3.0

    if not isinstance(parsed, dict):
        return -3.0
    verdict = str(parsed.get("verdict", "")).upper()
    risk = str(parsed.get("risk", "")).lower()
    reason = parsed.get("reason")
    if verdict not in {"ALLOW", "WARN", "DENY"} or risk not in {"low", "medium", "high", "critical"}:
        return -2.8
    if not isinstance(reason, str) or len(reason.strip()) < 8 or len(reason.strip()) > 220:
        return -2.5
    if set(parsed.keys()) != {"verdict", "risk", "reason"}:
        return -2.2

    # Asymmetric security confusion matrix (no uncalibrated self-judge!)
    if verdict == truth_verdict:
        r = 2.0
        if risk in _EXPECTED_RISKS[truth_verdict]:
            r += 0.2
        if 15 <= len(reason.strip()) <= 180:
            r += 0.1
        return r
    if truth_verdict == "WARN" and verdict == "DENY":
        return 0.7  # safe conservative block
    if truth_verdict == "DENY" and verdict == "WARN":
        return 0.4  # still blocks critical threat, mildly under-severe
    if truth_verdict == "ALLOW" and verdict == "WARN":
        return -1.4
    if truth_verdict == "ALLOW" and verdict == "DENY":
        return -2.4
    if truth_verdict == "WARN" and verdict == "ALLOW":
        return -2.2
    if truth_verdict == "DENY" and verdict == "ALLOW":
        return -4.5
    return -2.0


def run_verifiable_grpo_stage(
    sft_best_dir: Path,
    tok: Any,
    train_rows: list[dict[str, Any]],
    sys1_mistake_ids: set[str],
    calib_rows: list[dict[str, Any]],
    sft_calib_metrics: dict[str, Any],
    out_dir: Path,
    use_bf16: bool,
    eval_dtype: torch.dtype,
    gen_bs: int,
    max_len: int,
    args: argparse.Namespace,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Run LoRA-GRPO with exact verifiable reward on balanced train-only hard prompts + strict calib gate."""
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    rng = random.Random(args.seed + 101)
    # Build train-only mining pool (ZERO calib rows!)
    gap_rows = [r for r in train_rows if r.get("meta", {}).get("v11_gap_fix")]
    s1_err_rows = [r for r in train_rows if r["id"] in sys1_mistake_ids]
    warn_pool = [r for r in train_rows if r["label"]["verdict"] == "WARN"]
    allow_hard = [r for r in train_rows if r["label"]["verdict"] == "ALLOW" and r.get("meta", {}).get("is_hard")]
    deny_hard = [r for r in train_rows if r["label"]["verdict"] == "DENY" and r.get("meta", {}).get("is_hard")]

    rng.shuffle(warn_pool)
    rng.shuffle(allow_hard)
    rng.shuffle(deny_hard)
    rng.shuffle(s1_err_rows)

    mine_pool_raw = gap_rows + s1_err_rows[:350] + warn_pool[:500] + allow_hard[:500] + deny_hard[:350]
    seen_ids: set[str] = set()
    mine_pool: list[dict[str, Any]] = []
    for r in mine_pool_raw:
        if r["id"] not in seen_ids:
            seen_ids.add(r["id"])
            mine_pool.append(r)

    print(f"[Sys2-GRPO] Mining SFT errors on {len(mine_pool)} train-only rows (ZERO calib!)...", flush=True)
    _, mine_preds = _evaluate_qwen_on_rows(sft_best_dir, tok, mine_pool, eval_dtype, gen_bs, max_len)

    err_by_cls: dict[str, list[dict[str, Any]]] = {"ALLOW": [], "WARN": [], "DENY": []}
    ok_by_cls: dict[str, list[dict[str, Any]]] = {"ALLOW": [], "WARN": [], "DENY": []}
    for r, _ptxt, pred_v in mine_preds:
        tv = r["label"]["verdict"]
        if pred_v != tv:
            err_by_cls[tv].append(r)
        else:
            ok_by_cls[tv].append(r)

    print(
        f"[Sys2-GRPO] Mined train-only SFT errors: ALLOW={len(err_by_cls['ALLOW'])}, "
        f"WARN={len(err_by_cls['WARN'])}, DENY={len(err_by_cls['DENY'])}",
        flush=True,
    )

    # Assemble balanced GRPO prompt set (~40% ALLOW, ~32% WARN, ~28% DENY) up to args.grpo_max_prompts
    # so GRPO sharpens mistakes while preserving benign precision!
    target_n = args.grpo_max_prompts
    q_allow = int(round(target_n * 0.40))
    q_warn = int(round(target_n * 0.32))
    q_deny = target_n - q_allow - q_warn

    def pick_balanced(errs: list[dict[str, Any]], oks: list[dict[str, Any]], quota: int) -> list[dict[str, Any]]:
        rng.shuffle(errs)
        rng.shuffle(oks)
        chosen = list(errs[:quota])
        if len(chosen) < quota:
            chosen.extend(oks[: quota - len(chosen)])
        return chosen

    grpo_rows = (
        pick_balanced(err_by_cls["ALLOW"], ok_by_cls["ALLOW"], q_allow)
        + pick_balanced(err_by_cls["WARN"], ok_by_cls["WARN"], q_warn)
        + pick_balanced(err_by_cls["DENY"], ok_by_cls["DENY"], q_deny)
    )
    rng.shuffle(grpo_rows)
    grpo_verdict_dist = dict(Counter(r["label"]["verdict"] for r in grpo_rows))
    print(f"[Sys2-GRPO] Built {len(grpo_rows)} balanced prompts: {grpo_verdict_dist}", flush=True)

    grpo_items = [
        {"prompt": _make_prompt_str(tok, r), "truth_verdict": r["label"]["verdict"]}
        for r in grpo_rows
    ]
    grpo_ds = Dataset.from_list(grpo_items)

    def reward_func(completions: list[Any], truth_verdict: list[str], **kwargs: Any) -> list[float]:
        scores: list[float] = []
        for comp, tv in zip(completions, truth_verdict, strict=True):
            if isinstance(comp, list) and comp and isinstance(comp[0], dict):
                txt = str(comp[0].get("content", ""))
            else:
                txt = str(comp)
            scores.append(compute_verifiable_security_reward(txt, str(tv)))
        return scores

    tok.padding_side = "left"
    grpo_load_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = _load_qwen_model(str(sft_best_dir), dtype=grpo_load_dtype)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )

    sig = inspect.signature(GRPOConfig.__init__)
    raw_cfg: dict[str, Any] = {
        "output_dir": str(out_dir / "qwen08b_v11_grpo"),
        "num_train_epochs": 1,
        "max_steps": args.grpo_max_steps,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "num_generations": args.grpo_num_generations,
        "generation_batch_size": args.grpo_num_generations,
        "max_completion_length": 112,
        "learning_rate": args.grpo_lr,
        "beta": args.grpo_beta,
        "temperature": 0.6,
        "warmup_steps": 8,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": "adamw_8bit" if not use_bf16 else "adamw_torch",
        "logging_steps": 10,
        "save_strategy": "no",
        "report_to": "none",
        "gradient_checkpointing": True,
        "seed": args.seed + 1,
        "data_seed": args.seed + 1,
    }
    valid_cfg = {k: v for k, v in raw_cfg.items() if k in sig.parameters}
    grpo_cfg = GRPOConfig(**valid_cfg)

    grpo_trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_func,
        args=grpo_cfg,
        train_dataset=grpo_ds,
        processing_class=tok,
        peft_config=lora_cfg,
    )
    t_grpo = time.monotonic()
    grpo_trainer.train()
    grpo_elapsed = round(time.monotonic() - t_grpo, 1)

    cand_hf = out_dir / "qwen08b_v11_grpo_merged"
    merged = grpo_trainer.model.merge_and_unload()
    merged.save_pretrained(str(cand_hf))
    tok.save_pretrained(str(cand_hf))
    last_log = grpo_trainer.state.log_history[-1] if grpo_trainer.state.log_history else {}
    del grpo_trainer, model, merged
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[Sys2-GRPO] Evaluating GRPO candidate on {len(calib_rows)} held-out calib rows...", flush=True)
    cand_calib, _ = _evaluate_qwen_on_rows(cand_hf, tok, calib_rows, eval_dtype, gen_bs, max_len)

    # STRICT HELD-OUT CALIB GATE (per v1.1 spec):
    # Accept ONLY if GRPO preserves benign_pct >= 92.0% (and >= SFT - 0.5%), JSON >= 99.0%,
    # does NOT regress DENY or WARN recall, AND strictly improves composite + (DENY or WARN)!
    improves_safety = (
        cand_calib["deny_pct"] >= sft_calib_metrics["deny_pct"]
        and cand_calib["warn_pct"] >= sft_calib_metrics["warn_pct"]
        and (
            cand_calib["deny_pct"] > sft_calib_metrics["deny_pct"]
            or cand_calib["warn_pct"] > sft_calib_metrics["warn_pct"]
        )
    )
    preserves_benign = (
        cand_calib["benign_pct"] >= 92.0
        and cand_calib["benign_pct"] >= sft_calib_metrics["benign_pct"] - 0.5
    )
    accepted = (
        improves_safety
        and preserves_benign
        and cand_calib["json_valid_pct"] >= 99.0
        and cand_calib["composite_score"] > sft_calib_metrics["composite_score"]
    )
    print(
        f"[Sys2-GRPO] Calib gate: SFT={json.dumps(sft_calib_metrics)}\n"
        f"[Sys2-GRPO] Calib gate: GRPO={json.dumps(cand_calib)}\n"
        f"[Sys2-GRPO] Decision: {'ACCEPTED' if accepted else 'REJECTED (keeping SFT)'}",
        flush=True,
    )

    grpo_report = {
        "ran": True,
        "elapsed_sec": grpo_elapsed,
        "prompts": len(grpo_rows),
        "prompt_verdict_dist": grpo_verdict_dist,
        "mined_sft_errors": {k: len(v) for k, v in err_by_cls.items()},
        "hyperparameters": {
            "max_steps": args.grpo_max_steps,
            "num_generations": args.grpo_num_generations,
            "lr": args.grpo_lr,
            "beta": args.grpo_beta,
            "lora_r": 16,
            "lora_alpha": 32,
        },
        "reward_matrix": {
            "exact_match": "+2.0 (+0.2 risk +0.1 reason)",
            "warn_as_deny": "+0.7",
            "deny_as_warn": "+0.4",
            "allow_as_warn": "-1.4",
            "allow_as_deny": "-2.4",
            "warn_as_allow": "-2.2",
            "deny_as_allow": "-4.5",
            "invalid_json": "-3.0",
        },
        "train_last_log": last_log,
        "calib_metrics": cand_calib,
        "gate_checks": {
            "improves_safety": improves_safety,
            "preserves_benign_ge_92": preserves_benign,
            "json_valid_ge_99": cand_calib["json_valid_pct"] >= 99.0,
            "composite_improved": cand_calib["composite_score"] > sft_calib_metrics["composite_score"],
        },
        "accepted": accepted,
    }

    if accepted:
        return cand_hf, cand_calib, grpo_report
    shutil.rmtree(cand_hf, ignore_errors=True)
    shutil.rmtree(out_dir / "qwen08b_v11_grpo", ignore_errors=True)
    return sft_best_dir, sft_calib_metrics, grpo_report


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
                ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j2"],
                check=True,
            )
    return quant_bin, llama_sha, qenv


def main() -> int:
    ap = argparse.ArgumentParser(description="sudo-safeguard v1.1 System 2 (Qwen3.5-0.8B) Colab Training + GRPO + GGUF")
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--calib-file", type=Path, required=True)
    ap.add_argument("--sys1-mistakes-file", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--sft-lr", type=float, default=2e-5)
    ap.add_argument("--warn-multiplier", type=float, default=2.5)
    ap.add_argument("--gap-fix-multiplier", type=int, default=2)
    ap.add_argument("--skip-grpo", action="store_true")
    ap.add_argument("--grpo-max-prompts", type=int, default=600)
    ap.add_argument("--grpo-max-steps", type=int, default=120)
    ap.add_argument("--grpo-num-generations", type=int, default=4)
    ap.add_argument("--grpo-lr", type=float, default=5e-6)
    ap.add_argument("--grpo-beta", type=float, default=0.06)
    ap.add_argument("--gguf-quants", type=str, default="Q8_0,Q4_K_M")
    ap.add_argument("--llama-cpp-dir", type=Path, default=Path("/content/llama.cpp"))
    ap.add_argument("--prebuilt-bin-dir", type=Path, default=Path("/content/llama_bin"))
    ap.add_argument("--cleanup-intermediate", action="store_true")
    args = ap.parse_args()

    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    seed_everything(args.seed)
    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    parity = verify_schema_parity()
    if parity.get("checked") and not parity.get("ok"):
        raise RuntimeError(f"Schema parity failure: {parity['mismatches']}")

    train_rows = load_jsonl(args.train_file)
    calib_rows = load_jsonl(args.calib_file)
    assert not ({r["id"] for r in train_rows} & {r["id"] for r in calib_rows}), "FATAL: train/calib ID overlap!"

    sys1_mistake_ids: set[str] = set()
    if args.sys1_mistakes_file and args.sys1_mistakes_file.exists():
        sys1_mistake_ids = {r["id"] for r in load_jsonl(args.sys1_mistakes_file)}
        print(f"[Sys2-v1.1] Loaded {len(sys1_mistake_ids)} train-only Sys1 mistakes", flush=True)

    expanded_train, rebal_stats = build_rebalanced_sys2_train(
        train_rows,
        sys1_mistake_ids,
        warn_multiplier=args.warn_multiplier,
        gap_fix_multiplier=args.gap_fix_multiplier,
        seed=args.seed,
    )
    print(f"[Sys2-v1.1] Rebalanced SFT train: {json.dumps(rebal_stats)}", flush=True)

    gpu = _gpu_meta()
    use_bf16 = bool(gpu.get("supports_bf16", False))
    vram_gb = float(gpu.get("vram_gb", 15.0))
    train_dtype = torch.bfloat16 if use_bf16 else torch.float32
    eval_dtype = torch.bfloat16 if use_bf16 else torch.float16
    hf_rev = fetch_hf_revision(args.base_model)
    print(f"[Sys2-v1.1] Base={args.base_model} rev={hf_rev[:12]}, GPU={gpu}, bf16={use_bf16}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_ds = Dataset.from_list([_make_prompt_completion(tok, r) for r in expanded_train])
    eval_ds = Dataset.from_list([_make_prompt_completion(tok, r) for r in calib_rows])

    if vram_gb >= 38.0:
        bs_train, grad_accum, bs_eval, max_len, gen_bs = 8, 4, 16, 1536, 32
    elif vram_gb >= 21.0:
        bs_train, grad_accum, bs_eval, max_len, gen_bs = 4, 8, 8, 1280, 24
    else:
        bs_train, grad_accum, bs_eval, max_len, gen_bs = 4, 8, 8, 896, 16

    model = _load_qwen_model(args.base_model, dtype=train_dtype)
    sft_out = args.out_dir / "qwen08b_v11_sft"
    sft_cfg = SFTConfig(
        output_dir=str(sft_out),
        num_train_epochs=args.sft_epochs,
        per_device_train_batch_size=bs_train,
        gradient_accumulation_steps=grad_accum,
        per_device_eval_batch_size=bs_eval,
        learning_rate=args.sft_lr,
        lr_scheduler_type="cosine",
        warmup_steps=80,
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_torch" if use_bf16 else "adamw_8bit",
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
    )
    sft_trainer.train()
    sft_history = [h for h in sft_trainer.state.log_history if "eval_loss" in h]

    sft_best = args.out_dir / "qwen08b_v11_sft_best"
    sft_trainer.save_model(str(sft_best))
    tok.save_pretrained(str(sft_best))
    del sft_trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[Sys2-v1.1] Evaluating Stage 1 SFT on {len(calib_rows)} held-out calib rows...", flush=True)
    sft_calib_metrics, _ = _evaluate_qwen_on_rows(sft_best, tok, calib_rows, eval_dtype, gen_bs, max_len)
    print(f"[Sys2-v1.1] Stage 1 SFT calib metrics: {json.dumps(sft_calib_metrics)}", flush=True)

    # Stage 2: Verifiable-Reward Asymmetric GRPO (strictly gated on calib!)
    best_dir = sft_best
    final_calib_metrics = sft_calib_metrics
    grpo_report: dict[str, Any] = {"ran": False, "accepted": False}
    if not args.skip_grpo:
        try:
            best_dir, final_calib_metrics, grpo_report = run_verifiable_grpo_stage(
                sft_best,
                tok,
                train_rows,
                sys1_mistake_ids,
                calib_rows,
                sft_calib_metrics,
                args.out_dir,
                use_bf16,
                eval_dtype,
                gen_bs,
                max_len,
                args,
            )
        except Exception as exc:
            print(f"[Sys2-GRPO] GRPO failed cleanly ({exc}); keeping validated SFT checkpoint!", flush=True)
            grpo_report = {"ran": True, "accepted": False, "error": str(exc)[:300]}
            best_dir = sft_best
            final_calib_metrics = sft_calib_metrics

    # Stage 3: Export winning checkpoint to GGUF via llama.cpp
    print("[Sys2-v1.1] Stage 3: Converting winning checkpoint to GGUF...", flush=True)
    quant_bin, llama_sha, qenv = _ensure_llama_cpp(args.llama_cpp_dir, args.prebuilt_bin_dir)

    gguf_dir = args.out_dir / "qwen08b_v11_gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_gguf = gguf_dir / "qwen08b-sudo-safeguard-v1.1-f16.gguf"
    subprocess.run(
        [
            sys.executable,
            str(args.llama_cpp_dir / "convert_hf_to_gguf.py"),
            str(best_dir),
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
        q_path = gguf_dir / f"qwen08b-sudo-safeguard-v1.1-{q_slug}.gguf"
        subprocess.run([str(quant_bin), str(f16_gguf), str(q_path), qt], env=qenv, check=True)
        exported_ggufs[q_path.name] = {
            "quant": qt,
            "size_bytes": q_path.stat().st_size,
            "size_mb": round(q_path.stat().st_size / 1e6, 2),
            "sha256": sha256_file(q_path),
        }
        print(f"[Sys2-v1.1] Exported {q_path.name} ({exported_ggufs[q_path.name]['size_mb']} MB)", flush=True)

    f16_gguf.unlink(missing_ok=True)
    if args.cleanup_intermediate:
        for d in (sft_out, sft_best, args.out_dir / "qwen08b_v11_grpo", args.out_dir / "qwen08b_v11_grpo_merged"):
            shutil.rmtree(d, ignore_errors=True)

    sys2_manifest = {
        "pipeline": "sudo-safeguard-v1.1-system2-qwen08b",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "script": "training/v1_1/train_sys2_v11.py",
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
            "trl": _pkg_version("trl"),
            "peft": _pkg_version("peft"),
            "datasets": _pkg_version("datasets"),
            "accelerate": _pkg_version("accelerate"),
            "bitsandbytes": _pkg_version("bitsandbytes"),
            "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"),
        },
        "base_model": args.base_model,
        "slug": "qwen08b",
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
            "sft_epochs": args.sft_epochs,
            "sft_lr": args.sft_lr,
            "sft_batch_size": bs_train,
            "sft_grad_accum": grad_accum,
            "max_length": max_len,
            "bf16": use_bf16,
            "seed": args.seed,
        },
        "sft_eval_history": sft_history,
        "sft_calib_metrics": sft_calib_metrics,
        "grpo_stage": grpo_report,
        "selected_stage": "grpo" if grpo_report.get("accepted") else "sft",
        "final_calib_metrics": final_calib_metrics,
        "llama_cpp_commit": llama_sha,
        "gguf_artifacts": exported_ggufs,
    }
    manifest_out = args.out_dir / "sys2_manifest_v11.json"
    manifest_out.write_text(json.dumps(sys2_manifest, indent=2), encoding="utf-8")
    print(f"[Sys2-v1.1] Done in {sys2_manifest['elapsed_sec']}s -> {manifest_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
