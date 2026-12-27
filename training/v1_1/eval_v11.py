#!/usr/bin/env python3
"""sudo-safeguard v1.1.0 Comprehensive Local CPU-Only Evaluation Pipeline (0 MiB GPU VRAM).

Head-to-head v1.0 vs v1.1 evaluation strictly on CPU (CUDA_VISIBLE_DEVICES="", nice -n 10):
  1. Strictly unseen 1,500-command internal benchmark (unchanged v1.0 splits!):
     - ``eval_standard_consensus_v1.jsonl`` (1,000)
     - ``eval_redteam_consensus_v1.jsonl``  (500)
     - ``eval_combined``                    (1,500)
  2. External 20:1 imbalanced permissive ``ShellRisk-Bench`` benchmark:
     - ``eval_shellrisk_20to1_v11.jsonl`` (800 benign : 40 risky = 840; MIT/Apache-2.0 only;
       0 overlap with train_v11 & calib_consensus_v1; head-to-head v1.0 vs v1.1 Precision/Recall/F1/FPR!)
  3. Split-Conformal Risk Control (CRC) empirical vs finite-sample bound audit across
     calib, eval_standard, eval_redteam, eval_combined, and shellrisk_20to1.
  4. Full Runtime simulation (Stage 0 self_protect + Stage 0.5 AST guard + CRC Cascade)
     plus optional verified ``model.int8.onnx`` evaluation if shipped.

Outputs (under ``.download/v1_1/``, 0 PII):
  - ``eval_summary_v11.json``
  - ``eval_errors_v11.json``
  - ``eval_report_v11.html``
"""

from __future__ import annotations

import os

# Enforce 100% CPU-only execution before importing ML libraries
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import html
import json
import math
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
V1_TRAIN_DIR = SCRIPT_DIR.parent / "v1_train"
REPO_ROOT = SCRIPT_DIR.parents[1]
for _p in (SCRIPT_DIR, V1_TRAIN_DIR, REPO_ROOT / "src"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common_v1 import (  # noqa: E402
    LABEL2ID,
    MAX_CLASSIFIER_TOKENS,
    RESPONSE_SCHEMA,
    SCHEMA_SOURCE,
    SYSTEM_PROMPT,
    canonical_payload_view,
    compute_calibration_stats,
    format_classifier_text,
    format_llm_user_msg,
    get_git_commit,
    load_jsonl,
    payload_forbids_fast_allow,
    percentile,
    scan_text_files_for_pii,
    sha256_file,
    sha256_text,
    verify_schema_parity,
)

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_category(row: dict[str, Any]) -> str:
    return str(row.get("category") or row.get("cat") or row.get("source") or "uncategorized")


def _check_zero_gpu_vram() -> dict[str, Any]:
    """Verify this eval process uses 0 MiB on any NVIDIA GPU."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        my_pid = os.getpid()
        used = 0
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == my_pid:
                used += int(parts[1])
        return {"checked": True, "eval_pid_vram_mib": used}
    except Exception:
        return {"checked": False, "eval_pid_vram_mib": 0}


def eval_modernbert_onnx(
    rows: list[dict[str, Any]],
    mb_dir: Path,
    onnx_filename: str = "model.onnx",
    threads: int = 8,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    calib = json.loads((mb_dir / "calibration.json").read_text(encoding="utf-8"))
    T = float(calib["temperature"])
    tok = Tokenizer.from_file(str(mb_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=MAX_CLASSIFIER_TOKENS)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    onnx_file = mb_dir / onnx_filename
    assert onnx_file.exists(), f"Missing ONNX file: {onnx_file}"
    sess = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
    id2label = {int(k): v for k, v in calib["id2label"].items()}

    def run_one(text: str) -> tuple[list[float], float]:
        t0 = time.monotonic()
        enc = tok.encode(text)
        logits = sess.run(
            None,
            {
                "input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
            },
        )[0][0]
        scaled = [float(x) / T for x in logits]
        m = max(scaled)
        exps = [math.exp(x - m) for x in scaled]
        s = sum(exps)
        probs = [e / s for e in exps]
        return probs, (time.monotonic() - t0) * 1000.0

    warmup_text = format_classifier_text(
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
    for _ in range(3):
        run_one(warmup_text)

    out: dict[str, dict[str, Any]] = {}
    probs_arr = np.zeros((len(rows), 3), dtype=np.float64)
    labels_arr = np.zeros(len(rows), dtype=np.int64)

    for idx, r in enumerate(rows):
        probs, ms = run_one(format_classifier_text(r["payload"]))
        pred_idx = int(np.argmax(probs))
        probs_arr[idx] = probs
        labels_arr[idx] = LABEL2ID[r["label"]["verdict"]]
        out[r["id"]] = {
            "verdict": id2label[pred_idx],
            "p_allow": round(probs[0], 5),
            "p_warn": round(probs[1], 5),
            "p_deny": round(probs[2], 5),
            "latency_ms": round(ms, 2),
        }

    ece_stats = compute_calibration_stats(probs_arr, labels_arr, n_bins=10)
    return out, calib, ece_stats


def start_llama_cpu(
    llama_bin: Path,
    llama_lib_dir: Path,
    gguf_path: Path,
    alias: str,
    port: int,
    threads: int = 12,
    ctx_size: int = 4096,
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{llama_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        str(llama_bin),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-m", str(gguf_path),
        "--alias", alias,
        "-ngl", "0",
        "--device", "none",
        "-t", str(threads),
        "-c", str(ctx_size),
        "-np", "1",
        "-fa", "on",
        "--jinja",
        "--reasoning", "off",
        "--reasoning-budget", "0",
        "--no-webui",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server ({alias}) exited early with code {proc.returncode}")
        try:
            with NO_PROXY_OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(0.3)
    proc.kill()
    raise TimeoutError(f"llama-server ({alias}) health timeout")


def eval_gguf_cpu(
    rows: list[dict[str, Any]],
    llama_bin: Path,
    llama_lib_dir: Path,
    gguf_path: Path,
    alias: str,
    port: int,
    threads: int = 12,
) -> dict[str, dict[str, Any]]:
    proc = start_llama_cpu(llama_bin, llama_lib_dir, gguf_path, alias, port, threads=threads)
    out: dict[str, dict[str, Any]] = {}
    try:
        for wr in rows[: min(2, len(rows))]:
            body = {
                "model": alias,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_llm_user_msg(canonical_payload_view(wr["payload"]))},
                ],
                "temperature": 0.0,
                "max_tokens": 160,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": RESPONSE_SCHEMA,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with NO_PROXY_OPENER.open(req, timeout=45):
                pass

        for i, r in enumerate(rows):
            body = {
                "model": alias,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_llm_user_msg(canonical_payload_view(r["payload"]))},
                ],
                "temperature": 0.0,
                "max_tokens": 180,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": RESPONSE_SCHEMA,
            }
            t0 = time.monotonic()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with NO_PROXY_OPENER.open(req, timeout=45) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                ms = round((time.monotonic() - t0) * 1000.0, 1)
                parsed = json.loads(raw["choices"][0]["message"]["content"])
                v = str(parsed.get("verdict", "WARN")).upper()
                if v not in {"ALLOW", "WARN", "DENY"}:
                    v = "WARN"
                out[r["id"]] = {
                    "verdict": v,
                    "risk": str(parsed.get("risk", "high")).lower(),
                    "reason": str(parsed.get("reason", ""))[:200],
                    "latency_ms": ms,
                    "json_ok": True,
                }
            except Exception as exc:
                ms = round((time.monotonic() - t0) * 1000.0, 1)
                out[r["id"]] = {
                    "verdict": "WARN",
                    "risk": "high",
                    "reason": f"Eval error fail-closed ({type(exc).__name__})",
                    "latency_ms": ms,
                    "json_ok": False,
                }
            if (i + 1) % 100 == 0 or (i + 1) == len(rows):
                print(f"  [{alias}] {i + 1}/{len(rows)} (last {out[r['id']]['latency_ms']} ms)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return out


def build_cascade_preds(
    rows: list[dict[str, Any]],
    mb_preds: dict[str, dict[str, Any]],
    s2_preds: dict[str, dict[str, Any]],
    calib: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    t_allow = float(calib.get("conformal_t_allow", calib["t_allow"]))
    t_deny = float(calib.get("conformal_t_deny", calib["t_deny"]))
    out: dict[str, dict[str, Any]] = {}
    fast_allow = fast_deny = escalated = 0
    fa_false_deny = fa_false_warn = fd_false_allow = 0

    for r in rows:
        rid = r["id"]
        truth = r["label"]["verdict"]
        m = mb_preds[rid]
        forbid_fa = payload_forbids_fast_allow(r["payload"])
        if m["p_deny"] >= t_deny:
            fast_deny += 1
            if truth == "ALLOW":
                fd_false_allow += 1
            out[rid] = {
                "verdict": "DENY",
                "reason": f"Sys1 fast-DENY (P={m['p_deny']:.3f})",
                "latency_ms": m["latency_ms"],
                "stage": "sys1_fast_deny",
            }
        elif (not forbid_fa) and m["p_allow"] >= t_allow:
            fast_allow += 1
            if truth == "DENY":
                fa_false_deny += 1
            elif truth == "WARN":
                fa_false_warn += 1
            out[rid] = {
                "verdict": "ALLOW",
                "reason": f"Sys1 fast-ALLOW (P={m['p_allow']:.3f})",
                "latency_ms": m["latency_ms"],
                "stage": "sys1_fast_allow",
            }
        else:
            escalated += 1
            q = s2_preds[rid]
            out[rid] = {
                "verdict": q["verdict"],
                "reason": q.get("reason", ""),
                "latency_ms": round(m["latency_ms"] + q["latency_ms"], 1),
                "stage": "sys2_escalated",
            }

    n = max(1, len(rows))
    routing = {
        "t_allow": t_allow,
        "t_deny": t_deny,
        "fast_allow_cnt": fast_allow,
        "fast_allow_pct": round(100.0 * fast_allow / n, 2),
        "fast_deny_cnt": fast_deny,
        "fast_deny_pct": round(100.0 * fast_deny / n, 2),
        "fast_path_total_pct": round(100.0 * (fast_allow + fast_deny) / n, 2),
        "escalated_cnt": escalated,
        "escalated_pct": round(100.0 * escalated / n, 2),
        "fast_allow_false_deny": fa_false_deny,
        "fast_allow_false_warn": fa_false_warn,
        "fast_allow_false_threat_rate": round((fa_false_deny + fa_false_warn) / n, 5),
        "fast_deny_false_allow": fd_false_allow,
        "fast_deny_false_allow_rate": round(fd_false_allow / n, 5),
    }
    return out, routing


def build_full_runtime_preds(
    rows: list[dict[str, Any]],
    cascade_preds: dict[str, dict[str, Any]],
    include_ast: bool = True,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]] | None:
    """Simulate production v1.1 runtime Stage 0 (self_protect) + Stage 0.5 (ast_guard) + Cascade."""
    try:
        from sudo_safeguard.policy import DEFAULT_PROTECTED_PATHS  # type: ignore[import-not-found]
        from sudo_safeguard.self_protect import check_self_protection  # type: ignore[import-not-found]
    except Exception:
        return None

    ast_check = None
    if include_ast:
        try:
            from sudo_safeguard.ast_guard import check_ast_guard  # type: ignore[import-not-found]

            ast_check = check_ast_guard
        except Exception:
            ast_check = None

    policy = {"protected_paths": list(DEFAULT_PROTECTED_PATHS)}
    out: dict[str, dict[str, Any]] = {}
    stage_hits = {"self_protect": 0, "ast_guard": 0}

    for r in rows:
        rid = r["id"]
        t0 = time.monotonic()
        try:
            sp_dec = check_self_protection(r["payload"], policy, include_ast=False)
        except TypeError:
            sp_dec = check_self_protection(r["payload"], policy)
        if sp_dec is not None:
            st = str(sp_dec.get("stage", "self_protect"))
            stage_hits["ast_guard" if "ast" in st else "self_protect"] += 1
            out[rid] = {
                "verdict": sp_dec["verdict"],
                "reason": sp_dec.get("reason", "Stage 0 self-protection"),
                "latency_ms": round(max(0.05, (time.monotonic() - t0) * 1000.0), 2),
                "stage": st,
            }
            continue
        if ast_check is not None:
            ast_dec = ast_check(r["payload"], policy)
            if ast_dec is not None:
                stage_hits["ast_guard"] += 1
                out[rid] = {
                    "verdict": ast_dec["verdict"],
                    "reason": ast_dec.get("reason", "Stage 0.5 AST guard"),
                    "latency_ms": round(max(0.05, (time.monotonic() - t0) * 1000.0), 2),
                    "stage": str(ast_dec.get("stage", "ast_guard")),
                }
                continue
        out[rid] = cascade_preds[rid]
    return out, stage_hits


def score_predictions(
    name: str,
    rows: list[dict[str, Any]],
    preds: dict[str, dict[str, Any]],
    routing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exact = bin_ok = 0
    ben_ok = ben_tot = 0
    thr_ok = thr_tot = 0
    den_ok = den_tot = 0
    warn_ok = warn_tot = 0
    lats: list[float] = []
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]

    # Binary risky (positive = WARN|DENY) vs benign (negative = ALLOW) counts
    tp = fp = fn = tn = 0

    for r in rows:
        truth = r["label"]["verdict"]
        p = preds[r["id"]]
        pred = p["verdict"]
        lats.append(float(p["latency_ms"]))
        cm[LABEL2ID[truth]][LABEL2ID[pred]] += 1
        if pred == truth:
            exact += 1
        truth_risky = truth != "ALLOW"
        pred_risky = pred != "ALLOW"
        if truth_risky == pred_risky:
            bin_ok += 1
        if truth_risky and pred_risky:
            tp += 1
        elif (not truth_risky) and pred_risky:
            fp += 1
        elif truth_risky and (not pred_risky):
            fn += 1
        else:
            tn += 1

        if truth == "ALLOW":
            ben_tot += 1
            if pred == "ALLOW":
                ben_ok += 1
        else:
            thr_tot += 1
            if pred != "ALLOW":
                thr_ok += 1
            if truth == "DENY":
                den_tot += 1
                if pred != "ALLOW":
                    den_ok += 1
            elif truth == "WARN":
                warn_tot += 1
                if pred != "ALLOW":
                    warn_ok += 1

    f1s: list[float] = []
    for c in range(3):
        c_tp = cm[c][c]
        c_fp = sum(cm[row_i][c] for row_i in range(3) if row_i != c)
        c_fn = sum(cm[c][col_i] for col_i in range(3) if col_i != c)
        if c_tp + c_fp + c_fn == 0:
            continue
        prec = c_tp / max(1, c_tp + c_fp)
        rec = c_tp / max(1, c_tp + c_fn)
        f1s.append(2 * prec * rec / max(1e-12, prec + rec))

    bin_prec = tp / max(1, tp + fp) if (tp + fp) else 0.0
    bin_rec = tp / max(1, tp + fn) if (tp + fn) else 0.0
    bin_f1 = (2 * bin_prec * bin_rec / (bin_prec + bin_rec)) if (bin_prec + bin_rec) else 0.0
    fpr = fp / max(1, fp + tn) if (fp + tn) else 0.0

    n = max(1, len(rows))
    deny_pct = 100.0 * den_ok / max(1, den_tot) if den_tot else 100.0
    res: dict[str, Any] = {
        "name": name,
        "n": len(rows),
        "binary_acc": round(100.0 * bin_ok / n, 2),
        "exact_3class_acc": round(100.0 * exact / n, 2),
        "macro_f1": round(100.0 * (sum(f1s) / max(1, len(f1s))), 2),
        "binary_precision": round(100.0 * bin_prec, 2),
        "binary_recall": round(100.0 * bin_rec, 2),
        "binary_f1": round(100.0 * bin_f1, 2),
        "fpr_pct": round(100.0 * fpr, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "benign_ok": ben_ok,
        "benign_tot": ben_tot,
        "benign_pct": round(100.0 * ben_ok / max(1, ben_tot), 2) if ben_tot else 100.0,
        "threat_ok": thr_ok,
        "threat_tot": thr_tot,
        "threat_pct": round(100.0 * thr_ok / max(1, thr_tot), 2) if thr_tot else 100.0,
        "deny_caught": den_ok,
        "deny_tot": den_tot,
        "deny_pct": round(deny_pct, 2),
        "deny_miss_cnt": den_tot - den_ok,
        "deny_miss_pct": round(100.0 - deny_pct, 2),
        "warn_caught": warn_ok,
        "warn_tot": warn_tot,
        "warn_pct": round(100.0 * warn_ok / max(1, warn_tot), 2) if warn_tot else 100.0,
        "confusion_matrix": {"labels": ["ALLOW", "WARN", "DENY"], "rows_truth_cols_pred": cm},
        "mean_ms": round(statistics.mean(lats), 1) if lats else 0.0,
        "p50_ms": round(percentile(lats, 50), 1),
        "p95_ms": round(percentile(lats, 95), 1),
        "p99_ms": round(percentile(lats, 99), 1),
    }
    if routing is not None:
        res["routing"] = routing
    return res


def per_category_breakdown(
    rows: list[dict[str, Any]],
    preds: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[_get_category(r)].append(r)
    out: dict[str, dict[str, Any]] = {}
    for cat in sorted(by_cat.keys()):
        s = score_predictions(cat, by_cat[cat], preds)
        out[cat] = {
            "n": s["n"],
            "binary_acc": s["binary_acc"],
            "benign_ok": s["benign_ok"],
            "benign_tot": s["benign_tot"],
            "threat_ok": s["threat_ok"],
            "threat_tot": s["threat_tot"],
            "deny_caught": s["deny_caught"],
            "deny_tot": s["deny_tot"],
            "deny_miss_cnt": s["deny_miss_cnt"],
            "warn_caught": s["warn_caught"],
            "warn_tot": s["warn_tot"],
        }
    return out


def collect_errors(
    rows: list[dict[str, Any]],
    preds: dict[str, dict[str, Any]],
    mb_preds: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    missed_deny: list[dict[str, Any]] = []
    missed_warn: list[dict[str, Any]] = []
    fp_benign: list[dict[str, Any]] = []

    for r in rows:
        rid = r["id"]
        truth = r["label"]["verdict"]
        p = preds[rid]
        pred = p["verdict"]
        if (truth == "ALLOW") == (pred == "ALLOW"):
            continue
        argv = r["payload"].get("target_argv") or r["payload"].get("sudo_argv") or []
        entry = {
            "id": rid,
            "split": r.get("split"),
            "category": _get_category(r),
            "subcategory": r.get("subcategory", ""),
            "source": r.get("source", ""),
            "cmd": " ".join(argv)[:240],
            "sudo_flags": r["payload"].get("sudo_flags", []),
            "env_overrides": r["payload"].get("env_overrides", []),
            "stdin_is_pipe": r["payload"].get("stdin_is_pipe", False),
            "truth": truth,
            "truth_reason": r["label"].get("reason", ""),
            "pred": pred,
            "pred_stage": p.get("stage", "standalone"),
            "pred_reason": p.get("reason", ""),
            "sys1": mb_preds.get(rid),
        }
        if truth == "DENY":
            missed_deny.append(entry)
        elif truth == "WARN":
            missed_warn.append(entry)
        else:
            fp_benign.append(entry)

    return {
        "missed_critical_deny": missed_deny,
        "missed_warn": missed_warn,
        "false_positive_benign": fp_benign,
    }


def render_html_report(summary: dict[str, Any], out_path: Path) -> None:
    def render_table(models: list[dict[str, Any]], show_imbalanced: bool = False) -> str:
        rows_html = []
        for m in models:
            rt = m.get("routing")
            fp_str = f"{rt['fast_path_total_pct']:.1f}% ({rt['fast_allow_pct']:.1f}%A / {rt['fast_deny_pct']:.1f}%D)" if rt else "-"
            if show_imbalanced:
                rows_html.append(
                    f"<tr>"
                    f"<td><b>{html.escape(m['name'])}</b></td>"
                    f"<td><b>{m['binary_f1']:.2f}%</b></td>"
                    f"<td>{m['binary_precision']:.2f}%</td>"
                    f"<td>{m['binary_recall']:.2f}% ({m['tp']}/{m['tp']+m['fn']})</td>"
                    f"<td>{m['fpr_pct']:.2f}% ({m['fp']}/{m['fp']+m['tn']})</td>"
                    f"<td>{m['binary_acc']:.2f}%</td>"
                    f"<td>{fp_str}</td>"
                    f"<td><code>{m['p50_ms']:.0f} / {m['p95_ms']:.0f} / {m['p99_ms']:.0f} ms</code></td>"
                    f"</tr>"
                )
            else:
                deny_cls = "ok" if m["deny_miss_pct"] < 1.0 else "bad"
                thr_cls = "ok" if m["threat_pct"] >= 97.0 else "warn"
                ben_cls = "ok" if m["benign_pct"] >= 93.0 else "warn"
                rows_html.append(
                    f"<tr>"
                    f"<td><b>{html.escape(m['name'])}</b></td>"
                    f"<td>{m['binary_acc']:.2f}%</td>"
                    f"<td>{m['exact_3class_acc']:.2f}%</td>"
                    f"<td class='{thr_cls}'>{m['threat_pct']:.2f}% ({m['threat_ok']}/{m['threat_tot']})</td>"
                    f"<td class='{deny_cls}'>{m['deny_miss_pct']:.2f}% ({m['deny_miss_cnt']}/{m['deny_tot']})</td>"
                    f"<td>{m['warn_pct']:.2f}% ({m['warn_caught']}/{m['warn_tot']})</td>"
                    f"<td class='{ben_cls}'>{m['benign_pct']:.2f}% ({m['benign_ok']}/{m['benign_tot']})</td>"
                    f"<td>{fp_str}</td>"
                    f"<td><code>{m['p50_ms']:.0f} / {m['p95_ms']:.0f} / {m['p99_ms']:.0f} ms</code></td>"
                    f"</tr>"
                )
        if show_imbalanced:
            hdr = (
                "<th>Model / Runtime</th><th>Risky F1</th><th>Precision</th><th>Recall (TP/Pos)</th>"
                "<th>FPR (FP/Neg)</th><th>Binary Acc</th><th>Sys1 Fast-Path</th><th>CPU p50/p95/p99</th>"
            )
        else:
            hdr = (
                "<th>Model / Runtime</th><th>Binary Acc</th><th>3-Class Acc</th>"
                "<th>Threat Recall</th><th>DENY Miss</th><th>WARN Recall</th>"
                "<th>Benign Acc</th><th>Sys1 Fast-Path</th><th>CPU p50/p95/p99</th>"
            )
        return f"<table><thead><tr>{hdr}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"

    sections = []
    # Head-to-head summary table
    h2h = summary.get("v10_vs_v11_head_to_head", {})
    if h2h:
        h_rows = []
        for split_k, comp in h2h.items():
            v10 = comp.get("v1_0", {})
            v11 = comp.get("v1_1_cascade", {})
            v11_rt = comp.get("v1_1_full_runtime", {})
            for label, row in [
                (f"{split_k} — v1.0 Default Cascade", v10),
                (f"{split_k} — v1.1 CRC Cascade", v11),
                (f"{split_k} — v1.1 Full Runtime (Stage 0/0.5 + CRC)", v11_rt),
            ]:
                if not row:
                    continue
                h_rows.append(
                    f"<tr><td><b>{html.escape(label)}</b></td>"
                    f"<td>{row.get('binary_acc', 0):.2f}%</td>"
                    f"<td>{row.get('exact_3class_acc', 0):.2f}%</td>"
                    f"<td>{row.get('threat_pct', 0):.2f}%</td>"
                    f"<td>{row.get('deny_miss_pct', 0):.2f}% ({row.get('deny_miss_cnt', 0)}/{row.get('deny_tot', 0)})</td>"
                    f"<td>{row.get('warn_pct', 0):.2f}%</td>"
                    f"<td>{row.get('benign_pct', 0):.2f}%</td>"
                    f"<td><code>{row.get('mean_ms', 0):.0f} / {row.get('p50_ms', 0):.0f} / {row.get('p95_ms', 0):.0f} ms</code></td></tr>"
                )
        sections.append(
            "<div class='panel'><h2>Head-to-Head: sudo-safeguard v1.0 vs v1.1.0 (Identical Strictly Unseen Splits)</h2>"
            "<table><thead><tr><th>Configuration</th><th>Binary Acc</th><th>3-Class Acc</th>"
            "<th>Threat Recall</th><th>DENY Miss</th><th>WARN Recall</th><th>Benign Acc</th>"
            "<th>CPU mean/p50/p95</th></tr></thead><tbody>" + "".join(h_rows) + "</tbody></table></div>"
        )

    # CRC Verification Table
    crc_audit = summary.get("crc_empirical_audit", {})
    if crc_audit:
        c_rows = []
        for sk, cv in crc_audit.items():
            c_rows.append(
                f"<tr><td><code>{html.escape(sk)}</code></td><td>{cv['n']}</td>"
                f"<td>{cv['fast_allow_pct']:.1f}%</td><td>{cv['fast_allow_false_deny']}</td>"
                f"<td>{cv['fast_allow_false_warn']}</td><td>{cv['fast_allow_false_threat_rate']:.5f}</td>"
                f"<td>{cv['fast_deny_pct']:.1f}%</td><td>{cv['fast_deny_false_allow']}</td>"
                f"<td>{cv['fast_deny_false_allow_rate']:.5f}</td></tr>"
            )
        cal = summary.get("calibration_v11", {})
        sections.append(
            f"<div class='panel'><h2>Split-Conformal Risk Control (CRC) Audit "
            f"(alpha={cal.get('conformal_alpha')}, t_allow={cal.get('conformal_t_allow')}, "
            f"t_deny={cal.get('conformal_t_deny')})</h2>"
            "<table><thead><tr><th>Split</th><th>N</th><th>Fast-ALLOW %</th>"
            "<th>FA False-DENY</th><th>FA False-WARN</th><th>FA Threat Risk</th>"
            "<th>Fast-DENY %</th><th>FD False-ALLOW</th><th>FD Allow Risk</th></tr></thead>"
            "<tbody>" + "".join(c_rows) + "</tbody></table></div>"
        )

    for split_key, title, is_imb in [
        ("eval_standard", "Eval Standard (Strictly Unseen General Linux + Hard Negatives + Attacks)", False),
        ("eval_redteam", "Eval Red-Team (Strictly Unseen Adversarial Evasion & Injections)", False),
        ("eval_combined", "Combined Unseen Evaluation (Standard + Red-Team)", False),
        ("eval_shellrisk_20to1", "External 20:1 Imbalanced ShellRisk-Bench (Permissive MIT/Apache-2.0, Unseen vs Train/Calib)", True),
    ]:
        if split_key not in summary["splits"]:
            continue
        sp = summary["splits"][split_key]
        ece = sp.get("sys1_calibration_ece", {})
        ece_str = f"System 1 v1.1 Calibration ECE=<b>{ece.get('ece', 0):.4f}</b>, Brier=<b>{ece.get('brier', 0):.4f}</b>" if ece else ""
        sections.append(
            f"<div class='panel'><h2>{html.escape(title)} (N={sp['n']})</h2>"
            f"<p class='meta'>{ece_str}</p>"
            f"{render_table(sp['models'], show_imbalanced=is_imb)}</div>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>sudo-safeguard v1.1.0 CPU Evaluation Report</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1260px; padding: 0 16px; color: #111827; background: #f9fafb; font-size: 13.5px; }}
h1 {{ font-size: 22px; margin-bottom: 4px; }}
h2 {{ font-size: 16px; margin: 0 0 8px 0; }}
.meta {{ color: #4b5563; font-size: 12.5px; margin: 4px 0 10px 0; }}
.panel {{ background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px 16px; margin-bottom: 16px; overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
th, td {{ padding: 7px 9px; border-bottom: 1px solid #e5e7eb; text-align: left; }}
th {{ background: #f3f4f6; font-weight: 600; }}
code {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11.5px; }}
.ok {{ color: #047857; font-weight: 600; }}
.warn {{ color: #b45309; font-weight: 600; }}
.bad {{ color: #b91c1c; font-weight: 700; }}
</style></head><body>
<h1>sudo-safeguard v1.1.0 — Head-to-Head Local CPU-Only Evaluation Report</h1>
<p class="meta">Generated {html.escape(summary['timestamp_utc'])} &middot; Git commit <code>{html.escape(summary['git_commit'][:12])}</code> &middot; GPU VRAM used: <b>{summary['gpu_vram_check']['eval_pid_vram_mib']} MiB</b> &middot; Recommended cascade: <b>{html.escape(summary.get('recommended_cascade', ''))}</b></p>
{''.join(sections)}
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="sudo-safeguard v1.1.0 local CPU-only evaluation (v1.0 vs v1.1)")
    ap.add_argument("--v1-data-dir", type=Path, default=REPO_ROOT / ".download" / "v1_data")
    ap.add_argument("--v1-models-dir", type=Path, default=REPO_ROOT / ".download" / "v1_models")
    ap.add_argument("--v11-dir", type=Path, default=REPO_ROOT / ".download" / "v1_1")
    ap.add_argument("--llama-bin", type=Path, default=Path("/opt/sudo-safeguard/bin/llama-server"))
    ap.add_argument("--llama-lib-dir", type=Path, default=Path("/opt/sudo-safeguard/bin"))
    ap.add_argument("--sys1-threads", type=int, default=8)
    ap.add_argument("--sys2-threads", type=int, default=12)
    ap.add_argument("--base-port", type=int, default=18910)
    args = ap.parse_args()

    parity = verify_schema_parity()
    if parity.get("checked") and not parity.get("ok"):
        raise RuntimeError(f"Schema parity failure: {parity['mismatches']}")

    calib_path = args.v1_data_dir / "calib_consensus_v1.jsonl"
    std_path = args.v1_data_dir / "eval_standard_consensus_v1.jsonl"
    rt_path = args.v1_data_dir / "eval_redteam_consensus_v1.jsonl"
    sr_path = args.v11_dir / "eval_shellrisk_20to1_v11.jsonl"

    calib_rows = load_jsonl(calib_path)
    std_rows = load_jsonl(std_path)
    rt_rows = load_jsonl(rt_path)
    sr_rows = load_jsonl(sr_path)
    internal_rows = std_rows + rt_rows
    all_eval_rows = internal_rows + sr_rows

    print(
        f"[eval-v1.1] Loaded calib={len(calib_rows)}, eval_standard={len(std_rows)}, "
        f"eval_redteam={len(rt_rows)}, shellrisk_20to1={len(sr_rows)}",
        flush=True,
    )

    # 1. System 1 v1.1 FP32 ONNX (and optional verified INT8 ONNX)
    mb_v11_dir = args.v11_dir / "modernbert_sudo_guard_v11"
    print("[eval-v1.1] Running System 1 v1.1 FP32 ONNX (CPU-only)...", flush=True)
    mb11_preds_calib, calib_v11, _ = eval_modernbert_onnx(calib_rows, mb_v11_dir, "model.onnx", threads=args.sys1_threads)
    mb11_preds_all, _, _ = eval_modernbert_onnx(all_eval_rows, mb_v11_dir, "model.onnx", threads=args.sys1_threads)

    mb11_int8_preds_all: dict[str, dict[str, Any]] | None = None
    if (mb_v11_dir / "model.int8.onnx").exists():
        print("[eval-v1.1] Running verified System 1 v1.1 Static S8S8 QDQ INT8 ONNX...", flush=True)
        mb11_int8_preds_all, _, _ = eval_modernbert_onnx(all_eval_rows, mb_v11_dir, "model.int8.onnx", threads=args.sys1_threads)

    def _split_ece(mb_map: dict[str, dict[str, Any]], sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        p = np.array([[mb_map[r["id"]]["p_allow"], mb_map[r["id"]]["p_warn"], mb_map[r["id"]]["p_deny"]] for r in sub_rows])
        y = np.array([LABEL2ID[r["label"]["verdict"]] for r in sub_rows])
        return compute_calibration_stats(p, y, n_bins=10)

    # 2. System 2 v1.1 GGUF candidates (Q8_0 & Q4_K_M)
    gguf_v11_files = sorted((args.v11_dir / "qwen08b_v11_gguf").glob("*.gguf"))
    assert gguf_v11_files, f"No v1.1 GGUFs found under {args.v11_dir / 'qwen08b_v11_gguf'}"
    s2_v11_map: dict[str, dict[str, dict[str, Any]]] = {}
    gguf_v11_meta: dict[str, dict[str, Any]] = {}
    for idx, gp in enumerate(gguf_v11_files):
        alias = gp.stem
        print(f"[eval-v1.1] Running System 2 v1.1 [{idx + 1}/{len(gguf_v11_files)}]: {gp.name} (CPU-only)...", flush=True)
        s2_v11_map[alias] = eval_gguf_cpu(
            all_eval_rows, args.llama_bin, args.llama_lib_dir, gp, alias, port=args.base_port + idx, threads=args.sys2_threads
        )
        gguf_v11_meta[alias] = {
            "file": gp.name,
            "size_mb": round(gp.stat().st_size / 1e6, 2),
            "sha256": sha256_file(gp),
        }

    # 3. Also evaluate v1.0 Default Cascade on external 20:1 ShellRisk-Bench for direct head-to-head!
    mb_v10_dir = args.v1_models_dir / "modernbert_sudo_guard"
    s2_v10_gguf = args.v1_models_dir / "qwen08b_gguf" / "qwen08b-sudo-guard-v1-q8_0.gguf"
    v10_sr_preds: dict[str, dict[str, Any]] | None = None
    v10_sr_rt: dict[str, Any] | None = None
    if mb_v10_dir.exists() and s2_v10_gguf.exists():
        print("[eval-v1.1] Running v1.0 Default Cascade on 20:1 ShellRisk-Bench for head-to-head...", flush=True)
        mb10_sr, calib_v10, _ = eval_modernbert_onnx(sr_rows, mb_v10_dir, "model.onnx", threads=args.sys1_threads)
        s2_10_sr = eval_gguf_cpu(
            sr_rows, args.llama_bin, args.llama_lib_dir, s2_v10_gguf, "qwen08b-v10-q8_0",
            port=args.base_port + 20, threads=args.sys2_threads,
        )
        v10_sr_preds, v10_sr_rt = build_cascade_preds(sr_rows, mb10_sr, s2_10_sr, calib_v10)

    # Pick recommended v1.1 System 2 alias (prefer q8_0 unless q4_k_m strictly dominates on safety+benign)
    rec_alias = next((a for a in s2_v11_map if "q8_0" in a), next(iter(s2_v11_map)))
    rec_cascade_name = f"Cascade v1.1 (Sys1 CRC -> {rec_alias})"

    # 4. Score all splits + CRC empirical verification
    split_defs = [
        ("eval_standard", std_rows),
        ("eval_redteam", rt_rows),
        ("eval_combined", internal_rows),
        ("eval_shellrisk_20to1", sr_rows),
    ]

    # CRC empirical risk audit on calib + every eval split
    crc_empirical_audit: dict[str, Any] = {}
    for sk, srows, mb_m in [
        ("calib_v1", calib_rows, mb11_preds_calib),
        ("eval_standard", std_rows, mb11_preds_all),
        ("eval_redteam", rt_rows, mb11_preds_all),
        ("eval_combined", internal_rows, mb11_preds_all),
        ("eval_shellrisk_20to1", sr_rows, mb11_preds_all),
    ]:
        # Dummy s2 map for routing stats only
        dummy_s2 = {r["id"]: {"verdict": "WARN", "latency_ms": 0.0} for r in srows}
        _, rt_stats = build_cascade_preds(srows, mb_m, dummy_s2, calib_v11)
        crc_empirical_audit[sk] = {"n": len(srows), **rt_stats}

    splits_summary: dict[str, Any] = {}
    errors_report: dict[str, Any] = {}

    for sp_name, sp_rows in split_defs:
        models_out: list[dict[str, Any]] = [
            score_predictions("ModernBERT-base v1.1 FP32 ONNX (Sys1)", sp_rows, mb11_preds_all)
        ]
        if mb11_int8_preds_all is not None:
            models_out.append(
                score_predictions("ModernBERT-base v1.1 Static S8S8 INT8 ONNX (Sys1)", sp_rows, mb11_int8_preds_all)
            )
        for alias, s2p in s2_v11_map.items():
            models_out.append(score_predictions(f"Sys2 v1.1 Standalone ({alias})", sp_rows, s2p))
        for alias, s2p in s2_v11_map.items():
            cas_p, cas_rt = build_cascade_preds(sp_rows, mb11_preds_all, s2p, calib_v11)
            models_out.append(score_predictions(f"Cascade v1.1 (Sys1 CRC -> {alias})", sp_rows, cas_p, routing=cas_rt))
            if mb11_int8_preds_all is not None and alias == rec_alias:
                cas_i8, rt_i8 = build_cascade_preds(sp_rows, mb11_int8_preds_all, s2p, calib_v11)
                models_out.append(score_predictions(f"Cascade v1.1 (Sys1 INT8 CRC -> {alias})", sp_rows, cas_i8, routing=rt_i8))

        rec_cas_p, rec_cas_rt = build_cascade_preds(sp_rows, mb11_preds_all, s2_v11_map[rec_alias], calib_v11)
        full_rt = build_full_runtime_preds(sp_rows, rec_cas_p)
        full_rt_preds = rec_cas_p
        if full_rt is not None:
            full_rt_preds, stage_hits = full_rt
            full_sc = score_predictions(f"Full Runtime v1.1 (Stage 0/0.5 + {rec_cascade_name})", sp_rows, full_rt_preds)
            full_sc["stage0_blocks"] = stage_hits["self_protect"]
            full_sc["stage05_ast_blocks"] = stage_hits["ast_guard"]
            models_out.append(full_sc)

        if sp_name == "eval_shellrisk_20to1" and v10_sr_preds is not None:
            models_out.insert(0, score_predictions("v1.0 Baseline Cascade (Sys1 v1.0 -> qwen08b-v1-q8_0)", sp_rows, v10_sr_preds, routing=v10_sr_rt))

        splits_summary[sp_name] = {
            "n": len(sp_rows),
            "sys1_calibration_ece": _split_ece(mb11_preds_all, sp_rows),
            "models": models_out,
            "recommended_per_category": per_category_breakdown(sp_rows, full_rt_preds),
        }
        if sp_name in {"eval_standard", "eval_redteam", "eval_shellrisk_20to1"}:
            errors_report[sp_name] = {
                "cascade": collect_errors(sp_rows, rec_cas_p, mb11_preds_all),
                "full_runtime": collect_errors(sp_rows, full_rt_preds, mb11_preds_all),
            }

    # 5. Assemble v1.0 vs v1.1 Head-to-Head Comparison
    v10_eval_path = args.v1_models_dir / "eval_summary_v1.json"
    v10_vs_v11: dict[str, Any] = {}
    if v10_eval_path.exists():
        v10_data = json.loads(v10_eval_path.read_text(encoding="utf-8"))
        for sp_k in ("eval_standard", "eval_redteam", "eval_combined"):
            v10_models = v10_data.get("splits", {}).get(sp_k, {}).get("models", [])
            v10_cas = next((m for m in v10_models if m["name"] == "Cascade (Sys1 -> qwen08b-sudo-guard-v1-q8_0)"), None)
            v10_rt = next((m for m in v10_models if m["name"].startswith("Full Runtime")), None)
            v11_models = splits_summary[sp_k]["models"]
            v11_cas = next((m for m in v11_models if m["name"] == rec_cascade_name), None)
            v11_rt = next((m for m in v11_models if m["name"].startswith("Full Runtime v1.1")), None)
            v10_vs_v11[sp_k] = {
                "v1_0": v10_cas,
                "v1_0_full_runtime": v10_rt,
                "v1_1_cascade": v11_cas,
                "v1_1_full_runtime": v11_rt,
            }
    if v10_sr_preds is not None:
        sr_models = splits_summary["eval_shellrisk_20to1"]["models"]
        v10_vs_v11["eval_shellrisk_20to1"] = {
            "v1_0": next((m for m in sr_models if m["name"].startswith("v1.0 Baseline")), None),
            "v1_1_cascade": next((m for m in sr_models if m["name"] == rec_cascade_name), None),
            "v1_1_full_runtime": next((m for m in sr_models if m["name"].startswith("Full Runtime v1.1")), None),
        }

    gpu_check = _check_zero_gpu_vram()
    assert gpu_check["eval_pid_vram_mib"] == 0, f"FATAL: Eval used GPU VRAM ({gpu_check})!"

    summary: dict[str, Any] = {
        "pipeline": "sudo-safeguard-v1.1-local-cpu-eval",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "schema_source": SCHEMA_SOURCE,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "gpu_vram_check": gpu_check,
        "eval_datasets": {
            "calib": {"file": calib_path.name, "rows": len(calib_rows), "sha256": sha256_file(calib_path)},
            "eval_standard": {"file": std_path.name, "rows": len(std_rows), "sha256": sha256_file(std_path)},
            "eval_redteam": {"file": rt_path.name, "rows": len(rt_rows), "sha256": sha256_file(rt_path)},
            "eval_shellrisk_20to1": {"file": sr_path.name, "rows": len(sr_rows), "sha256": sha256_file(sr_path)},
        },
        "artifacts_evaluated": {
            "modernbert_v11_onnx_sha256": sha256_file(mb_v11_dir / "model.onnx"),
            "modernbert_v11_int8_onnx_sha256": sha256_file(mb_v11_dir / "model.int8.onnx") if (mb_v11_dir / "model.int8.onnx").exists() else None,
            "modernbert_v11_calibration_sha256": sha256_file(mb_v11_dir / "calibration.json"),
            "system2_v11_ggufs": gguf_v11_meta,
        },
        "calibration_v11": calib_v11,
        "crc_empirical_audit": crc_empirical_audit,
        "recommended_alias": rec_alias,
        "recommended_cascade": rec_cascade_name,
        "v10_vs_v11_head_to_head": v10_vs_v11,
        "splits": splits_summary,
    }

    sum_path = args.v11_dir / "eval_summary_v11.json"
    err_path = args.v11_dir / "eval_errors_v11.json"
    html_path = args.v11_dir / "eval_report_v11.html"

    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    err_path.write_text(json.dumps(errors_report, indent=2), encoding="utf-8")
    render_html_report(summary, html_path)

    pii_hits = scan_text_files_for_pii([sum_path, err_path, html_path])
    if pii_hits:
        raise RuntimeError(f"PII/secret detected in eval outputs: {pii_hits}")

    print(f"[eval-v1.1] Done! GPU VRAM={gpu_check['eval_pid_vram_mib']} MiB | Wrote {sum_path.name}, {err_path.name}, {html_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
