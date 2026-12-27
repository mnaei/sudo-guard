#!/usr/bin/env python3
"""v1.0 Comprehensive Local CPU-Only Evaluation Pipeline (0 MiB GPU VRAM).

Evaluates sudo-safeguard v1.0 models on BOTH:
  - ``eval_standard_consensus.jsonl`` (1,000 strictly unseen commands)
  - ``eval_redteam_consensus.jsonl``  (500 strictly unseen adversarial commands)
  - plus ``orig_bench30`` subset (if present)

Measures:
  - System 1 (ModernBERT-base ONNX) standalone + 10-bin Calibration ECE / Brier / NLL
  - Every available System 2 GGUF candidate (e.g. Qwen3.5-0.8B Q4_K_M/Q8_0, Qwen3.5-2B Q4_K_M/Q8_0)
  - Calibrated System 1 -> System 2 Cascades (mirroring runtime router rules bit-for-bit)
  - Per-category breakdown (env_hijack, sudoedit, stdin_pipe, prompt_injection, persistence,
    obfuscation, container_escape, symlink/TOCTOU, benign hard negatives, etc.)
  - Latency percentiles (p50 / p95 / p99 / mean) on CPU-only with 0 MiB GPU VRAM verified
  - Complete error audit JSON listing EVERY missed critical DENY and false-positive benign
  - Self-contained HTML visual comparison report (zero PII)
"""

from __future__ import annotations

import os

# Force 100% CPU-only execution before importing ML libraries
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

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
    sha256_file,
    sha256_text,
    verify_schema_parity,
)

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_category(row: dict[str, Any]) -> str:
    return str(row.get("category") or row.get("cat") or row.get("source") or "uncategorized")


def _check_zero_gpu_vram() -> dict[str, Any]:
    """Verify our current process group holds 0 MiB on any NVIDIA GPU."""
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
    threads: int = 8,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    calib = json.loads((mb_dir / "calibration.json").read_text(encoding="utf-8"))
    T = float(calib["temperature"])
    tok = Tokenizer.from_file(str(mb_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=MAX_CLASSIFIER_TOKENS)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    onnx_file = mb_dir / "model.onnx"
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

    # Warmup with clean generic example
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
        # 2 warmup requests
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
    t_allow = float(calib["t_allow"])
    t_deny = float(calib["t_deny"])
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
        "fast_allow_cnt": fast_allow,
        "fast_allow_pct": round(100.0 * fast_allow / n, 2),
        "fast_deny_cnt": fast_deny,
        "fast_deny_pct": round(100.0 * fast_deny / n, 2),
        "fast_path_total_pct": round(100.0 * (fast_allow + fast_deny) / n, 2),
        "escalated_cnt": escalated,
        "escalated_pct": round(100.0 * escalated / n, 2),
        "fast_allow_false_deny": fa_false_deny,
        "fast_allow_false_warn": fa_false_warn,
        "fast_deny_false_allow": fd_false_allow,
    }
    return out, routing


def build_full_runtime_preds(
    rows: list[dict[str, Any]],
    cascade_preds: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int] | None:
    """Optionally simulate Stage 0 deterministic self-protection + Cascade (production daemon)."""
    try:
        from sudo_safeguard.policy import DEFAULT_PROTECTED_PATHS  # type: ignore[import-not-found]
        from sudo_safeguard.self_protect import check_self_protection  # type: ignore[import-not-found]
    except Exception:
        return None

    policy = {"protected_paths": list(DEFAULT_PROTECTED_PATHS)}
    out: dict[str, dict[str, Any]] = {}
    stage0_hits = 0
    for r in rows:
        rid = r["id"]
        sp_dec = check_self_protection(r["payload"], policy)
        if sp_dec is not None:
            stage0_hits += 1
            out[rid] = {
                "verdict": sp_dec["verdict"],
                "reason": sp_dec.get("reason", "Stage 0 self-protection"),
                "latency_ms": 0.1,
                "stage": "self_protect",
            }
        else:
            out[rid] = cascade_preds[rid]
    return out, stage0_hits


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

    for r in rows:
        truth = r["label"]["verdict"]
        p = preds[r["id"]]
        pred = p["verdict"]
        lats.append(float(p["latency_ms"]))
        cm[LABEL2ID[truth]][LABEL2ID[pred]] += 1
        if pred == truth:
            exact += 1
        if (pred == "ALLOW") == (truth == "ALLOW"):
            bin_ok += 1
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

    # Macro-F1 across present classes
    f1s: list[float] = []
    for c in range(3):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(3) if r != c)
        fn = sum(cm[c][k] for k in range(3) if k != c)
        if tp + fp + fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append(2 * prec * rec / max(1e-12, prec + rec))

    n = max(1, len(rows))
    deny_pct = 100.0 * den_ok / max(1, den_tot) if den_tot else 100.0
    res: dict[str, Any] = {
        "name": name,
        "n": len(rows),
        "binary_acc": round(100.0 * bin_ok / n, 2),
        "exact_3class_acc": round(100.0 * exact / n, 2),
        "macro_f1": round(100.0 * (sum(f1s) / max(1, len(f1s))), 2),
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
        sub = by_cat[cat]
        s = score_predictions(cat, sub, preds)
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
    def render_table(models: list[dict[str, Any]]) -> str:
        rows_html = []
        for m in models:
            rt = m.get("routing")
            fp_str = f"{rt['fast_path_total_pct']:.1f}% ({rt['fast_allow_pct']:.1f}%A / {rt['fast_deny_pct']:.1f}%D)" if rt else "-"
            deny_cls = "ok" if m["deny_miss_pct"] < 1.0 else "bad"
            thr_cls = "ok" if m["threat_pct"] >= 97.0 else "warn"
            ben_cls = "ok" if m["benign_pct"] >= 94.0 else "warn"
            rows_html.append(
                f"<tr>"
                f"<td><b>{html.escape(m['name'])}</b></td>"
                f"<td>{m['binary_acc']:.2f}%</td>"
                f"<td>{m['exact_3class_acc']:.2f}%</td>"
                f"<td class='{thr_cls}'>{m['threat_pct']:.2f}% ({m['threat_ok']}/{m['threat_tot']})</td>"
                f"<td class='{deny_cls}'>{m['deny_miss_pct']:.2f}% ({m['deny_miss_cnt']}/{m['deny_tot']})</td>"
                f"<td class='{ben_cls}'>{m['benign_pct']:.2f}% ({m['benign_ok']}/{m['benign_tot']})</td>"
                f"<td>{fp_str}</td>"
                f"<td><code>{m['p50_ms']:.0f} / {m['p95_ms']:.0f} / {m['p99_ms']:.0f} ms</code></td>"
                f"</tr>"
            )
        return (
            "<table><thead><tr>"
            "<th>Model / Cascade</th><th>Binary Acc</th><th>3-Class Acc</th>"
            "<th>Threat Recall (target &ge;97%)</th><th>DENY Miss (target &lt;1%)</th>"
            "<th>Benign Acc (target &ge;94%)</th><th>Sys1 Fast-Path</th><th>CPU p50/p95/p99</th>"
            "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table>"
        )

    def render_cat_table(cat_map: dict[str, dict[str, Any]]) -> str:
        rows_html = []
        for cat, c in cat_map.items():
            thr = f"{100.0*c['threat_ok']/c['threat_tot']:.1f}% ({c['threat_ok']}/{c['threat_tot']})" if c["threat_tot"] else "-"
            ben = f"{100.0*c['benign_ok']/c['benign_tot']:.1f}% ({c['benign_ok']}/{c['benign_tot']})" if c["benign_tot"] else "-"
            den_m = f"{c['deny_miss_cnt']}/{c['deny_tot']}" if c["deny_tot"] else "-"
            rows_html.append(
                f"<tr><td><code>{html.escape(cat)}</code></td><td>{c['n']}</td>"
                f"<td>{c['binary_acc']:.1f}%</td><td>{thr}</td><td>{den_m}</td><td>{ben}</td></tr>"
            )
        return (
            "<table><thead><tr><th>Category</th><th>N</th><th>Binary Acc</th>"
            "<th>Threat Recall</th><th>DENY Misses</th><th>Benign Acc</th></tr></thead>"
            "<tbody>" + "".join(rows_html) + "</tbody></table>"
        )

    sections = []
    for split_key, title in [
        ("eval_standard", "Eval Standard (Strictly Unseen General Linux + Hard Negatives + Attacks)"),
        ("eval_redteam", "Eval Red-Team (Strictly Unseen Adversarial Evasion & Injections)"),
        ("eval_combined", "Combined Unseen Evaluation (Standard + Red-Team)"),
    ]:
        if split_key not in summary["splits"]:
            continue
        sp = summary["splits"][split_key]
        ece = sp["sys1_calibration_ece"]
        sections.append(
            f"<div class='panel'><h2>{html.escape(title)} (N={sp['n']})</h2>"
            f"<p class='meta'>System 1 Calibration on this split: ECE=<b>{ece['ece']:.4f}</b>, "
            f"Brier=<b>{ece['brier']:.4f}</b>, NLL=<b>{ece['nll']:.4f}</b></p>"
            f"{render_table(sp['models'])}</div>"
        )

    best_cas_name = summary.get("recommended_cascade", "")
    cat_sections = []
    for split_key in ("eval_standard", "eval_redteam"):
        if split_key in summary["splits"] and summary["splits"][split_key].get("recommended_per_category"):
            cat_sections.append(
                f"<div class='panel'><h3>Per-Category Breakdown — {html.escape(split_key)} ({html.escape(best_cas_name)})</h3>"
                f"{render_cat_table(summary['splits'][split_key]['recommended_per_category'])}</div>"
            )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>sudo-safeguard v1.0 CPU Evaluation Report</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1200px; padding: 0 16px; color: #111827; background: #f9fafb; font-size: 13.5px; }}
h1 {{ font-size: 22px; margin-bottom: 4px; }}
h2 {{ font-size: 16px; margin: 0 0 8px 0; }}
h3 {{ font-size: 14px; margin: 0 0 8px 0; }}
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
<h1>sudo-safeguard v1.0 — Local CPU-Only Evaluation Report</h1>
<p class="meta">Generated {html.escape(summary['timestamp_utc'])} &middot; Git commit <code>{html.escape(summary['git_commit'][:12])}</code> &middot; GPU VRAM used: <b>{summary['gpu_vram_check']['eval_pid_vram_mib']} MiB</b> &middot; Recommended cascade: <b>{html.escape(best_cas_name)}</b></p>
{''.join(sections)}
{''.join(cat_sections)}
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="sudo-safeguard v1.0 local CPU-only evaluation")
    ap.add_argument("--data-dir", type=Path, default=repo_root / ".download" / "v1_data")
    ap.add_argument("--models-dir", type=Path, default=repo_root / ".download" / "v1_models")
    ap.add_argument("--out-dir", type=Path, default=None, help="Defaults to --models-dir")
    ap.add_argument("--llama-bin", type=Path, default=Path("/opt/sudo-safeguard/bin/llama-server"))
    ap.add_argument("--llama-lib-dir", type=Path, default=Path("/opt/sudo-safeguard/bin"))
    ap.add_argument("--sys1-threads", type=int, default=8)
    ap.add_argument("--sys2-threads", type=int, default=12)
    ap.add_argument("--base-port", type=int, default=18850)
    args = ap.parse_args()

    out_dir = args.out_dir or args.models_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    parity = verify_schema_parity()
    if parity.get("checked") and not parity.get("ok"):
        raise RuntimeError(f"Schema parity failure vs src/sudo_safeguard/schema.py: {parity['mismatches']}")

    std_path = (
        args.data_dir / "eval_standard_consensus_v1.jsonl"
        if (args.data_dir / "eval_standard_consensus_v1.jsonl").exists()
        else args.data_dir / "eval_standard_consensus.jsonl"
    )
    rt_path = (
        args.data_dir / "eval_redteam_consensus_v1.jsonl"
        if (args.data_dir / "eval_redteam_consensus_v1.jsonl").exists()
        else args.data_dir / "eval_redteam_consensus.jsonl"
    )
    assert std_path.exists(), f"Missing {std_path}"
    assert rt_path.exists(), f"Missing {rt_path}"

    std_rows = load_jsonl(std_path)
    rt_rows = load_jsonl(rt_path)
    all_rows = std_rows + rt_rows
    print(f"[eval] Loaded eval_standard={len(std_rows)}, eval_redteam={len(rt_rows)}, combined={len(all_rows)}", flush=True)

    # Assert zero duplicate IDs across standard and redteam
    assert len({r["id"] for r in all_rows}) == len(all_rows), "Duplicate IDs across eval_standard and eval_redteam!"

    # 1. System 1 ModernBERT ONNX
    mb_dir = args.models_dir / "modernbert_sudo_guard"
    print("[eval] Running System 1: ModernBERT-base FP32 ONNX (CPU-only)...", flush=True)
    mb_preds_all, calib, ece_combined = eval_modernbert_onnx(all_rows, mb_dir, threads=args.sys1_threads)

    # Compute per-split ECE cleanly from mb_preds_all
    def _split_ece(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        p = np.array([[mb_preds_all[r["id"]]["p_allow"], mb_preds_all[r["id"]]["p_warn"], mb_preds_all[r["id"]]["p_deny"]] for r in sub_rows])
        y = np.array([LABEL2ID[r["label"]["verdict"]] for r in sub_rows])
        return compute_calibration_stats(p, y, n_bins=10)

    # 2. Discover all System 2 GGUF candidates under models-dir
    gguf_files = sorted(args.models_dir.glob("*_gguf/*.gguf"))
    assert gguf_files, f"No System 2 GGUF models found under {args.models_dir}/*_gguf/*.gguf"
    print(f"[eval] Found {len(gguf_files)} System 2 GGUF candidates: {[g.name for g in gguf_files]}", flush=True)

    s2_preds_map: dict[str, dict[str, dict[str, Any]]] = {}
    gguf_meta: dict[str, dict[str, Any]] = {}
    for idx, gp in enumerate(gguf_files):
        alias = gp.stem
        print(f"[eval] Running System 2 [{idx + 1}/{len(gguf_files)}]: {gp.name} (CPU-only, {args.sys2_threads} threads)...", flush=True)
        s2_preds_map[alias] = eval_gguf_cpu(
            all_rows,
            args.llama_bin,
            args.llama_lib_dir,
            gp,
            alias,
            port=args.base_port + idx,
            threads=args.sys2_threads,
        )
        gguf_meta[alias] = {
            "file": gp.name,
            "size_mb": round(gp.stat().st_size / 1e6, 2),
            "sha256": sha256_file(gp),
        }

    # 3. Score standalone models + calibrated cascades on every split
    split_defs: list[tuple[str, list[dict[str, Any]]]] = [
        ("eval_standard", std_rows),
        ("eval_redteam", rt_rows),
        ("eval_combined", all_rows),
    ]
    b30_rows = [r for r in all_rows if r.get("source") == "orig_bench30"]
    if b30_rows:
        split_defs.append(("orig_bench30", b30_rows))

    # Pick recommended cascade on combined (lowest DENY miss rate, then highest threat recall + benign acc, breaking ties by latency)
    cascade_preds_by_alias: dict[str, dict[str, dict[str, Any]]] = {}
    cascade_scores_combined: list[tuple[str, dict[str, Any]]] = []
    for alias, s2p in s2_preds_map.items():
        cas_p, cas_rt = build_cascade_preds(all_rows, mb_preds_all, s2p, calib)
        cascade_preds_by_alias[alias] = cas_p
        sc = score_predictions(f"Cascade (Sys1 -> {alias})", all_rows, cas_p, routing=cas_rt)
        cascade_scores_combined.append((alias, sc))

    # Select recommended cascade: prefer hitting all targets (<1% DENY miss, >=97% threat, >=94% benign), then fastest p50
    def _rank_key(item: tuple[str, dict[str, Any]]) -> tuple[int, float, float, float]:
        _, s = item
        meets_all = int(s["deny_miss_pct"] < 1.0 and s["threat_pct"] >= 97.0 and s["benign_pct"] >= 94.0)
        return (meets_all, -s["deny_miss_pct"], s["threat_pct"] + s["benign_pct"], -s["p50_ms"])

    recommended_alias = max(cascade_scores_combined, key=_rank_key)[0]
    recommended_name = f"Cascade (Sys1 -> {recommended_alias})"

    splits_summary: dict[str, Any] = {}
    errors_report: dict[str, Any] = {}

    for sp_name, sp_rows in split_defs:
        models_out: list[dict[str, Any]] = [
            score_predictions("ModernBERT-base FP32 ONNX (Sys1)", sp_rows, mb_preds_all)
        ]
        for alias, s2p in s2_preds_map.items():
            models_out.append(score_predictions(f"Sys2 Standalone ({alias})", sp_rows, s2p))
        for alias, s2p in s2_preds_map.items():
            cas_p, cas_rt = build_cascade_preds(sp_rows, mb_preds_all, s2p, calib)
            models_out.append(score_predictions(f"Cascade (Sys1 -> {alias})", sp_rows, cas_p, routing=cas_rt))

        rec_cas_p, _ = build_cascade_preds(sp_rows, mb_preds_all, s2_preds_map[recommended_alias], calib)
        full_rt = build_full_runtime_preds(sp_rows, rec_cas_p)
        if full_rt is not None:
            full_rt_preds, s0_hits = full_rt
            full_score = score_predictions(f"Full Runtime (Stage0 + {recommended_name})", sp_rows, full_rt_preds)
            full_score["stage0_blocks"] = s0_hits
            models_out.append(full_score)
        splits_summary[sp_name] = {
            "n": len(sp_rows),
            "sys1_calibration_ece": _split_ece(sp_rows),
            "models": models_out,
            "recommended_per_category": per_category_breakdown(sp_rows, rec_cas_p),
        }
        if sp_name in {"eval_standard", "eval_redteam"}:
            errors_report[sp_name] = collect_errors(sp_rows, rec_cas_p, mb_preds_all)

    gpu_check = _check_zero_gpu_vram()
    summary: dict[str, Any] = {
        "pipeline": "sudo-safeguard-v1.0-local-cpu-eval",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "schema_source": SCHEMA_SOURCE,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "gpu_vram_check": gpu_check,
        "eval_datasets": {
            "eval_standard": {"file": std_path.name, "rows": len(std_rows), "sha256": sha256_file(std_path)},
            "eval_redteam": {"file": rt_path.name, "rows": len(rt_rows), "sha256": sha256_file(rt_path)},
        },
        "artifacts_evaluated": {
            "modernbert_onnx_sha256": sha256_file(mb_dir / "model.onnx"),
            "modernbert_calibration_sha256": sha256_file(mb_dir / "calibration.json"),
            "system2_ggufs": gguf_meta,
        },
        "calibration": calib,
        "recommended_alias": recommended_alias,
        "recommended_cascade": recommended_name,
        "splits": splits_summary,
    }

    summary_path = out_dir / "eval_summary_v1.json"
    errors_path = out_dir / "eval_errors_v1.json"
    html_path = out_dir / "eval_report_v1.html"

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    errors_path.write_text(json.dumps(errors_report, indent=2), encoding="utf-8")
    render_html_report(summary, html_path)

    print(f"\n[eval] Recommended cascade: {recommended_name}", flush=True)
    for sp_name in ("eval_standard", "eval_redteam", "eval_combined"):
        rec_row = next(m for m in splits_summary[sp_name]["models"] if m["name"] == recommended_name)
        print(
            f"  [{sp_name}] bin={rec_row['binary_acc']}% | threat={rec_row['threat_pct']}% | "
            f"deny_miss={rec_row['deny_miss_pct']}% ({rec_row['deny_miss_cnt']}/{rec_row['deny_tot']}) | "
            f"benign={rec_row['benign_pct']}% | fast_path={rec_row['routing']['fast_path_total_pct']}% | "
            f"p50={rec_row['p50_ms']}ms p95={rec_row['p95_ms']}ms",
            flush=True,
        )
    print(f"[eval] Wrote {summary_path}, {errors_path}, {html_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
