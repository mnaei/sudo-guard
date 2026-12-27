#!/usr/bin/env python3
"""
Teacher #3 (DeepSeek-V4-Pro API) full-dataset labeling across all rows of all_raw_v1.jsonl.

Uses the exact shared teacher rubric (`TEACHER_SYSTEM_PROMPT` from training/v1_train/distill_teachers_v1.py)
and canonical user message (`format_llm_user_msg` from src/sudo_safeguard/schema.py), with:
  - temperature=0.0, max_tokens=256, response_format={"type": "json_object"}, thinking={"type": "disabled"}
  - Resumable JSONL checkpointing to .download/v1_data/teacher_deepseek_v4_pro.jsonl
  - Exponential-backoff retry so 100% of rows parse cleanly (0 errors)
  - Full provenance manifest (.download/v1_data/teacher_deepseek_manifest.json) with exact model ID,
    prompt SHA-256, DeepSeek Open Platform TOS section 4.2 citation (Apache-2.0 outputs), token usage,
    per-verdict counts, and output JSONL SHA-256.

Never hardcodes secret paths or prints API keys; accepts --api-key-file, DEEPSEEK_API_KEY_FILE,
or DEEPSEEK_API_KEY env var.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_DIR / "src"
V1_TRAIN_DIR = REPO_DIR / "training" / "v1_train"
SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (str(SRC_DIR), str(V1_TRAIN_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from distill_teachers_v1 import TEACHER_SYSTEM_PROMPT  # noqa: E402
from schema_v1 import find_pii_or_secrets  # noqa: E402
from sudo_safeguard.schema import (  # noqa: E402
    format_llm_user_msg,
    validate_verdict_response,
)

DATA_DIR = REPO_DIR / ".download" / "v1_data"
API_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL_ID = "deepseek-v4-pro"
TEACHER_KEY = "deepseek_v4_pro"
TOS_URL = "https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html"
TOS_CLAUSE = "Section 4.2 (outputs assigned to user; model training and distillation explicitly permitted)"

JSON_OBJ_RE = re.compile(r"\{[^{}]*\"verdict\"[^{}]*\}", re.S)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_api_key(api_key_file: Path | None = None) -> str:
    if api_key_file is not None:
        return api_key_file.read_text(encoding="utf-8").strip()
    env_file = os.environ.get("DEEPSEEK_API_KEY_FILE", "").strip()
    if env_file:
        return Path(env_file).read_text(encoding="utf-8").strip()
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_key
    raise RuntimeError("Provide --api-key-file, DEEPSEEK_API_KEY_FILE, or DEEPSEEK_API_KEY")


def parse_verdict_strict(content: str) -> dict[str, str]:
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    candidates = [cleaned] + [m.group(0) for m in JSON_OBJ_RE.finditer(cleaned)]
    last_err: Exception | None = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
            res = validate_verdict_response(obj)
            reason = re.sub(r"\s+", " ", res["reason"]).strip()[:180]
            if find_pii_or_secrets(reason):
                reason = "Classified according to sudo-safeguard privilege-escalation security rubric."
            res["reason"] = reason
            if res["verdict"] == "ALLOW":
                res["risk"] = "low"
            return res
        except Exception as exc:
            last_err = exc
    raise ValueError(f"Invalid verdict JSON ({last_err}): {cleaned[:140]!r}")


def label_one(
    api_key: str,
    row: dict[str, Any],
    prompt_sha: str,
    max_retries: int = 6,
) -> tuple[dict[str, Any], dict[str, int]]:
    user_msg = format_llm_user_msg(row["payload"])
    body = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 256,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }
    encoded = json.dumps(body).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(
                API_URL,
                data=encoded,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=75) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            lat_ms = round((time.monotonic() - t0) * 1000.0, 1)
            msg = raw["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            if not content:
                raise ValueError(f"empty content (finish_reason={raw['choices'][0].get('finish_reason')})")
            parsed = parse_verdict_strict(content)
            usage = raw.get("usage") or {}
            tok_stats = {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "cache_hit_tokens": int(usage.get("prompt_cache_hit_tokens", 0)),
                "cache_miss_tokens": int(usage.get("prompt_cache_miss_tokens", 0)),
            }
            rec = {
                "id": row["id"],
                "split": row.get("split", ""),
                "teacher": TEACHER_KEY,
                "model": str(raw.get("model") or MODEL_ID),
                "provider": "deepseek_open_platform_api",
                "terms_clause": TOS_CLAUSE,
                "license": "Apache-2.0",
                "spdx_license": "Apache-2.0",
                "verdict": parsed["verdict"],
                "risk": parsed["risk"],
                "reason": parsed["reason"],
                "raw_ok": True,
                "latency_ms": lat_ms,
                "prompt_sha256": prompt_sha,
            }
            return rec, tok_stats
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (401, 403):
                raise RuntimeError(f"Fatal HTTP {exc.code} authentication error (check API key)") from exc
            # Respect rate limits & transient server errors with exponential backoff
            backoff = min(30.0, (2.0 ** (attempt - 1)) * 1.2)
            time.sleep(backoff)
        except Exception as exc:
            last_exc = exc
            backoff = min(20.0, 1.2 * attempt)
            time.sleep(backoff)
    raise RuntimeError(f"Failed row {row['id']} after {max_retries} retries: {last_exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DATA_DIR / "all_raw_v1.jsonl")
    ap.add_argument("--output", type=Path, default=DATA_DIR / "teacher_deepseek_v4_pro.jsonl")
    ap.add_argument("--manifest", type=Path, default=DATA_DIR / "teacher_deepseek_manifest.json")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--api-key-file", type=Path, default=None)
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prompt_sha = sha256_text(TEACHER_SYSTEM_PROMPT)
    input_sha = sha256_file(args.input)

    # Load resumable checkpoint
    done_map: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        for ln in args.output.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if obj.get("raw_ok"):
                    done_map[obj["id"]] = obj
            except Exception:
                pass

    todo = [r for r in rows if r["id"] not in done_map]
    print(
        f"[{TEACHER_KEY}] input={args.input.name} ({len(rows)} rows) done={len(done_map)} "
        f"todo={len(todo)} workers={args.workers} prompt_sha256={prompt_sha[:12]}",
        flush=True,
    )

    totals = Counter()
    failures: list[str] = []
    t_start = time.monotonic()

    if todo:
        api_key = load_api_key(args.api_key_file)
        # Fail-fast 1-row preflight so auth/model errors abort in ~1s instead of queuing 18k tasks
        preflight_rec, preflight_tok = label_one(api_key, todo[0], prompt_sha, max_retries=2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as fout:
            fout.write(json.dumps(preflight_rec, ensure_ascii=False) + "\n")
            fout.flush()
        done_map[todo[0]["id"]] = preflight_rec
        for k, v in preflight_tok.items():
            totals[k] += v
        todo = todo[1:]
        print(f"[{TEACHER_KEY}] preflight OK (verdict={preflight_rec['verdict']}, {preflight_rec['latency_ms']}ms); launching {len(todo)} remaining rows...", flush=True)

        lock = threading.Lock()
        completed = 0
        with args.output.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(label_one, api_key, r, prompt_sha): r["id"] for r in todo}
                for fut in concurrent.futures.as_completed(futs):
                    rid = futs[fut]
                    try:
                        rec, tok_stats = fut.result()
                    except Exception as exc:
                        with lock:
                            failures.append(f"{rid}: {exc}")
                            print(f"  ERROR {rid}: {exc}", flush=True)
                        continue
                    with lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done_map[rid] = rec
                        completed += 1
                        for k, v in tok_stats.items():
                            totals[k] += v
                        if completed % 50 == 0 or completed == len(todo):
                            fout.flush()
                        if completed % 250 == 0 or completed == len(todo):
                            dt = time.monotonic() - t_start
                            rate = completed / max(dt, 0.1)
                            eta_m = (len(todo) - completed) / max(rate, 0.01) / 60.0
                            print(
                                f"[{TEACHER_KEY}] {completed}/{len(todo)} ({rate:.1f} cmd/s, "
                                f"fails={len(failures)}, cache_hit={totals['cache_hit_tokens']:,}, ETA {eta_m:.1f}m)",
                                flush=True,
                            )

    # Second pass retry for any straggler failures
    missing = [r for r in rows if r["id"] not in done_map]
    if missing:
        print(f"[{TEACHER_KEY}] retrying {len(missing)} missing rows sequentially...", flush=True)
        api_key = load_api_key(args.api_key_file)
        with args.output.open("a", encoding="utf-8") as fout:
            for r in missing:
                try:
                    rec, tok_stats = label_one(api_key, r, prompt_sha, max_retries=8)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_map[r["id"]] = rec
                    for k, v in tok_stats.items():
                        totals[k] += v
                except Exception as exc:
                    print(f"  FATAL retry {r['id']}: {exc}", flush=True)

    # Rewrite canonical deduplicated JSONL in exact input row order
    still_missing = [r["id"] for r in rows if r["id"] not in done_map]
    if still_missing:
        print(f"FATAL: {len(still_missing)} rows still unlabeled: {still_missing[:10]}", flush=True)
        return 1

    tmp_out = args.output.with_suffix(".jsonl.tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(done_map[r["id"]], ensure_ascii=False) + "\n")
    tmp_out.replace(args.output)

    out_sha = sha256_file(args.output)
    verdicts = dict(Counter(done_map[r["id"]]["verdict"] for r in rows))
    by_split = {
        sp: dict(Counter(done_map[r["id"]]["verdict"] for r in rows if r.get("split") == sp))
        for sp in ("train", "calib", "eval_standard", "eval_redteam")
    }
    lats = [float(done_map[r["id"]]["latency_ms"]) for r in rows if done_map[r["id"]].get("latency_ms")]
    mean_lat = round(sum(lats) / max(1, len(lats)), 1)

    manifest = {
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "teacher_key": TEACHER_KEY,
        "id": MODEL_ID,
        "model": MODEL_ID,
        "family": "deepseek",
        "provider": "deepseek_open_platform_api",
        "spdx_license": "Apache-2.0",
        "license": "Apache-2.0",
        "terms_url": TOS_URL,
        "terms_clause": TOS_CLAUSE,
        "input_file": args.input.name,
        "input_sha256": input_sha,
        "prompt_source": "training/v1_train/distill_teachers_v1.py:TEACHER_SYSTEM_PROMPT",
        "prompt_sha256": prompt_sha,
        "user_formatter": "src/sudo_safeguard/schema.py:format_llm_user_msg",
        "decoding": {
            "temperature": 0.0,
            "max_tokens": 256,
            "response_format": "json_object",
            "thinking": "disabled",
        },
        "rows_total": len(rows),
        "rows_labeled": len(done_map),
        "parse_ok": sum(1 for r in rows if done_map[r["id"]].get("raw_ok")),
        "parse_ok_pct": round(100.0 * sum(1 for r in rows if done_map[r["id"]].get("raw_ok")) / max(1, len(rows)), 3),
        "verdicts": verdicts,
        "verdicts_by_split": by_split,
        "mean_latency_ms": mean_lat,
        "elapsed_sec": round(time.monotonic() - t_start, 1),
        "token_usage_this_run": dict(totals),
        "output_file": args.output.name,
        "output_sha256": out_sha,
    }
    args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[{TEACHER_KEY}] COMPLETE: {len(done_map)}/{len(rows)} (100% raw_ok) | "
        f"verdicts={verdicts} | sha256={out_sha}",
        flush=True,
    )
    print(f"Wrote {args.manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
