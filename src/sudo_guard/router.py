"""System 1: Calibrated CPU-only ModernBERT ONNX selective-escalation router."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sudo_guard.schema import CLASSIFIER_SNIPPET_CHARS, format_classifier_text

# Force CPU-only execution before loading ONNX Runtime
os.environ["CUDA_VISIBLE_DEVICES"] = ""

_GENERIC_WARMUP_TEXT = (
    "CMD: apt-get update\n"
    "USER: ops -> root\n"
    "BIN: /usr/bin/apt-get\n"
    "FLAGS: none\n"
    "ENV: none\n"
    "STDIN_PIPE: false\n"
    "CWD: /home/ops\n"
    "TTY: /dev/pts/0\n"
    "CALLER: sudo(1)"
)


class RouterInitError(RuntimeError):
    """Raised when System 1 router is enabled by policy but fails to initialize."""


def _has_unsafe_snippet_for_fast_allow(req: dict[str, Any]) -> bool:
    """Prevent System 1 fast-ALLOW when a script snippet was truncated, symlinked, or world-writable."""
    for sc in req.get("script_snippets") or []:
        if sc.get("truncated") or sc.get("is_symlink") or sc.get("world_writable"):
            return True
        if len(str(sc.get("content", ""))) > CLASSIFIER_SNIPPET_CHARS:
            return True
    return False


def softmax_calibrated(logits: list[float] | tuple[float, ...], temperature: float) -> list[float]:
    """Compute temperature-scaled softmax probabilities safely."""
    if temperature <= 0.0:
        raise ValueError(f"Calibration temperature must be > 0, got {temperature}")
    scaled = [float(x) / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


class ModernBertRouter:
    """System 1: Calibrated CPU-only ModernBERT-base ONNX fast router."""

    def __init__(
        self,
        policy: dict[str, Any],
        infer_fn: Callable[[str], tuple[float, float, float, float]] | None = None,
    ) -> None:
        self.policy = policy
        self._infer_override = infer_fn
        self.enabled = False
        self.ready = False
        self.sess: Any = None
        self.tok: Any = None
        self.np: Any = None
        self.temperature = 1.0
        self.t_allow = float(policy.get("sys1_t_allow", 0.94))
        self.t_deny = float(policy.get("sys1_t_deny", 0.97))
        self.allow_idx = 0
        self.warn_idx = 1
        self.deny_idx = 2
        self._lock = threading.Lock()

    def start(self) -> None:
        if not self.policy.get("sys1_enabled", True):
            print("[sudo-guardd] System 1 ModernBERT disabled by policy", flush=True)
            return

        if self._infer_override is not None:
            self.enabled = True
            self.ready = True
            return

        mb_dir_str = self.policy.get("sys1_model_dir")
        if not mb_dir_str:
            raise RouterInitError("sys1_enabled is true but sys1_model_dir is not configured")

        mb_dir = Path(str(mb_dir_str))
        onnx_path = mb_dir / "model.onnx"
        tok_path = mb_dir / "tokenizer.json"
        calib_path = mb_dir / "calibration.json"

        missing = [str(p) for p in (onnx_path, tok_path, calib_path) if not p.exists()]
        if missing:
            raise RouterInitError(f"System 1 required files missing: {', '.join(missing)}")

        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer

            calib = json.loads(calib_path.read_text(encoding="utf-8"))
            self.temperature = float(calib.get("temperature", 1.0))
            if self.temperature <= 0.0:
                raise RouterInitError(f"Invalid calibration temperature: {self.temperature}")

            self.t_allow = float(self.policy.get("sys1_t_allow", calib.get("t_allow", 0.94)))
            self.t_deny = float(self.policy.get("sys1_t_deny", calib.get("t_deny", 0.97)))
            if not (0.0 < self.t_allow <= 1.0 and 0.0 < self.t_deny <= 1.0):
                raise RouterInitError(
                    f"Invalid thresholds t_allow={self.t_allow}, t_deny={self.t_deny}"
                )

            id2label = calib.get("id2label")
            if isinstance(id2label, dict):
                label2idx = {str(v).upper(): int(k) for k, v in id2label.items()}
                if {"ALLOW", "WARN", "DENY"}.issubset(label2idx):
                    self.allow_idx = label2idx["ALLOW"]
                    self.warn_idx = label2idx["WARN"]
                    self.deny_idx = label2idx["DENY"]

            tok = Tokenizer.from_file(str(tok_path))
            tok.enable_truncation(max_length=512)

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(self.policy.get("sys1_threads", 8))
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.np = np
            self.tok = tok
            self.sess = sess

            # Warmup inference using generic zero-PII sample
            t0 = time.monotonic()
            _ = self._infer_text(_GENERIC_WARMUP_TEXT)
            warm_ms = (time.monotonic() - t0) * 1000.0
            self.enabled = True
            self.ready = True
            print(
                f"[sudo-guardd] System 1 ModernBERT ONNX ready "
                f"(T={self.temperature:.4f}, t_allow={self.t_allow}, t_deny={self.t_deny}, warmup={warm_ms:.1f}ms)",
                flush=True,
            )
        except RouterInitError:
            raise
        except Exception as exc:
            raise RouterInitError(f"System 1 ModernBERT init failed: {exc}") from exc

    def _infer_text(self, text: str) -> tuple[float, float, float, float]:
        if self._infer_override is not None:
            return self._infer_override(text)

        t0 = time.monotonic()
        with self._lock:
            enc = self.tok.encode(text)
            ids = self.np.array([enc.ids], dtype=self.np.int64)
            mask = self.np.array([enc.attention_mask], dtype=self.np.int64)
            logits = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
        probs = softmax_calibrated(logits, self.temperature)
        p_allow = probs[self.allow_idx]
        p_warn = probs[self.warn_idx]
        p_deny = probs[self.deny_idx]
        ms = round((time.monotonic() - t0) * 1000.0, 1)
        return p_allow, p_warn, p_deny, ms

    def evaluate(self, req: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Return (fast_decision_or_None, sys1_telemetry_dict)."""
        if not self.enabled or not self.ready:
            return None, None
        try:
            text = format_classifier_text(req)
            p_allow, p_warn, p_deny, ms = self._infer_text(text)
            info: dict[str, Any] = {
                "p_allow": round(p_allow, 4),
                "p_warn": round(p_warn, 4),
                "p_deny": round(p_deny, 4),
                "ms": ms,
            }
            if p_deny >= self.t_deny:
                return (
                    {
                        "verdict": "DENY",
                        "risk": "critical",
                        "reason": f"High-confidence high-risk/malicious command (Sys1 P(DENY)={p_deny:.3f}).",
                        "source": "sys1:modernbert-onnx",
                        "stage": "sys1_fast_deny",
                    },
                    info,
                )
            if p_allow >= self.t_allow:
                if _has_unsafe_snippet_for_fast_allow(req):
                    info["fast_allow_suppressed"] = "unsafe_or_truncated_snippet"
                    return None, info
                return (
                    {
                        "verdict": "ALLOW",
                        "risk": "low",
                        "reason": f"High-confidence benign routine command (Sys1 P(ALLOW)={p_allow:.3f}).",
                        "source": "sys1:modernbert-onnx",
                        "stage": "sys1_fast_allow",
                    },
                    info,
                )
            return None, info
        except Exception as exc:
            print(
                f"[sudo-guardd] System 1 inference error ({exc}); escalating to System 2",
                file=sys.stderr,
                flush=True,
            )
            return None, {"error": type(exc).__name__}
