"""System 2: Isolated CPU-only local LLM auditor via llama-server loopback HTTP."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from sudo_safeguard.policy import DEFAULT_LLAMA_BIN, DEFAULT_LLAMA_LIB, LOOPBACK_HOSTS, PolicyError
from sudo_safeguard.schema import (
    RESPONSE_SCHEMA,
    SYSTEM_PROMPT,
    format_llm_user_msg,
    validate_verdict_response,
)

# Force CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _build_no_proxy_opener() -> urllib.request.OpenerDirector:
    """Create a urllib opener that ignores HTTP_PROXY / ALL_PROXY env vars for loopback calls."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LlamaSupervisor:
    """Manages an isolated CPU-only llama-server subprocess on loopback."""

    def __init__(
        self,
        policy: dict[str, Any],
        llama_bin: Path = DEFAULT_LLAMA_BIN,
        llama_lib_dir: Path = DEFAULT_LLAMA_LIB,
    ) -> None:
        self.policy = policy
        self.llama_bin = Path(llama_bin)
        self.llama_lib_dir = Path(llama_lib_dir)
        self.proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._opener = _build_no_proxy_opener()
        self.ready = False

        host = str(self.policy.get("llm_host", "127.0.0.1"))
        if host not in LOOPBACK_HOSTS:
            raise PolicyError(f"Refusing non-loopback llm_host: {host!r}")

    @property
    def base_url(self) -> str:
        host = str(self.policy["llm_host"])
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"http://{host}:{int(self.policy['llm_port'])}"

    def start(self) -> None:
        if os.environ.get("SUDO_SAFEGUARD_EXTERNAL_LLM") == "1":
            self.ready = True
            return

        if not self.llama_bin.is_file():
            raise FileNotFoundError(f"llama-server binary not found at {self.llama_bin}")

        # Minimal sanitized environment: CPU-only, no proxy or user env leakage
        env = {
            "PATH": "/usr/bin:/bin",
            "LD_LIBRARY_PATH": str(self.llama_lib_dir),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": str(self.policy.get("llm_threads", 16)),
        }

        cmd = [
            str(self.llama_bin),
            "--host", str(self.policy["llm_host"]),
            "--port", str(int(self.policy["llm_port"])),
            "-m", str(self.policy["model_path"]),
            "--alias", str(self.policy["model_alias"]),
            "-ngl", "0",
            "--device", "none",
            "-t", str(int(self.policy.get("llm_threads", 16))),
            "-c", str(int(self.policy.get("llm_ctx_size", 4096))),
            "-np", "2",
            "-fa", "on",
            "--jinja",
            "--reasoning", "off",
            "--reasoning-budget", "0",
            "--no-webui",
        ]
        print(f"[sudo-safeguardd] starting isolated System 2 llama-server: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        self._wait_ready(timeout=120)

    def _wait_ready(self, timeout: int = 120) -> None:
        deadline = time.monotonic() + timeout
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self.proc.returncode}")
            try:
                with self._opener.open(health_url, timeout=2) as resp:
                    if resp.status == 200:
                        self.ready = True
                        print("[sudo-safeguardd] isolated System 2 llama-server is ready", flush=True)
                        return
            except Exception:
                pass
            time.sleep(0.3)
        raise TimeoutError("Timed out waiting for llama-server /health")

    def stop(self) -> None:
        with self._lock:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            self.ready = False

    def evaluate(self, req: dict[str, Any]) -> dict[str, Any]:
        """Send canonical v1.0 payload to isolated System 2 LLM and strictly validate response."""
        user_msg = format_llm_user_msg(req)
        body = {
            "model": str(self.policy["model_alias"]),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 180,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": RESPONSE_SCHEMA,
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout = float(self.policy.get("timeout_seconds", 25))
        with self._opener.open(http_req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        content = raw["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        verdict_obj = validate_verdict_response(parsed)
        return {
            "verdict": verdict_obj["verdict"],
            "risk": verdict_obj["risk"],
            "reason": verdict_obj["reason"],
            "source": f"sys2:{self.policy['model_alias']}",
            "stage": "sys2_escalated",
        }
