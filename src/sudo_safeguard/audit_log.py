"""Tamper-evident SHA-256 hash-chained JSONL audit log for sudo-safeguard."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

GENESIS_HASH = "0" * 64


@dataclass
class LogVerificationResult:
    ok: bool
    total_entries: int
    head_sha256: str
    first_error_line: int | None = None
    error: str | None = None


def canonical_json_bytes(record: dict[str, Any]) -> bytes:
    """Serialize a log record deterministically for cryptographic hashing."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_entry_sha256(record_without_hash: dict[str, Any]) -> str:
    """Compute SHA-256 hex digest over a canonicalized record excluding `entry_sha256`."""
    clean = {k: v for k, v in record_without_hash.items() if k != "entry_sha256"}
    return hashlib.sha256(canonical_json_bytes(clean)).hexdigest()


def _split_lf_bytes(raw: bytes) -> list[bytes]:
    """Split raw bytes strictly on LF (0x0A), never on Unicode U+2028/U+2029 separators."""
    if not raw:
        return []
    if raw.endswith(b"\n"):
        raw = raw[:-1]
    return raw.split(b"\n")


def _read_tail_hash_from_locked_file(f: BinaryIO) -> str:
    """Read the last entry's `entry_sha256` directly from an already-locked binary fd."""
    st_size = os.fstat(f.fileno()).st_size
    if st_size == 0:
        return GENESIS_HASH

    try:
        seek_pos = max(0, st_size - 65536)
        f.seek(seek_pos)
        chunk = f.read()
        lines = [ln for ln in _split_lf_bytes(chunk) if ln.strip()]
        if not lines:
            return GENESIS_HASH
        # If the final line spanned past our 64 KiB tail window, read from start
        if seek_pos > 0 and len(lines) == 1:
            f.seek(0)
            all_lines = [ln for ln in _split_lf_bytes(f.read()) if ln.strip()]
            last_raw = all_lines[-1] if all_lines else b""
        else:
            last_raw = lines[-1]

        if not last_raw:
            return GENESIS_HASH
        parsed = json.loads(last_raw.decode("utf-8"))
        if isinstance(parsed, dict):
            entry_hash = parsed.get("entry_sha256")
            if isinstance(entry_hash, str) and len(entry_hash) == 64:
                return entry_hash
        return hashlib.sha256(last_raw).hexdigest()
    except Exception:
        f.seek(0)
        return hashlib.sha256(f.read()).hexdigest()


class HashChainedAuditLog:
    """Thread-safe and multi-process-safe append-only SHA-256 hash-chained JSONL audit log."""

    def __init__(self, log_path: Path | str, fsync: bool = True) -> None:
        self.log_path = Path(log_path)
        self.fsync = fsync
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        """Append a record chained to the on-disk tail SHA-256 under flock and return it."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.log_path.open("a+b") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    # Always read tail hash from locked fd so multiple writers/processes stay chained
                    prev_hash = _read_tail_hash_from_locked_file(f)

                    entry = {k: v for k, v in record.items() if k not in {"prev_sha256", "entry_sha256"}}
                    entry["prev_sha256"] = prev_hash
                    entry_hash = compute_entry_sha256(entry)
                    entry["entry_sha256"] = entry_hash

                    line_bytes = (
                        json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                        + "\n"
                    ).encode("utf-8")
                    f.seek(0, os.SEEK_END)
                    f.write(line_bytes)
                    f.flush()
                    if self.fsync:
                        os.fsync(f.fileno())
                    return entry
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def verify_audit_log(log_path: Path | str) -> LogVerificationResult:
    """Verify the entire SHA-256 hash chain of a sudo-safeguard JSONL audit log."""
    path = Path(log_path)
    if not path.exists():
        return LogVerificationResult(
            ok=False,
            total_entries=0,
            head_sha256=GENESIS_HASH,
            first_error_line=0,
            error=f"Audit log file not found: {path}",
        )

    expected_prev = GENESIS_HASH
    total = 0

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return LogVerificationResult(
            ok=False,
            total_entries=0,
            head_sha256=GENESIS_HASH,
            first_error_line=0,
            error=f"Cannot read audit log {path}: {exc}",
        )

    if not raw_bytes:
        return LogVerificationResult(ok=True, total_entries=0, head_sha256=GENESIS_HASH)

    # Split strictly on LF (0x0A) so Unicode U+2028/U+2029 inside JSON strings never split lines
    lines = _split_lf_bytes(raw_bytes)
    for lineno, raw_line in enumerate(lines, 1):
        if not raw_line.strip():
            return LogVerificationResult(
                ok=False,
                total_entries=total,
                head_sha256=expected_prev,
                first_error_line=lineno,
                error=f"Unexpected blank line at line {lineno}",
            )
        try:
            rec = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return LogVerificationResult(
                ok=False,
                total_entries=total,
                head_sha256=expected_prev,
                first_error_line=lineno,
                error=f"Malformed JSON at line {lineno}: {exc}",
            )

        if not isinstance(rec, dict):
            return LogVerificationResult(
                ok=False,
                total_entries=total,
                head_sha256=expected_prev,
                first_error_line=lineno,
                error=f"Line {lineno} is not a JSON object",
            )

        prev_hash = rec.get("prev_sha256")
        entry_hash = rec.get("entry_sha256")

        if prev_hash != expected_prev:
            return LogVerificationResult(
                ok=False,
                total_entries=total,
                head_sha256=expected_prev,
                first_error_line=lineno,
                error=(
                    f"Chain break at line {lineno}: expected prev_sha256={expected_prev}, "
                    f"got {prev_hash!r}"
                ),
            )

        computed = compute_entry_sha256(rec)
        if entry_hash != computed:
            return LogVerificationResult(
                ok=False,
                total_entries=total,
                head_sha256=expected_prev,
                first_error_line=lineno,
                error=(
                    f"Entry hash mismatch at line {lineno}: expected entry_sha256={computed}, "
                    f"got {entry_hash!r}"
                ),
            )

        expected_prev = computed
        total += 1

    return LogVerificationResult(ok=True, total_entries=total, head_sha256=expected_prev)
