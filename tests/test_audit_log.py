"""Tests for tamper-evident SHA-256 hash-chained audit logging and verification."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from sudo_safeguard.audit_log import GENESIS_HASH, HashChainedAuditLog, verify_audit_log


def test_hash_chained_audit_log_create_resume_and_verify(tmp_path: Path) -> None:
    log_file = tmp_path / "decisions.jsonl"
    log = HashChainedAuditLog(log_file, fsync=False)

    e1 = log.append({"ts": "2026-01-01T00:00:01Z", "verdict": "ALLOW", "cmd": "apt-get update"})
    e2 = log.append({"ts": "2026-01-01T00:00:02Z", "verdict": "DENY", "cmd": "rm -rf /etc"})
    assert e1["prev_sha256"] == GENESIS_HASH
    assert e2["prev_sha256"] == e1["entry_sha256"]

    # Simulate daemon restart: brand-new instance must resume chain seamlessly
    log_restarted = HashChainedAuditLog(log_file, fsync=False)
    e3 = log_restarted.append({"ts": "2026-01-01T00:00:03Z", "verdict": "WARN", "cmd": "iptables -F"})
    assert e3["prev_sha256"] == e2["entry_sha256"]

    res = verify_audit_log(log_file)
    assert res.ok is True
    assert res.total_entries == 3
    assert res.head_sha256 == e3["entry_sha256"]


def test_audit_log_tamper_detection_catches_every_mutation(tmp_path: Path) -> None:
    log_file = tmp_path / "decisions.jsonl"
    log = HashChainedAuditLog(log_file, fsync=False)
    for i in range(4):
        log.append({"seq": i, "verdict": "ALLOW", "reason": f"entry {i}"})

    original_lines = log_file.read_text(encoding="utf-8").splitlines()

    # 1. Modify a field in line 2 (without recomputing hash)
    tampered_mod = list(original_lines)
    rec2 = json.loads(tampered_mod[1])
    rec2["verdict"] = "DENY"
    tampered_mod[1] = json.dumps(rec2, sort_keys=True, separators=(",", ":"))
    p_mod = tmp_path / "tampered_mod.jsonl"
    p_mod.write_text("\n".join(tampered_mod) + "\n", encoding="utf-8")
    r_mod = verify_audit_log(p_mod)
    assert r_mod.ok is False
    assert r_mod.first_error_line == 2

    # 2. Delete line 1 (breaks genesis hash check!)
    p_del_first = tmp_path / "tampered_del_first.jsonl"
    p_del_first.write_text("\n".join(original_lines[1:]) + "\n", encoding="utf-8")
    r_del_first = verify_audit_log(p_del_first)
    assert r_del_first.ok is False
    assert r_del_first.first_error_line == 1

    # 3. Delete middle line 2 (breaks chain at line 2 -> originally line 3)
    p_del_mid = tmp_path / "tampered_del_mid.jsonl"
    p_del_mid.write_text("\n".join([original_lines[0], original_lines[2], original_lines[3]]) + "\n", encoding="utf-8")
    r_del_mid = verify_audit_log(p_del_mid)
    assert r_del_mid.ok is False
    assert r_del_mid.first_error_line == 2

    # 4. Swap lines 2 and 3
    p_swap = tmp_path / "tampered_swap.jsonl"
    p_swap.write_text(
        "\n".join([original_lines[0], original_lines[2], original_lines[1], original_lines[3]]) + "\n",
        encoding="utf-8",
    )
    r_swap = verify_audit_log(p_swap)
    assert r_swap.ok is False
    assert r_swap.first_error_line == 2

    # 5. Corrupt JSON line
    p_bad_json = tmp_path / "tampered_json.jsonl"
    p_bad_json.write_text("\n".join([original_lines[0], "{corrupt"]) + "\n", encoding="utf-8")
    r_bad = verify_audit_log(p_bad_json)
    assert r_bad.ok is False
    assert r_bad.first_error_line == 2


def test_audit_log_concurrent_writes_preserve_valid_chain(tmp_path: Path) -> None:
    log_file = tmp_path / "concurrent.jsonl"
    log = HashChainedAuditLog(log_file, fsync=False)

    def _worker(tid: int) -> None:
        for i in range(10):
            log.append({"thread": tid, "i": i, "verdict": "ALLOW"})

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    res = verify_audit_log(log_file)
    assert res.ok is True
    assert res.total_entries == 80


def test_audit_log_unicode_line_separators_do_not_break_verification(tmp_path: Path) -> None:
    """Regression (#20.7): U+2028 / U+2029 in argv must not break JSONL line framing."""
    log_file = tmp_path / "unicode.jsonl"
    log = HashChainedAuditLog(log_file, fsync=False)
    log.append({"target_argv": ["echo", "hello\u2028world\u2029end"], "verdict": "ALLOW"})
    log.append({"target_argv": ["echo", "after"], "verdict": "ALLOW"})

    res = verify_audit_log(log_file)
    assert res.ok is True
    assert res.total_entries == 2


def test_audit_log_multi_instance_writers_stay_chained(tmp_path: Path) -> None:
    """Regression (#20.8): two independent HashChainedAuditLog writers must stay unbroken under flock."""
    log_file = tmp_path / "multi.jsonl"
    writer_a = HashChainedAuditLog(log_file, fsync=False)
    writer_b = HashChainedAuditLog(log_file, fsync=False)

    def _run(writer: HashChainedAuditLog, name: str) -> None:
        for i in range(15):
            writer.append({"writer": name, "seq": i, "verdict": "ALLOW"})

    t1 = threading.Thread(target=_run, args=(writer_a, "A"))
    t2 = threading.Thread(target=_run, args=(writer_b, "B"))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    res = verify_audit_log(log_file)
    assert res.ok is True
    assert res.total_entries == 30
