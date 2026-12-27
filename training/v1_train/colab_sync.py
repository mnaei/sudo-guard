#!/usr/bin/env python3
"""Chunked Colab transfer + SHA-256 verification helper for sudo-safeguard v1.0.

Google Colab's Jupyter file transfer hits HTTP 502 on payloads > ~100 MB due to
base64 serialization limits. This utility splits archives into 48 MB chunks on
the source side, writes a SHA-256 manifest, transfers each chunk via ``colab``,
reassembles on the destination, and asserts exact SHA-256 identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_checked(cmd: list[str], stdin_text: str | None = None) -> str:
    proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def colab_exec_code(session: str, code: str, timeout: int = 300) -> str:
    return run_checked(["colab", "exec", "-s", session, "--timeout", str(timeout)], stdin_text=code)


def chunked_download(
    session: str,
    remote_path: str,
    local_dest: Path,
    chunk_mb: int = 48,
    work_remote: str = "/tmp/sg_dl_chunks",
) -> str:
    """Split remote_path on Colab into chunk_mb pieces, download, reassemble & verify SHA-256."""
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir_local = local_dest.parent / f".{local_dest.name}.chunks"
    chunk_dir_local.mkdir(parents=True, exist_ok=True)

    prep_code = f"""
import hashlib, json, subprocess
from pathlib import Path

src = Path({remote_path!r})
assert src.exists(), f"Missing remote file: {{src}}"
out_dir = Path({work_remote!r})
subprocess.run(["rm", "-rf", str(out_dir)], check=True)
out_dir.mkdir(parents=True, exist_ok=True)

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

full_sha = sha256(src)
size_bytes = src.stat().st_size
subprocess.run(["split", "-b", "{chunk_mb}M", "-d", "-a", "4", str(src), str(out_dir / "part_")], check=True)
parts = sorted(out_dir.glob("part_*"))
manifest = {{
    "remote_path": str(src),
    "size_bytes": size_bytes,
    "sha256": full_sha,
    "parts": [{{"name": p.name, "size_bytes": p.stat().st_size, "sha256": sha256(p)}} for p in parts],
}}
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps({{"parts": len(parts), "size_mb": round(size_bytes/1e6, 2), "sha256": full_sha}}))
"""
    print(f"[colab_sync] Preparing {chunk_mb} MB chunks for {remote_path} on session '{session}'...", flush=True)
    out = colab_exec_code(session, prep_code, timeout=600)
    print(f"[colab_sync] Remote prep: {out.strip()}", flush=True)

    manifest_local = chunk_dir_local / "manifest.json"
    run_checked(["colab", "download", "-s", session, f"{work_remote}/manifest.json", str(manifest_local)])
    manifest = json.loads(manifest_local.read_text(encoding="utf-8"))

    for idx, part in enumerate(manifest["parts"], 1):
        pname = part["name"]
        p_local = chunk_dir_local / pname
        expected = part["sha256"]
        if p_local.exists() and sha256_file(p_local) == expected:
            print(f"[colab_sync] [{idx}/{len(manifest['parts'])}] {pname} cached OK", flush=True)
            continue
        for attempt in range(1, 4):
            try:
                run_checked(["colab", "download", "-s", session, f"{work_remote}/{pname}", str(p_local)])
                got = sha256_file(p_local)
                if got != expected:
                    raise RuntimeError(f"SHA mismatch on {pname}: expected {expected}, got {got}")
                print(
                    f"[colab_sync] [{idx}/{len(manifest['parts'])}] {pname} "
                    f"({part['size_bytes']/1e6:.1f} MB) verified",
                    flush=True,
                )
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                print(f"[colab_sync] retry {attempt}/3 for {pname}: {exc}", flush=True)

    with local_dest.open("wb") as fout:
        for part in manifest["parts"]:
            with (chunk_dir_local / part["name"]).open("rb") as fin:
                while True:
                    buf = fin.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(buf)

    final_sha = sha256_file(local_dest)
    if final_sha != manifest["sha256"]:
        raise RuntimeError(
            f"Final SHA-256 mismatch on {local_dest}: expected {manifest['sha256']}, got {final_sha}"
        )
    print(f"[colab_sync] Reassembled {local_dest} ({local_dest.stat().st_size/1e6:.1f} MB) SHA-256={final_sha} OK", flush=True)

    # Cleanup local chunks and remote temp chunks
    for p in chunk_dir_local.iterdir():
        p.unlink(missing_ok=True)
    chunk_dir_local.rmdir()
    try:
        subprocess.run(
            ["colab", "exec", "-s", session, "--timeout", "30"],
            input=f"import shutil; shutil.rmtree({work_remote!r}, ignore_errors=True)\n",
            text=True,
            timeout=40,
            check=False,
        )
    except Exception:
        pass
    return final_sha


def chunked_upload(
    session: str,
    local_path: Path,
    remote_dest: str,
    chunk_mb: int = 40,
    work_remote: str = "/tmp/sg_ul_chunks",
) -> str:
    """Upload local_path to Colab in chunk_mb pieces (or directly if small) and verify SHA-256."""
    assert local_path.exists(), f"Missing local file: {local_path}"
    full_sha = sha256_file(local_path)
    size_bytes = local_path.stat().st_size

    if size_bytes <= chunk_mb * 1024 * 1024:
        run_checked(["colab", "upload", "-s", session, str(local_path), remote_dest])
        verify_code = (
            f"import hashlib; from pathlib import Path; p=Path({remote_dest!r}); "
            "h=hashlib.sha256(p.read_bytes()).hexdigest(); print(h); "
            f"assert h=={full_sha!r}\n"
        )
        colab_exec_code(session, verify_code, timeout=120)
        print(f"[colab_sync] Uploaded {local_path.name} ({size_bytes/1e6:.1f} MB) SHA-256={full_sha} OK", flush=True)
        return full_sha

    tmp_dir = local_path.parent / f".{local_path.name}.ul_chunks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    run_checked(["split", "-b", f"{chunk_mb}M", "-d", "-a", "4", str(local_path), str(tmp_dir / "part_")])
    parts = sorted(tmp_dir.glob("part_*"))

    colab_exec_code(
        session,
        f"import os, shutil; shutil.rmtree({work_remote!r}, ignore_errors=True); os.makedirs({work_remote!r}, exist_ok=True)\n",
        timeout=60,
    )
    for idx, p in enumerate(parts, 1):
        run_checked(["colab", "upload", "-s", session, str(p), f"{work_remote}/{p.name}"])
        print(f"[colab_sync] Uploaded chunk {idx}/{len(parts)}: {p.name}", flush=True)

    reassemble_code = f"""
import hashlib, shutil
from pathlib import Path
dst = Path({remote_dest!r})
dst.parent.mkdir(parents=True, exist_ok=True)
parts = sorted(Path({work_remote!r}).glob("part_*"))
h = hashlib.sha256()
with dst.open("wb") as fout:
    for p in parts:
        data = p.read_bytes()
        h.update(data)
        fout.write(data)
got = h.hexdigest()
assert got == {full_sha!r}, f"SHA mismatch: expected {full_sha}, got {{got}}"
shutil.rmtree({work_remote!r}, ignore_errors=True)
print("UPLOAD_OK", got)
"""
    colab_exec_code(session, reassemble_code, timeout=300)
    for p in tmp_dir.iterdir():
        p.unlink(missing_ok=True)
    tmp_dir.rmdir()
    print(f"[colab_sync] Chunked upload complete: {remote_dest} SHA-256={full_sha} OK", flush=True)
    return full_sha


def main() -> int:
    ap = argparse.ArgumentParser(description="Chunked SHA-256 verified Colab file transfer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download")
    dl.add_argument("-s", "--session", required=True)
    dl.add_argument("remote_path")
    dl.add_argument("local_dest", type=Path)
    dl.add_argument("--chunk-mb", type=int, default=48)

    ul = sub.add_parser("upload")
    ul.add_argument("-s", "--session", required=True)
    ul.add_argument("local_path", type=Path)
    ul.add_argument("remote_dest")
    ul.add_argument("--chunk-mb", type=int, default=40)

    args = ap.parse_args()
    if args.cmd == "download":
        chunked_download(args.session, args.remote_path, args.local_dest, chunk_mb=args.chunk_mb)
    else:
        chunked_upload(args.session, args.local_path, args.remote_dest, chunk_mb=args.chunk_mb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
