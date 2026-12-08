"""Reliable incremental sync from Qualia A100 to E:\\FormulationPFN over Cloudflare SSH."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(r"E:\FormulationPFN")
LOCAL_RESULTS = ROOT / "results"
LOCAL_BENCH = ROOT / "data" / "benchmarks"
SSH_OPTS = [
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=2",
]


def _run_ssh_to_file(remote_cmd: str, out_path: Path, timeout: int = 90, compress: bool = False) -> bool:
    cmd = ["ssh"] + (["-C"] if compress else []) + SSH_OPTS + ["qualia", remote_cmd]
    for attempt in range(2):
        proc = None
        try:
            with out_path.open("wb") as out_f:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out_f, stderr=subprocess.DEVNULL)
                rc = proc.wait(timeout=timeout)
            if rc == 0:
                return True
        except subprocess.TimeoutExpired:
            if proc is not None:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            print(f"[SYNC WARN] Timeout ({timeout}s) attempt {attempt + 1} for: {remote_cmd[:60]}", flush=True)
        time.sleep(2)
    return False


def _run_ssh_text(remote_cmd: str, timeout: int = 30) -> str:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        if not _run_ssh_to_file(remote_cmd, tmp_path, timeout=timeout, compress=False):
            return ""
        return tmp_path.read_text(encoding="utf-8", errors="replace")
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-checkpoints", action="store_true")
    args = ap.parse_args()

    LOCAL_RESULTS.mkdir(parents=True, exist_ok=True)
    LOCAL_BENCH.mkdir(parents=True, exist_ok=True)

    # 1. Sync all lightweight artifacts (logs, JSONs, CSVs, provenance, audits)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tar_path = Path(tmp.name)
    try:
        ok = _run_ssh_to_file(
            "cd ~/FormulationPFN && tar --warning=no-file-changed -czf - --exclude='*.pt' --exclude='*.tmp' --exclude='*.npz' --exclude='*.csv.gz' results || true",
            tar_path, timeout=45, compress=False,
        )
        if ok and tar_path.stat().st_size > 0:
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(ROOT, filter="data")
    finally:
        tar_path.unlink(missing_ok=True)

    # 2. Single metadata query for split manifests, predictions/logits, and checkpoints
    meta_out = _run_ssh_text(
        "stat -c 'SPLIT,%n,%s,%Y' /home/user/FormulationPFN/data/benchmarks/*splits*.json 2>/dev/null || true; "
        "stat -c 'DATA,%n,%s,%Y' /home/user/FormulationPFN/results/*/*.csv.gz /home/user/FormulationPFN/results/*/*.npz /home/user/FormulationPFN/results/*/*/*.csv.gz 2>/dev/null || true; "
        "stat -c 'CKPT,%n,%s,%Y' /home/user/FormulationPFN/results/*/*.pt 2>/dev/null || true",
        timeout=30,
    )

    state_path = LOCAL_RESULTS / ".sync_ckpt_state.json"
    state: dict[str, str] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    for line in meta_out.splitlines():
        parts = line.strip().split(",")
        if len(parts) != 4:
            continue
        kind, rp, sz, mt = parts
        if kind == "SPLIT":
            dst = LOCAL_BENCH / Path(rp).name
            sig = f"{sz}|{mt}"
            rel = f"data/benchmarks/{Path(rp).name}"
            if dst.exists() and state.get(rel) == sig:
                continue
            tmp_dst = dst.with_suffix(dst.suffix + ".downloading")
            t0 = time.perf_counter()
            if _run_ssh_to_file(f"cat {rp}", tmp_dst, timeout=90, compress=True):
                os.replace(tmp_dst, dst)
                state[rel] = sig
                print(f"[SYNC] Pulled {rel} ({int(sz)/1e6:.2f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)
            else:
                tmp_dst.unlink(missing_ok=True)
        elif kind == "DATA" or (kind == "CKPT" and args.include_checkpoints):
            if "pretrain_smoke" in rp:
                continue
            rel = rp.removeprefix("/home/user/FormulationPFN/")
            dst = ROOT / rel
            sig = f"{sz}|{mt}"
            if dst.exists() and state.get(rel) == sig:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_suffix(dst.suffix + ".downloading")
            t0 = time.perf_counter()
            if _run_ssh_to_file(f"cat {rp}", tmp_dst, timeout=120, compress=(kind == "CKPT")):
                os.replace(tmp_dst, dst)
                state[rel] = sig
                print(f"[SYNC] Pulled {rel} ({int(sz)/1048576:.1f} MB in {time.perf_counter()-t0:.1f}s)", flush=True)
            else:
                tmp_dst.unlink(missing_ok=True)

    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"[SYNC OK] {time.strftime('%Y-%m-%d %H:%M:%S')} -> {LOCAL_RESULTS}", flush=True)


if __name__ == "__main__":
    main()
