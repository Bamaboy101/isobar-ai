"""Wait for a Kaggle kernel run to finish.

Exits 0 when the status is complete (`complete`, `COMPLETE` or
`KernelWorkerStatus.COMPLETE`), 1 on any ERROR or CANCEL status, and keeps
polling otherwise. Uses the Kaggle CLI and the credentials in ~/.kaggle.

    uv run --with kaggle python kaggle/status.py bamaboy101/isobar-phase9-training
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time


def parse_status(text: str) -> str:
    """Return the bare status word, e.g. 'COMPLETE' from 'KernelWorkerStatus.COMPLETE'."""
    match = re.search(r'status\s+"?([A-Za-z_.]+)"?', text)
    word = match.group(1) if match else text.strip()
    return word.rsplit(".", 1)[-1].upper()


def classify(status: str) -> str:
    """'done', 'failed' or 'running' for a bare status word."""
    if status == "COMPLETE":
        return "done"
    if "ERROR" in status or "CANCEL" in status:
        return "failed"
    return "running"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kernel", help="owner/slug")
    parser.add_argument("--interval", type=float, default=120, help="seconds between checks")
    parser.add_argument("--timeout", type=float, default=13 * 3600, help="give up after this many seconds")
    args = parser.parse_args()
    started = time.monotonic()
    last = None
    while time.monotonic() - started < args.timeout:
        try:
            result = subprocess.run(["kaggle", "kernels", "status", args.kernel],
                                    capture_output=True, text=True, timeout=120)
            text, failed = (result.stdout + result.stderr).strip(), result.returncode != 0
        except subprocess.TimeoutExpired:
            text, failed = "no answer within 120 s", True
        if failed:
            print(f"status check failed (will retry): {text}", flush=True)
        else:
            status = parse_status(text)
            if status != last:
                print(f"{time.strftime('%H:%M:%S')} {args.kernel}: {status}", flush=True)
                last = status
            state = classify(status)
            if state == "done":
                return 0
            if state == "failed":
                return 1
        time.sleep(args.interval)
    print("timed out waiting for the kernel", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
