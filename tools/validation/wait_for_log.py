"""Wait for a milestone in one append-only run log, including existing output.

Use a fresh log per run. A match signals progress only. Check the job's exit status
and validate its output separately. Run this on the host writing the log, e.g.

    python tools/validation/wait_for_log.py runs/collect.log --contains "Verified box_packing," --timeout 180
    python tools/validation/wait_for_log.py runs/sweep.jsonl --lines 40 --timeout 600
"""

import argparse
import math
import time
from pathlib import Path


def wait(path: Path, *, marker: bytes | None, lines: int | None, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            log = path.open("rb")
            break
        except FileNotFoundError:  # A queued job may not have created its log yet.
            time.sleep(max(0, min(0.1, deadline - time.monotonic())))
    else:
        return False

    partial = b""
    count = 0
    with log:
        while time.monotonic() < deadline:
            chunk = log.read(65536)
            if not chunk:
                time.sleep(max(0, min(0.1, deadline - time.monotonic())))
            elif marker is not None:
                data = partial + chunk
                if marker in data:
                    return True
                # The marker may straddle two writes or the read buffer boundary.
                partial = data[-(len(marker) - 1) :] if len(marker) > 1 else b""
            else:
                count += chunk.count(b"\n")
                if lines is not None and count >= lines:
                    return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    goal = parser.add_mutually_exclusive_group(required=True)
    goal.add_argument("--contains", help="literal UTF-8 text")
    goal.add_argument("--lines", type=int, help="minimum number of complete lines")
    parser.add_argument("--timeout", type=float, required=True, help="seconds to wait")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.contains == "" or (args.lines is not None and args.lines <= 0):
        parser.error("provide nonempty text or a positive line count")
    marker = args.contains.encode() if args.contains else None
    if not wait(args.log, marker=marker, lines=args.lines, timeout=args.timeout):
        parser.exit(124, f"Timed out waiting for {args.log}\n")


if __name__ == "__main__":
    main()
