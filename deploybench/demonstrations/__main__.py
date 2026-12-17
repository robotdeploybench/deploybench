"""Compatibility entry point for module invocations."""

import sys

from deploybench.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demos", *sys.argv[1:]]))
