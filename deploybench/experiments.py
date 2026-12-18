"""Compatibility entry point for python -m deploybench.experiments."""

from deploybench.evaluation.experiments import attempts, checked, checksums, indexed, load, main, prepare, run

__all__ = ["attempts", "checked", "checksums", "indexed", "load", "main", "prepare", "run"]

if __name__ == "__main__":
    raise SystemExit(main())
