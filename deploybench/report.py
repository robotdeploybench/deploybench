"""Compatibility entry point for python -m deploybench.report."""

from deploybench.evaluation.cohort import TASKS, production, report
from deploybench.reporting.experiments import export, main

__all__ = ["TASKS", "export", "main", "production", "report"]

if __name__ == "__main__":
    raise SystemExit(main())
