"""Tooling shared by every task's parameter card (``params.py``): the check against the config, the markdown table.

A card is a list ``ROWS`` of ``(group, name, field, value, unit, source, label, note)``. ``field`` is a dotted
path into the task's default config (``None`` for rows that describe something outside it); ``check_rows``
compares each such value with the code, ``markdown_table`` renders the card for the task page, and ``cli`` gives
``python -m deploybench.tasks.<task>.params [--check] [--markdown]``. Simulator-free.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Any

HEADER = ("Group", "Parameter", "Value", "Unit", "Source", "Label", "Note")


def get_field(cfg: Any, path: str) -> Any:
    """``cfg.a.b`` for the dotted ``path`` ``"a.b"``."""
    obj = cfg
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _same(code_value: Any, table_value: Any) -> bool:
    if isinstance(table_value, bool) or not isinstance(table_value, (int, float, tuple)):
        return code_value == table_value
    if isinstance(table_value, tuple):
        return len(code_value) == len(table_value) and all(
            abs(float(a) - float(b)) < 1e-9 for a, b in zip(code_value, table_value, strict=True)
        )
    return abs(float(code_value) - float(table_value)) < 1e-9


def check_rows(rows: Sequence[tuple], cfg: Any) -> int:
    """Number of rows whose table value differs from the config's (printed one per line, then a verdict)."""
    bad = 0
    for row in rows:
        field = row[2]
        if field is None:
            continue
        value = get_field(cfg, field)
        if not _same(value, row[3]):
            bad += 1
            print(f"MISMATCH {field}: table {row[3]!r} vs code {value!r}")
    print("table/code check:", "OK" if bad == 0 else f"{bad} mismatches")
    return bad


# Existing task fingerprints include the original evidence codes. Translate them only for display.
_EVIDENCE_LABELS = {
    "medido": "measured",
    "de fuente": "sourced",
    "derivado": "derived",
    "supuesto": "assumed",
    "decisión": "decision",
}


def markdown_table(rows: Sequence[tuple]) -> str:
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    for g, name, _field, v, unit, src, label, note in rows:
        label = _EVIDENCE_LABELS.get(label, label)
        lines.append(f"| {g} | {name} | {v} | {unit} | {src} | {label} | {note} |")
    return "\n".join(lines)


def cli(check: Callable[[], int], markdown: Callable[[], str], argv: list[str] | None = None) -> int:
    """The ``--check`` / ``--markdown`` command line of a card module; returns the exit code."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args(argv)
    if a.markdown:
        print(markdown())
    if a.check or not a.markdown:
        return 1 if check() else 0
    return 0
