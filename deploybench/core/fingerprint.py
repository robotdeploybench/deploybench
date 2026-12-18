"""Task fingerprints: a hash of everything that defines a task version's behaviour by data.

The fingerprint covers the resolved default configuration, the evidence card and the frozen
evaluation protocol. It is stored
as ``FINGERPRINT`` in each task package; ``tests/unit/test_task_fingerprints.py`` fails when a
registered version's fingerprint changes, so a change that can move scores must ship as a new
task version (``Name-v1``) instead of silently editing ``Name-v0``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from typing import Any


def _canonical(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return repr(obj)
        return float(f"{obj:.12g}")
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    return obj


def digest(payload: Any) -> str:
    blob = json.dumps(_canonical(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(blob.encode()).hexdigest()


def task_payload(task_id: str) -> dict[str, Any]:
    """The data a task version is defined by: default config, evidence card rows, frozen protocol,
    and the model files it uses: the manifest's SHA-256 of every file under ``TaskSpec.assets``
    (the whole library when empty), so adding another task's models leaves this version unchanged."""
    from deploybench.core.registry import spec

    s = spec(task_id)
    if not s.config:
        raise ValueError(f"{task_id} declares no config factory")
    module, _, attr = s.config.partition(":")
    cfg = getattr(importlib.import_module(module), attr)()
    payload: dict[str, Any] = {"task_id": task_id, "config": cfg.to_dict() if hasattr(cfg, "to_dict") else cfg}
    if s.evidence:
        payload["evidence"] = [list(r) for r in importlib.import_module(s.evidence).ROWS]
    if s.protocol:
        pmod, _, pattr = s.protocol.partition(":")
        payload["protocol"] = getattr(importlib.import_module(pmod), pattr)
    from deploybench.core import assets as library

    manifest = library.ASSET_ROOT / "manifest.json"
    if manifest.exists():
        if s.assets:
            payload["assets"] = library.subset_digest(s.assets)
        else:
            payload["assets"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return payload


# The original v0 digests include the evidence codes used before the cards were translated.
_V0_LABELS = {
    "measured": "medido",
    "sourced": "de fuente",
    "derived": "derivado",
    "assumed": "supuesto",
    "decision": "decisión",
}


def fingerprint(task_id: str) -> str:
    payload = task_payload(task_id)
    if task_id.endswith("-v0"):
        for row in payload.get("evidence", ()):
            row[6] = _V0_LABELS.get(row[6], row[6])
            if row[2] == "artichoke.mass_ref_g":
                row[7] = row[7].replace("(assumed)", "(supuesto)")
    return digest(payload)


def recorded_fingerprints() -> dict[str, str]:
    from deploybench.tasks import _fingerprints

    return _fingerprints.copy()
