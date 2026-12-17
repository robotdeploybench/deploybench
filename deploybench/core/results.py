"""On-disk results format (schema ``deploybench.run/1``): manifest, event log, summary."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deploybench.core.provenance import hardware, software

SCHEMA = "deploybench.run/1"


@dataclass
class ControllerCard:
    """Who acted: enough to identify and re-run the controller."""

    name: str
    kind: str  # scripted | learned | human | agentic
    version: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    weights: str | None = None  # checkpoint id / hash for learned controllers


@dataclass
class Protocol:
    """How the session was run (fixed before the run)."""

    seconds: float | None  # simulated machine time
    seed: int
    latency_mode: str = "paused_world"  # paused_world | latency_charged | latency_coupled
    notes: str = ""
    timing: dict[str, Any] | None = None


@dataclass
class RunManifest:
    task_id: str
    task_fingerprint: str
    controller: ControllerCard
    protocol: Protocol
    config: dict[str, Any]
    embodiment: str | None = None  # robot card id (results are never pooled across robots)
    backend: str | None = None  # simulation backend, e.g. "mujoco" (never pooled across backends)
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    software: dict[str, Any] = field(default_factory=software)
    hardware: dict[str, Any] = field(default_factory=hardware)
    schema: str = SCHEMA


def _json_default(o: Any) -> Any:
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


class RunWriter:
    """Writes one run directory. Events are appended as they happen; the summary comes last."""

    def __init__(self, run_dir: str | Path, manifest: RunManifest):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest
        (self.dir / "manifest.json").write_text(json.dumps(asdict(manifest), indent=1, default=_json_default))
        self._events = (self.dir / "events.jsonl").open("w")

    def event(self, record: dict[str, Any]) -> None:
        self._events.write(json.dumps(record, default=_json_default) + "\n")

    def flush(self) -> None:
        self._events.flush()

    def close(self, summary: dict[str, Any]) -> Path:
        self._events.close()
        body = {"schema": SCHEMA, "run_id": self.manifest.run_id, "task_id": self.manifest.task_id, **summary}
        if self.manifest.backend is not None:
            body["backend"] = self.manifest.backend
        (self.dir / "summary.json").write_text(json.dumps(body, indent=1, default=_json_default))
        return self.dir


def read_run(run_dir: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    d = Path(run_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    events = [json.loads(line) for line in (d / "events.jsonl").read_text().splitlines() if line.strip()]
    summary_path = d / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    return manifest, events, summary
