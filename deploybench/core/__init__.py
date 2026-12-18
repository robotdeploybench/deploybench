"""Simulator-free core: run provenance and the on-disk results format.

A run directory holds three files, all written by :class:`deploybench.core.results.RunWriter`:

``manifest.json``  what was run, with full provenance (task fingerprint, controller, protocol,
                   software versions, git commit and dirty flag, hardware, resolved config)
``events.jsonl``   one JSON object per event (holes judged, placements, spills, assists, ...)
``summary.json``   metrics computed *only* from ``events.jsonl`` by the task's pure summary
                   function, so anyone can re-derive them (``deploybench verify <run-dir>``)
"""

MODES = ("paused_world", "latency_charged", "latency_coupled")
