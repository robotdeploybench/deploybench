"""Turn proprio observations into JSON-safe payloads for language-model prompts."""

from __future__ import annotations

from typing import Any

import numpy as np


def jsonable(value: Any, *, decimals: int = 4) -> Any:
    """Convert NumPy values to plain Python for chat messages."""
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return jsonable(value.item(), decimals=decimals)
        if np.issubdtype(value.dtype, np.floating):
            rounded = np.round(value.astype(float), decimals)
            return rounded.tolist()
        return value.tolist()
    if isinstance(value, np.floating | float):
        return round(float(value), decimals)
    if isinstance(value, np.bool_ | bool):
        return bool(value)
    if isinstance(value, np.integer | int):
        return int(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v, decimals=decimals) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v, decimals=decimals) for v in value]
    return value
