"""Guard the robot-specific branches of the scripted experts."""

from __future__ import annotations

from typing import Any

REFERENCE_ROBOT = "i2rt_yam_bimanual"


def require_reference_robot(env: Any, reference: str = REFERENCE_ROBOT) -> None:
    """Raise ``ValueError`` unless ``env`` was built with the reference robot (the card the experts are written for)."""
    if env.embodiment.id != reference:
        raise ValueError(
            f"the scripted expert supports only {reference}, not {env.embodiment.id} "
            "(this card has no expert yet for the task)"
        )
