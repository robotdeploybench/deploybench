"""Shared random controller exposed under the BoxFolding-v0 controller path."""

from deploybench.tasks.common.controllers import RandomController, make_random

__all__ = ["RandomController", "make_random"]
