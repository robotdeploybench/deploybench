"""Simulation interface for policies that emit chunks of joint targets."""

from abc import ABC, abstractmethod


class InvalidCommand(ValueError):
    """A model responded, but its proposed control chunk cannot be applied."""


class JointControl(ABC):
    """One binding per environment, recreated on episode reset."""

    cameras: dict[str, str]

    @abstractmethod
    def __init__(self, env, *, optional_wrists=False):
        """Validate the scene, select cameras and enable joint position control."""

    @abstractmethod
    def state(self, obs):
        """Return a detached vector of measured joints and gripper openings."""

    @staticmethod
    @abstractmethod
    def targets(rows, hz):
        """Convert native model outputs to one simulation command per tick."""
