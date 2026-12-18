"""Compatibility with old Gymnasium entry points."""

from deploybench.integrations.gymnasium import DeployBenchEnv, make, register_envs

__all__ = ["DeployBenchEnv", "make", "register_envs"]
