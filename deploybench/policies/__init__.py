import tomllib
from pathlib import Path

with Path(__file__).with_name("checkpoints.toml").open("rb") as _file:
    CHECKPOINTS = tomllib.load(_file)


class InvalidCommand(ValueError):
    """A model responded, but its proposed control chunk cannot be applied."""
