"""Visual hardware for the fixed robot mounts."""

import mujoco


def add_socket_head(
    body: mujoco.MjsBody,
    name: str,
    pos: tuple[float, float, float],
    *,
    radius: float = 0.007,
    height: float = 0.007,
) -> None:
    """Seat a steel washer and cap screw at the local bearing surface, pointing along +z."""
    x, y, z = pos
    # The dark top inset suggests the socket without adding a mesh per screw.
    for suffix, r, bottom, top, color in (
        ("_washer", 1.23, 0.0, 0.17, (0.50, 0.53, 0.56)),
        ("", 1.0, 0.17, 0.98, (0.21, 0.23, 0.26)),
        ("_socket", 0.47, 0.98, 1.0, (0.035, 0.04, 0.045)),
    ):
        body.add_geom(
            name=name + suffix,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, y, z + height * (bottom + top) / 2],
            size=[radius * r, height * (top - bottom) / 2, 0.0],
            rgba=[*color, 1.0],
            group=2,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
