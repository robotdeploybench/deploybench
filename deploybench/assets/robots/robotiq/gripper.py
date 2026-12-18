"""Shared Robotiq 2F-85 attachment geometry and actuator limits."""

# Robotiq 2F-85 (robotiq_2f85/2f85.xml) mounted on an arm flange. Measured on the Menagerie model
# (gravity off, ctrl 0 = open, 255 = closed): the pad boxes open to 85.2 mm and close to ~1 mm;
# the midpoint of the four pad boxes at full opening is 0.1308 m along +z from the gripper's
# ``base`` body (whose y axis is the closing axis), which is where the TCP goes.
MJCF = "robotiq_2f85/2f85.xml"
TCP_Z = 0.1308
RANGE = (0.0, 255.0)  # fingers_actuator ctrl (open, closed)
# Widest head the 2F-85 can take: 85 mm stroke minus the clearance the jaws need to pass around it
# (artichoke heads above ~78 mm cannot be grasped; see the evidence card).
MAX_WIDTH = 0.078


def pads(prefix: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (f"{prefix}left_pad1", f"{prefix}left_pad2"), (f"{prefix}right_pad1", f"{prefix}right_pad2")
