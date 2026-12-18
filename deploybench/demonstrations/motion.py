"""Online adaptation of OCBench's curved Cartesian transfers for feedback experts."""

import numpy as np


class CurvedTransfers:
    """Sample one smooth lateral/lift excursion per sustained horizontal motion."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.min_step = 0.002
        self.offset_limit = 0.001
        self.span = 0.12
        self.previous = None

    def __call__(self, action):
        rows = np.asarray(action, dtype=float).reshape(-1, 8).copy()
        if self.previous is None:
            self.travel = np.zeros((len(rows), 2))
            self.offset = np.zeros((len(rows), 3))
            self.curves = [None] * len(rows)
        else:
            for i, delta in enumerate(rows - self.previous):
                self._advance(i, delta)
        self.previous = rows.copy()
        rows[:, :3] += self.offset
        return rows.ravel()

    def _advance(self, i, delta):
        # Leave precision approaches, grasp changes and stops to the feedback controller.
        distance = np.linalg.norm(delta[:2])
        if distance < self.min_step or abs(delta[2]) > distance or abs(delta[-1]) > 0.01:
            self.travel[i] = 0
            self.curves[i] = None
        else:
            self.travel[i] += delta[:2]
            length = np.linalg.norm(self.travel[i])
            if length > 0.05 and self.curves[i] is None:
                self.curves[i] = self._sample(self.travel[i] / length), 0.0
        target = np.zeros(3)
        if self.curves[i] is not None:
            points, u = self.curves[i]
            u = min(1.0, u + distance / self.span)
            self.curves[i] = points, u
            target = self._interpolate(points, u)
        self.offset[i] += np.clip(target - self.offset[i], -self.offset_limit, self.offset_limit)

    def _sample(self, forward):
        x, y = forward
        side = np.array([-y, x]) * self.rng.choice([-1, 1])
        points = np.empty((2, 3))
        points[:, :2] = side * self.rng.uniform(0.7, 1.2, (2, 1)) * 0.004
        points[:, 2] = self.rng.uniform(0, 0.003, 2)
        return points

    @staticmethod
    def _interpolate(points, u):
        t = u**3 * (10 - 15 * u + 6 * u * u)
        return 3 * t * (1 - t) * ((1 - t) * points[0] + t * points[1])


class WaypointTransfers(CurvedTransfers):
    """OCBench-style Hermite waypoints for the free portion of online transfers.

    The feedback expert supplies the nominal path. A seeded longitudinal offset
    varies progress along it without shifting the clock or delaying a grasp.
    """

    def __init__(self, seed, fps):
        super().__init__(seed)
        self.min_step = 0.06 / fps
        self.offset_limit = 0.03 / fps
        self.duration_scale = self.rng.uniform(0.9, 1.1)
        self.span = 0.12 * self.duration_scale

    def _sample(self, forward):
        side = np.array([-forward[1], forward[0]])
        lateral = self.rng.choice([-1, 1]) * self.rng.uniform(0.002, 0.004)
        along = (1 - self.duration_scale) * 0.03
        return np.r_[lateral * side + along * forward, self.rng.uniform(0, 0.003)]

    @staticmethod
    def _interpolate(waypoint, u):
        # Two cubic Hermite spans with zero offset velocity at their join and endpoints.
        t = 1 - abs(2 * u - 1)
        return waypoint * t * t * (3 - 2 * t)


class SplineTransfers(WaypointTransfers):
    """Two interior offsets, connected with shared Hermite tangents as in OCBench."""

    def __init__(self, seed, fps, demo=None):
        super().__init__(seed, fps)
        self.demo = demo

    def _advance(self, i, delta):
        starting = self.curves[i] is None
        super()._advance(i, delta)
        if starting and self.curves[i] is not None and self.demo:
            points, _ = self.curves[i]
            self.demo.note("transfer", arm=i, offsets_m=points[1:3].tolist(), span_m=self.span)

    def _sample(self, forward):
        a = super()._sample(forward)
        # The second waypoint continues around the same side of the nominal path.
        b = a * self.rng.uniform(0.7, 1.1)
        b[:2] -= forward * (1 - self.duration_scale) * 0.045
        b[2] = self.rng.uniform(0, 0.003)
        return np.array([np.zeros(3), a, b, np.zeros(3)])

    @staticmethod
    def _interpolate(points, u):
        # Equally spaced knots, centred differences at the two interior knots.
        # Zero endpoint tangents join the unperturbed approach and departure.
        i = min(2, int(3 * u))
        t = 3 * u - i
        start, end = points[i : i + 2]
        m0 = (end - points[i - 1]) / 2 if i else 0
        m1 = (points[i + 2] - start) / 2 if i < 2 else 0
        return start + (end - start) * t**2 * (3 - 2 * t) + t * (1 - t) * ((1 - t) * m0 - t * m1)


def sample_grasp(rng, profile):
    """Perturb one proposed grasp before the closed-batch planner tests it."""
    pitch, yaw, check_lift, aim, clearance, depth = profile
    return (
        pitch + rng.uniform(-2, 2),
        yaw + rng.uniform(-0.04, 0.04),
        check_lift,
        aim + rng.uniform(-0.001, 0.001),
        clearance,
        depth + rng.uniform(-0.001, 0.001),
    )


def transfer_motion(mode, seed, fps, task=None, *, demo=None, version=1):
    if mode == "ocbench" and task == "artichoke":
        # Changing a transfer after the planner validated it invalidates the prediction.
        return None
    if mode == "ocbench":
        return SplineTransfers(seed, fps, demo) if version else WaypointTransfers(seed, fps)
    if mode == "curved":
        return CurvedTransfers(seed)
    if mode == "raw":
        return None
    raise ValueError(f"Unknown demonstration motion: {mode}")
