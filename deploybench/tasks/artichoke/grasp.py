"""Collision check of candidate grasps for the scripted expert (MuJoCo, privileged state).

The open gripper's own collision geoms are posed rigidly about a candidate TCP pose, along the
final approach, in a scratch ``MjData``; the overlap with the heap and the machine is the cost.
The live simulation state is only read.
"""

from __future__ import annotations

import mujoco
import numpy as np


class GripperProbe:
    """Overlap of one arm's open gripper with the scene at candidate TCP poses."""

    def __init__(self, model, data, tcp_site: str, finger_open: dict[str, float], bodies: tuple[str, ...]) -> None:
        self.model, self.live = model, data
        self.scratch = mujoco.MjData(model)
        site = model.site(tcp_site).id
        wrist = int(model.site_bodyid[site])
        subtree = {wrist}
        for b in range(wrist + 1, model.nbody):
            if int(model.body_parentid[b]) in subtree:
                subtree.add(b)
        self.full_half_opening = max(finger_open.values())
        d = self.scratch
        d.qpos[:] = data.qpos
        for joint, value in finger_open.items():
            d.qpos[model.joint(joint).qposadr[0]] = value
        mujoco.mj_kinematics(model, d)
        tcp_pos, tcp_rot = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
        self.geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in subtree and _collides(model, g)]
        self.local = [
            (tcp_rot.T @ (d.geom_xpos[g] - tcp_pos), tcp_rot.T @ d.geom_xmat[g].reshape(3, 3)) for g in self.geoms
        ]
        # which way each geom moves along the closing axis when the jaws narrow (0: wrist geoms)
        self.jaw_sign = []
        for g, (lp, _) in zip(self.geoms, self.local, strict=True):
            finger = model.body(int(model.geom_bodyid[g])).name.endswith("_finger")
            self.jaw_sign.append(-float(np.sign(lp[1])) if finger else 0.0)
        # looked up by name: hiding a parked body changes its geoms' group and collision flags
        self.art_geoms = [model.geom(f"{n}/collision").id for n in bodies]
        art_bodies = {model.body(n).id for n in bodies}
        self.static_geoms = [
            g
            for g in range(model.ngeom)
            if _collides(model, g)
            and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
            and int(model.geom_bodyid[g]) not in art_bodies
            and (model.body(int(model.geom_bodyid[g])).name or "").startswith("machine")
        ]

    def refresh(self) -> None:
        """Take the current scene poses (once before a batch of candidates)."""
        self.scratch.qpos[:] = self.live.qpos
        mujoco.mj_kinematics(self.model, self.scratch)
        self._art_box = self._boxes(self.art_geoms)
        self._static_box = self._boxes(self.static_geoms)

    def overlap(
        self,
        pos: np.ndarray,
        rot: np.ndarray,
        neighbours: np.ndarray,
        standoffs: tuple[float, ...] = (0.0, 0.025, 0.055),
        margin: float = 0.004,
        machine_weight: float = 4.0,
        stop_above: float = np.inf,
        half_opening: float | None = None,
    ) -> float:
        """Summed penetration (m, with ``margin``) along the approach to ``pos``, machine overlap weighted.


        Returns early, with a partial sum, once it exceeds ``stop_above``.
        """
        d = self.scratch
        art_ids = np.asarray(self.art_geoms)[neighbours]
        art_lo, art_hi = self._art_box[0][neighbours], self._art_box[1][neighbours]
        others = np.concatenate([art_ids, self.static_geoms]).astype(int)
        lo = np.concatenate([art_lo, self._static_box[0]]) - margin
        hi = np.concatenate([art_hi, self._static_box[1]]) + margin
        weight = np.concatenate([np.ones(len(art_ids)), np.full(len(self.static_geoms), machine_weight)])
        mats = [(rot @ lr) for _, lr in self.local]
        shut = 0.0 if half_opening is None else max(self.full_half_opening - half_opening, 0.0)
        offsets = [
            lp + np.array([0.0, sign * shut, 0.0]) for (lp, _), sign in zip(self.local, self.jaw_sign, strict=True)
        ]
        total = 0.0
        for back in standoffs:
            origin = pos - rot[:, 2] * back
            for g, lp, mat in zip(self.geoms, offsets, mats, strict=True):
                d.geom_xpos[g] = origin + rot @ lp
                d.geom_xmat[g] = mat.ravel()
            g_lo, g_hi = self._boxes(self.geoms)
            hit = np.all((g_lo[:, None, :] <= hi[None]) & (g_hi[:, None, :] >= lo[None]), axis=2)
            for a, b in zip(*np.nonzero(hit), strict=True):
                dist = mujoco.mj_geomDistance(self.model, d, self.geoms[a], int(others[b]), margin, None)
                if dist < margin:
                    total += float(weight[b]) * (margin - dist)
                    if total > stop_above:
                        return total
        return total

    def arm_overlap(self, qpos_adr: np.ndarray, q: np.ndarray, geoms: list[int], margin: float = 0.004) -> float:
        """Summed penetration of the whole arm, posed at joint positions ``q``, with the machine."""
        d = self.scratch
        d.qpos[qpos_adr] = q
        mujoco.mj_kinematics(self.model, d)
        lo, hi = self._boxes(geoms)
        s_lo, s_hi = self._static_box
        hit = np.all((lo[:, None, :] <= s_hi[None] + margin) & (hi[:, None, :] >= s_lo[None] - margin), axis=2)
        total = 0.0
        for a, b in zip(*np.nonzero(hit), strict=True):
            dist = mujoco.mj_geomDistance(self.model, d, geoms[a], self.static_geoms[b], margin, None)
            total += max(0.0, margin - dist)
        return total

    def _boxes(self, geoms) -> tuple[np.ndarray, np.ndarray]:
        """World axis-aligned bounding boxes (lower, upper) of geoms in the scratch poses."""
        ids = np.asarray(geoms, dtype=int)
        aabb = self.model.geom_aabb[ids]  # centre and half size in the geom frame
        rot = self.scratch.geom_xmat[ids].reshape(-1, 3, 3)
        centre = self.scratch.geom_xpos[ids] + np.einsum("nij,nj->ni", rot, aabb[:, :3])
        half = np.einsum("nij,nj->ni", np.abs(rot), aabb[:, 3:])
        return centre - half, centre + half


def _collides(model, g: int) -> bool:
    return bool(model.geom_contype[g] or model.geom_conaffinity[g])
