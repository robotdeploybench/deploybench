"""The T-slot frame of Menagerie's ALOHA scene, by reference (visual only).

``aloha/scene.xml`` of the pinned Menagerie commit lists the aluminium extrusions, brackets and mounts of the
stationary ALOHA frame as ``frame``-class mesh geoms around its table. They are Trossen's CAD and the repository does
not carry them: this module reads the pose and mesh name of each geom from that file (data only, nothing is
executed) and adds them to a scene spec with absolute mesh paths in the Menagerie cache, as visual geoms (no
collision: the frame stands outside the table and the arms never reach it). The two camera bodies of that scene
(``d405_solid`` on the overhead and worm's-eye mounts) and their two mounts are left out: the task has its own cameras.

One departure from that file, at the maintainer's request (2026-12-07): the two outer posts of the end portals
(0.6 m profiles at x = +/-0.6) are drawn with the 1.0 m profile, so that they reach the height of the inner posts,
and the short beam that ties each to its inner post is repeated at that height (``TALL_POSTS``).

World frame: the one of ``aloha/scene.xml`` (origin at the table-top centre, z up, the frame around the table).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from deploybench.embodiments.menagerie import model_path
from deploybench.sim.interface import MENAGERIE_COMMIT

SKIP_MESHES = frozenset({"d405_solid", "wormseye_mount", "overhead_mount"})
PREFIX = "aloha_frame/"
BLACK = (0.13, 0.13, 0.14, 1.0)  # anodised profile
METAL = (0.52, 0.53, 0.54, 1.0)  # the two angled legs' bare aluminium (Menagerie's ``metal``)
TALL_POSTS = True  # the outer end posts as tall as the inner ones (see the module docstring)
POST_RISE = 0.4  # m: a 1.0 m profile in place of a 0.6 m one


def frame_geoms(commit: str = MENAGERIE_COMMIT) -> list[dict]:
    """``[{"mesh", "file", "pos", "quat", "material"}]`` of the frame geoms in ``aloha/scene.xml``."""
    scene = model_path("aloha/scene.xml", commit)
    assets = scene.parent / "assets"
    root = ET.parse(scene).getroot()
    files = {m.get("name") or Path(m.get("file")).stem: m.get("file") for m in root.iter("mesh")}
    out = []
    for geom in root.find("worldbody").iter("geom"):
        mesh = geom.get("mesh")
        if geom.get("class") != "frame" or mesh in SKIP_MESHES:
            continue
        pos = [float(v) for v in geom.get("pos").split()]
        entry = {
            "mesh": mesh,
            "file": str(assets / files[mesh]),
            "pos": pos,
            "quat": [float(v) for v in geom.get("quat").split()],
            "material": geom.get("material", "black"),
        }
        if TALL_POSTS and mesh == "extrusion_600":  # the outer post of an end portal: the 1.0 m profile instead
            entry.update(mesh="extrusion_1000", file=str(assets / files["extrusion_1000"]))
            entry["pos"] = [pos[0], pos[1], pos[2] + POST_RISE]
        out.append(entry)
        if TALL_POSTS and mesh == "extrusion_150" and abs(pos[2] - 0.61) < 1e-6:  # the portal's tie beam, again on top
            out.append({**entry, "pos": [pos[0], pos[1], pos[2] + POST_RISE]})
    return out


def attach_aloha_frame(spec: mujoco.MjSpec, commit: str = MENAGERIE_COMMIT) -> int:
    """Add the frame to ``spec`` (world frame); returns the number of geoms."""
    geoms = frame_geoms(commit)
    for name, rgba in (("black", BLACK), ("metal", METAL)):
        spec.add_material(name=PREFIX + name, rgba=list(rgba), specular=0.35, shininess=0.4)
    for file, mesh in sorted({(g["file"], g["mesh"]) for g in geoms}, key=lambda t: t[1]):
        spec.add_mesh(name=PREFIX + mesh, file=file)
    for g in geoms:
        quat = np.asarray(g["quat"], dtype=float)
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=PREFIX + g["mesh"],
            pos=g["pos"],
            quat=(quat / np.linalg.norm(quat)).tolist(),
            material=PREFIX + g["material"],
            contype=0,
            conaffinity=0,
            density=0.0,
            group=1,
        )
    return len(geoms)
