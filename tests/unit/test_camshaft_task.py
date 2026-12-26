"""CamshaftTending-v0: simulator-free parts (config, evidence card, protocol, metrics, part geometry)."""

from __future__ import annotations

import json

import pytest

import deploybench
from deploybench.assets.objects.camshaft import model as camshaft
from deploybench.core.fingerprint import fingerprint, recorded_fingerprints
from deploybench.tasks.camshaft import TASK_ID, params
from deploybench.tasks.camshaft.config import PROTOCOL, CamshaftTaskConfig, LineConfig
from deploybench.tasks.camshaft.metrics import summarize

LABELS = {"measured", "sourced", "derived", "assumed", "decision"}
SOURCES = {"V", "TYP", "YAM", "-"}


def test_registered_and_fingerprinted():
    s = deploybench.spec(TASK_ID)
    assert s.name == "CamshaftTending" and s.version == 0 and s.status == "in-development"
    assert fingerprint(TASK_ID) == recorded_fingerprints()[TASK_ID]


def test_card_matches_code_defaults():
    assert params.check() == 0


def test_every_row_is_labelled_and_sourced():
    for _group, name, _field, _value, _unit, src, label, _note in params.ROWS:
        assert label in LABELS, (name, label)
        for token in (t.strip() for t in src.split(",")):
            assert token in SOURCES, (name, token)
        if label in {"measured", "sourced", "derived"}:
            assert src != "-", f"{name}: a {label} value needs a source"


def test_card_never_names_the_source_plant():
    text = json.dumps(params.ROWS, ensure_ascii=False).lower() + params.__doc__.lower()
    for word in ("walden", "toyota", "logo "):
        assert word not in text


def test_config_is_plain_data_and_derived_values():
    cfg = CamshaftTaskConfig()
    d = cfg.to_dict()
    assert d["conveyor"]["n_carriers"] == 14 and d["line"]["period_s"] == 8.0
    assert d["rack"]["n_slots"] == 5 and d["supply"]["refill_below"] == 2 and d["seat"]["collar_to_robot"] is True
    assert cfg.speed == pytest.approx(0.009375)
    assert cfg.rate_per_min == pytest.approx(7.5)
    assert cfg.floor_z == pytest.approx(-0.9)
    c = cfg.conveyor
    assert cfg.judge_q == pytest.approx(c.loop - c.pitch / 2 - cfg.line.judge_x)
    with pytest.raises(ValueError):
        LineConfig(period_s=0.0)


def test_protocol_is_frozen_data():
    assert PROTOCOL["public_seeds"] == list(range(10)) and PROTOCOL["session_s"] == 600.0
    json.dumps(PROTOCOL)


def _events(slots, picked=0, refills=(), spilled=0, dropped=0, end=100.0):
    ev = [
        {"type": "slot", "t": 10.0 * (i + 1), "carrier": i, "n": int(r != "missed"), "result": r, "part": -1}
        for i, r in enumerate(slots)
    ]
    ev += [{"type": "picked", "t": 5.0 + i, "part": i, "rack": 0, "slot": i} for i in range(picked)]
    ev += [{"type": "refill", "t": 50.0 + i, "rack": 0, "n": n} for i, n in enumerate(refills)]
    ev += [{"type": "spilled", "t": 30.0 + i, "part": i} for i in range(spilled)]
    ev += [{"type": "dropped", "t": 40.0 + i, "part": i} for i in range(dropped)]
    ev.append({"type": "session_end", "t": end, "sim_s": end, "wall_s": 1.0, "rtf": end})
    return ev


def test_summarize_counts_and_rates():
    slots = ["loaded", "loaded", "missed", "misseated"]
    s = summarize(_events(slots, picked=4, refills=(3, 2), spilled=1, dropped=1, end=120.0), steady_from_s=0.0)
    c, m = s["counts"], s["metrics"]
    assert (c["slots_judged"], c["loaded"], c["missed"], c["misseated"], c["picked"]) == (4, 2, 1, 1, 4)
    assert (c["rack_refills"], c["refilled_parts"]) == (2, 5)
    assert m["fill_rate"]["value"] == pytest.approx(0.5)
    assert m["loaded_per_min"] == pytest.approx(1.0)  # 2 in 2 minutes
    assert m["line_slats_per_min"] == pytest.approx(2.0)
    assert m["throughput_vs_line"] == pytest.approx(0.5)
    assert m["assists_per_hour"] == pytest.approx(90.0)  # spilled + dropped + misseated = 3 in 2 minutes


def test_summarize_steady_window_and_empty_session():
    s = summarize(_events(["missed", "loaded", "loaded"], end=60.0), steady_from_s=15.0)
    assert s["counts"]["slots_judged"] == 2 and s["counts"]["loaded"] == 2
    empty = summarize(_events([], end=30.0))
    assert empty["metrics"]["fill_rate"]["value"] is None
    with pytest.raises(ValueError):
        summarize([])


def test_camshaft_shapes_are_deterministic_and_plausible():
    a = camshaft.sample_shapes(6, 3, (0.035, 0.055), (0.045, 0.075), (0.014, 0.015))
    b = camshaft.sample_shapes(6, 3, (0.035, 0.055), (0.045, 0.075), (0.014, 0.015))
    assert a == b and len({s.phase_seed for s in a}) == 6
    for s in a:
        assert 0.35 <= s.length <= 0.55  # typical camshaft length
    xs = camshaft.journal_x()
    assert xs[2] == 0.0 and len(xs) == camshaft.N_JOURNALS and len(camshaft.lobe_x()) == camshaft.N_LOBES
    # the lobes lie between the journals and clear of the wide middle journal
    gap = min(abs(x) for x in camshaft.lobe_x()) - camshaft.LOBE_HALF - camshaft.CENTRE_JOURNAL_HALF
    assert gap > 0.015


def test_camshaft_asset_is_reproducible(tmp_path):
    pytest.importorskip("PIL")  # the part texture is written with Pillow (extra `mujoco`)
    shape = camshaft.sample_shapes(1, 1, (0.04, 0.05), (0.05, 0.06), (0.014, 0.015))[0]
    for name in ("a", "b"):
        camshaft.build_camshaft_asset(shape, 1.1, 0.5, tmp_path / name)
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert "model.xml" in files and "visual_core.obj" in files and "visual_lobes.obj" in files
    for f in files:
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes(), f


def test_aggregate_pools_sessions():
    from deploybench.tasks.camshaft.metrics import aggregate_sessions

    a = summarize(_events(["loaded", "missed"], end=20.0), steady_from_s=0.0)
    b = summarize(_events(["loaded", "loaded", "misseated"], end=30.0), steady_from_s=0.0)
    for s in (a, b):
        s["task_id"] = TASK_ID
    agg = aggregate_sessions([a, b])
    assert (agg["n_sessions"], agg["slots_judged"], agg["loaded"]) == (2, 5, 3)
    assert agg["fill_rate"]["value"] == pytest.approx(0.6)


def test_rack_stand_geometry():
    """Sockets in one row across the open front, parts leaning back by the stand's lean, feet on the bay floor."""
    import math

    from deploybench.assets.fixtures.camshaft_rack.model import RackGeom

    g = RackGeom()
    xs = [g.slot_x(k) for k in range(g.n_slots)]
    assert xs == pytest.approx([-xs[-1 - k] for k in range(g.n_slots)]) and xs[1] - xs[0] == pytest.approx(g.slot_pitch)
    assert max(abs(x) for x in xs) + 0.05 < g.length / 2  # room for the gripper beside the outer parts
    assert math.degrees(math.atan2(g.up[1], g.up[2])) == pytest.approx(g.lean_deg)
    foot = g.foot(0)
    assert -g.depth / 2 < foot[1] < 0.0 and g.deck_h < foot[2] < g.deck_h + 0.002


@pytest.fixture
def unpainted_camshaft(monkeypatch):
    # Geometry checks read XML and OBJ only. The reproducibility test still paints both copies.
    monkeypatch.setattr(camshaft, "_write_textures", lambda shape, directory: None)


def test_camshaft_core_collision_spans_the_drawn_ends(tmp_path, unpainted_camshaft):
    """A part stands on its end in the rack: the core's collision cylinder ends where the drawn shaft ends."""
    import xml.etree.ElementTree as ET

    shape = camshaft.sample_shapes(1, 5, (0.035, 0.055), (0.045, 0.075), (0.014, 0.015))[0]
    camshaft.build_camshaft_asset(shape, 1.1, 0.5, tmp_path)
    core = next(g for g in ET.parse(tmp_path / "model.xml").iter("geom") if g.get("name") == "core")
    assert core.get("type") == "cylinder"
    half = float(core.get("size").split()[1])
    centre = float(core.get("pos").split()[0])
    assert centre - half == pytest.approx(-2 * camshaft.JOURNAL_PITCH - shape.tail_neg, abs=1e-4)
    assert centre + half == pytest.approx(2 * camshaft.JOURNAL_PITCH + shape.tail_pos, abs=1e-4)


def test_levels_warmup_and_no_pooling_across_paces():
    from deploybench.tasks.camshaft.metrics import aggregate_sessions
    from deploybench.tasks.common.runner import level_config, protocol_deviations

    assert [level_config(TASK_ID, k).line.period_s for k in ("L1", "L2", "L3")] == [10.0, 8.0, 6.0]
    with pytest.raises(ValueError):
        level_config(TASK_ID, "L4")
    default = CamshaftTaskConfig()
    assert protocol_deviations(default, level_config(TASK_ID, "L3"), PROTOCOL, 600.0, False) == []
    other = CamshaftTaskConfig()
    other.line.period_s = 7.0
    assert protocol_deviations(default, other, PROTOCOL, 600.0, False)
    # the pocket judged at 10 s is warm-up, the ones at 20 s and later are not before 21.5 s
    assert summarize(_events(["missed", "missed", "loaded"], end=40.0))["counts"]["slots_judged"] == 1
    runs = []
    for period in (8.0, 6.0):
        events = _events(["loaded"] * 3, end=40.0)
        for e in events[:3]:
            e["period_s"] = period
        runs.append({**summarize(events), "task_id": TASK_ID})
    assert [r["line_period_s"] for r in runs] == [8.0, 6.0]
    with pytest.raises(ValueError):
        aggregate_sessions(runs)


def test_nothing_in_the_hall_runs_through_anything_else():
    """Boxes around every thing of the hall (each column, cabinet, bollard, wall, and each upright, foot, beam,
    deck, bin and crate of the shelving): no two overlap, all stand on the floor inside the walls, and no floor
    line passes under any of them."""
    import re

    import numpy as np

    from deploybench.assets.environments.plant_surround.model import SurroundGeom, hall_layout

    geom = SurroundGeom()
    things, lines = hall_layout(geom)
    names = sorted(things)
    kinds = {re.sub(r"[\d_]+[fb]?$", "", n.split("/")[-1]) for n in names}
    assert {"col", "cab", "cabR", "machine", "bollard", "up", "foot", "beam", "deck", "bin", "wall_front"} <= kinds
    assert len(names) > 250
    lo = np.array([things[n][0] for n in names])
    hi = np.array([things[n][1] for n in names])
    # pairwise: the overlap along every axis must not be positive on all three at once
    depth = (np.minimum(hi[:, None], hi[None]) - np.maximum(lo[:, None], lo[None])).min(axis=2)
    np.fill_diagonal(depth, -1.0)
    i, j = np.unravel_index(depth.argmax(), depth.shape)
    assert depth.max() <= 1e-4, (names[i], names[j], float(depth.max()))
    inside = [n for n in names if not n.startswith("wall_")]
    for n in inside:
        a, b = things[n]
        assert a[2] >= -1e-6 and b[2] <= geom.wall_height + 1e-6, n
        assert (
            geom.wall_back <= a[0] and b[0] <= geom.wall_front and -geom.wall_side <= a[1] and b[1] <= geom.wall_side
        ), n
    assert len(lines) >= 8
    for x0, x1, y0, y1 in lines:
        assert geom.wall_back < x0 < x1 < geom.wall_front and -geom.wall_side < y0 < y1 < geom.wall_side
        for n in names:
            a, b = things[n]
            if a[2] > 0.03:  # does not stand on the floor
                continue
            assert not (a[0] < x1 and x0 < b[0] and a[1] < y1 and y0 < b[1]), (n, (x0, x1, y0, y1))


def test_cam_profile_and_phases():
    """A cam is a base circle with a nose (convex, between the two radii); the two cams of a cylinder point the same
    way and the cylinders follow each other by quarter turns."""
    import math

    import numpy as np

    out = camshaft.cam_outline()
    r = np.linalg.norm(out, axis=1)
    assert r.max() == pytest.approx(camshaft.LOBE_NOSE) and r.min() == pytest.approx(camshaft.LOBE_BASE)
    assert r.argmax() == 0 and out[0, 1] == pytest.approx(0.0)  # the nose is where the outline starts
    assert np.mean(np.isclose(r, camshaft.LOBE_BASE)) > 0.5  # most of the way round it is the base circle
    edge = np.roll(out, -1, axis=0) - out
    nxt = np.roll(edge, -1, axis=0)
    assert np.all(edge[:, 0] * nxt[:, 1] - edge[:, 1] * nxt[:, 0] > -1e-12)  # convex, counter-clockwise
    shape = camshaft.sample_shapes(1, 5, (0.035, 0.055), (0.045, 0.075), (0.014, 0.015))[0]
    phases = np.array(camshaft.lobe_phases(shape))
    assert np.allclose(phases[0::2], phases[1::2])
    turns = sorted(((phases[0::2] - phases[0]) / (math.pi / 2)) % 4)
    assert turns == pytest.approx([0.0, 1.0, 2.0, 3.0])


def _obj_vertices(path):
    import numpy as np

    return np.array([line.split()[1:] for line in path.read_text().splitlines() if line.startswith("v ")], float)


def _solids(geoms) -> list:
    """Collision shapes among MJCF ``geoms`` (those that are not ``contype="0"``) as (kind, pose, size)."""
    import numpy as np

    out = []
    for g in geoms:
        if g.get("contype") == "0" or g.get("type") == "mesh":
            continue
        pos = np.array((g.get("pos") or "0 0 0").split(), float)
        size = np.array(g.get("size").split(), float)
        rot = np.eye(3)
        if g.get("quat"):
            w, x, y, z = (float(v) for v in g.get("quat").split())
            rot = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                ]
            )
        elif g.get("euler"):
            for axis, deg in zip("xyz", (float(v) for v in g.get("euler").split()), strict=True):  # intrinsic xyz
                c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
                k = "xyz".index(axis)
                turn = np.eye(3)
                a, b = (k + 1) % 3, (k + 2) % 3
                turn[a, a], turn[a, b], turn[b, a], turn[b, b] = c, -s, s, c
                rot = rot @ turn
        out.append((g.get("type"), pos, rot, size))
    return out


def _distance(points, solids):
    """Distance from each point to the nearest of ``solids`` (0 inside)."""
    import numpy as np

    best = np.full(len(points), np.inf)
    for kind, pos, rot, size in solids:
        local = (points - pos) @ rot
        if kind == "box":
            gap = np.linalg.norm(np.maximum(np.abs(local) - size, 0.0), axis=1)
        else:  # cylinder or capsule along the local z
            radial = np.linalg.norm(local[:, :2], axis=1)
            beyond = np.maximum(np.abs(local[:, 2]) - size[1], 0.0)
            if kind == "capsule":
                gap = np.maximum(np.hypot(radial, beyond) - size[0], 0.0)
            else:
                gap = np.hypot(np.maximum(radial - size[0], 0.0), beyond)
        best = np.minimum(best, gap)
    return best


def test_the_drawn_camshaft_stays_with_what_collides(tmp_path, unpainted_camshaft):
    """Every drawn vertex of a camshaft lies within 3 mm of a collision cylinder (a cam's nose reaches 2.5 mm beyond
    its cylinder, by design), the shapes that collide are cylinders only, and the meshes stay light."""
    import xml.etree.ElementTree as ET

    for shape in camshaft.sample_shapes(4, 5, (0.035, 0.055), (0.045, 0.075), (0.014, 0.015)):
        directory = tmp_path / str(shape.phase_seed)
        camshaft.build_camshaft_asset(shape, 1.1, 0.5, directory)
        geoms = list(ET.parse(directory / "model.xml").iter("geom"))
        solids = _solids(geoms)
        assert len(solids) == 1 + camshaft.N_JOURNALS + camshaft.N_LOBES + 1
        assert {kind for kind, *_ in solids} == {"cylinder"}
        total = 0
        for name in ("visual_core.obj", "visual_lobes.obj"):
            verts = _obj_vertices(directory / name)
            total += len(verts)
            far = _distance(verts, solids)
            assert far.max() <= 0.003, (name, float(far.max()))
        assert total < 8000


@pytest.mark.parametrize("fixture", ["conveyor", "rack"])
def test_what_is_drawn_on_conveyor_and_rack_stays_with_what_collides(tmp_path, fixture):
    """The collision shapes are hidden (geom group 3; the rack's comb rods are drawn as the capsules they are) and
    the drawn skin over them (trough, covers, slats and pockets; frame, liners, dunnage) has every vertex within
    5 mm of one: the look adds no solid a gripper could pass through. Housing, plinth, guards and skids are drawn
    only, as before."""
    import xml.etree.ElementTree as ET

    pytest.importorskip("PIL")
    if fixture == "conveyor":
        from deploybench.assets.fixtures.camshaft_conveyor.model import ConveyorGeom, build_conveyor_asset

        build_conveyor_asset(ConveyorGeom(), tmp_path)
        cases = [("conveyor", "trough_"), ("carrier00", "slat_")]
    else:
        from deploybench.assets.fixtures.camshaft_rack.model import RackGeom, build_rack_asset

        build_rack_asset(RackGeom(), tmp_path)
        cases = [("rack", "frame_")]
    bodies = {b.get("name"): b for b in ET.parse(tmp_path / "model.xml").iter("body")}
    for body, prefix in cases:
        geoms = bodies[body].findall("geom")
        for g in geoms:
            if g.get("type") == "mesh":
                assert g.get("contype") == "0" and g.get("conaffinity") == "0" and g.get("density") == "0"
            elif g.get("contype") != "0":
                assert g.get("group") == "3" or g.get("type") == "capsule", g.get("name")
        solids = _solids(geoms)
        skins = [g.get("mesh") for g in geoms if g.get("type") == "mesh" and g.get("mesh").startswith(prefix)]
        assert len(solids) >= 5 and len(skins) >= 2
        for mesh in skins:
            far = _distance(_obj_vertices(tmp_path / f"{mesh}.obj"), solids)
            assert far.max() <= 0.005, (mesh, float(far.max()))


def test_two_racks_side_by_side_keep_their_guards_apart(tmp_path):
    """The cell stands two racks 20 mm apart: what is drawn on a rack stays within 7 mm of its frame's footprint."""
    pytest.importorskip("PIL")
    from deploybench.assets.fixtures.camshaft_rack.model import RackGeom, build_rack_asset

    g = RackGeom()
    build_rack_asset(g, tmp_path)
    cfg = CamshaftTaskConfig()
    gap = 2 * (cfg.layout.conveyor_x - cfg.layout.rack_x) - g.length  # between the two frames
    assert gap == pytest.approx(0.02)
    for path in sorted(tmp_path.glob("*.obj")):
        verts = _obj_vertices(path)
        assert abs(verts[:, 0]).max() <= g.length / 2 + 0.007 < g.length / 2 + gap / 2, path.name


def test_occupancy_and_stock_ids_are_not_available_to_camera_policies():
    from deploybench.tasks.camshaft.envspec import ENV_SPEC

    hidden = {"slat_parts", "rack_stock", "part_pos", "part_quat", "part_active"}
    assert hidden.isdisjoint(ENV_SPEC.names(privileged=False))
    assert hidden <= set(ENV_SPEC.names())


def test_pace_metrics_count_only_actual_crossings_from_the_warmup_boundary():
    from deploybench.tasks.camshaft.config import WARMUP_S

    events = [
        {"type": "slot", "t": t, "result": result, "period_s": 8.0}
        for t, result in [(WARMUP_S - 8, "loaded"), (WARMUP_S, "missed"), (WARMUP_S + 8, "loaded")]
    ]
    events.append({"type": "session_end", "sim_s": WARMUP_S + 9})
    row = summarize(events)
    assert row["counts"]["slots_judged"] == 2
    assert row["counts"]["loaded"] == 1
    assert row["metrics"]["line_slats_per_min"] == pytest.approx(2 * 60 / 9)
    assert row["metrics"]["loaded_per_min"] == pytest.approx(60 / 9)
