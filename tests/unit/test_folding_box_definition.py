"""The folding box's parameter table, judge, lock rule and seeded jitter (no simulator needed)."""

import math

import numpy as np
import pytest

from deploybench.tasks.box_folding.assets import folding_box as fb

FOLDED = math.pi / 2


def angles(**kw):
    base = dict.fromkeys(fb.HINGES, 0.0)
    base.update(kw)
    return base


def test_parameter_table_matches_defaults_and_tags_every_row():
    assert fb.check_table() == []
    assert {row[3] for row in fb.PARAMETER_TABLE} <= {"measured-in-video", "standard-value", "assumed"}
    assert all(row[4] for row in fb.PARAMETER_TABLE)
    p = fb.FoldingBoxParams()
    assert 0.03 < p.total_mass < 0.15  # a small mailer: tens of grams
    assert p.lid_len < p.floor_w  # the lid drops its tuck just inside the front wall


def test_parameters_are_validated():
    with pytest.raises(ValueError):
        fb.FoldingBoxParams(board_t=0.0)
    with pytest.raises(ValueError):
        fb.FoldingBoxParams(liner="blue")
    assert fb.params_from_dict(fb.box_parameters()) == fb.FoldingBoxParams()


def test_flat_blank_is_not_folded_and_has_zero_progress():
    j = fb.judge_fold(angles())
    assert not j.folded and not j.closed and j.progress == 0.0 and j.walls_up == (False,) * 4


def test_judge_open_box_then_closed_box():
    walls = {w: FOLDED for w in fb.WALLS}
    open_box = fb.judge_fold(angles(**walls))
    assert open_box.folded and not open_box.closed and open_box.walls_up == (True,) * 4
    closed = fb.judge_fold(angles(**walls, lid=FOLDED, tuck=FOLDED))
    assert closed.folded and closed.closed and closed.progress == 1.0
    assert not fb.judge_fold(angles(**walls, lid=FOLDED)).closed  # tuck missing
    assert not fb.judge_fold(angles(**walls, tuck=FOLDED)).closed  # lid missing


def test_judge_rejects_wrong_way_overfolded_and_one_missing_wall():
    ok = {w: FOLDED for w in fb.WALLS}
    assert not fb.judge_fold(angles(**{**ok, "front": -FOLDED})).folded
    assert not fb.judge_fold(angles(**{**ok, "front": FOLDED + 0.5})).folded
    assert not fb.judge_fold(angles(**{**ok, "end_neg": 0.9})).folded
    assert fb.judge_fold(angles(**{**ok, "end_neg": FOLDED - 0.19})).folded  # inside the 0.20 rad tolerance
    assert fb.judge_fold([FOLDED] * 6).closed  # sequence in HINGES order
    with pytest.raises(ValueError):
        fb.judge_fold([0.0] * 5)


def test_lock_rule_orders_the_tabs():
    flags = dict.fromkeys(fb.HINGES, False)
    all_up = {h: FOLDED for h in fb.HINGES}
    rule = fb.lock_rule(all_up, flags, 0.14)
    assert rule["front"] and rule["back"]  # front and back may always lock
    assert not rule["end_pos"] and not rule["end_neg"] and not rule["tuck"] and not rule["lid"]
    flags.update(front=True, back=True)
    rule = fb.lock_rule(all_up, flags, 0.14)
    assert rule["end_pos"] and rule["end_neg"]
    assert rule["tuck"] and not rule["lid"]  # the front flap needs only the front wall
    flags.update(end_pos=True, end_neg=True)
    assert fb.lock_rule(all_up, flags, 0.14)["tuck"] and not fb.lock_rule(all_up, flags, 0.14)["lid"]
    flags.update(tuck=True)
    assert fb.lock_rule(all_up, flags, 0.14)["lid"]
    assert not fb.lock_rule({**all_up, "front": 1.0}, dict.fromkeys(fb.HINGES, True) | {"front": False}, 0.14)["front"]


def test_sampled_pose_is_seeded_and_bounded():
    a, b = fb.sample_pose(7), fb.sample_pose(7)
    assert a == b and a != fb.sample_pose(8)
    p = fb.FoldingBoxParams()
    assert abs(a.x) <= 0.02 and abs(a.y) <= 0.02 and abs(a.yaw) <= 0.17
    assert all(0.0 <= v <= 1.5 * p.memory_lift for v in a.angles) and len(a.angles) == len(fb.HINGES)
    v = fb.sample_pose(7, video_start=True)
    assert v == fb.sample_pose(7, video_start=True) and v != a


def test_mjcf_fragments_are_deterministic_text():
    p = fb.FoldingBoxParams()
    assert fb.body_xml(p) == fb.body_xml(p)
    xml = fb.body_xml(p, "fbox", (0, 0, 0.0015))
    # drawn, visual-only meshes: the seven panels, then the automatic leaves and tabs, lid side flaps, rounded ears
    drawn = len(fb._drawn_parts(p))
    assert xml.count("<joint") == len(fb.HINGES) + len(fb.FOLLOWERS)
    assert xml.count('type="mesh"') == drawn + 4  # additional contact hulls for lid wings and ears
    assert xml.count('contype="0" conaffinity="0" mass="0"') == drawn == 21
    solid = len(fb.PANELS) + len(fb.FOLLOWERS)
    assert xml.count('type="box"') == solid
    assert xml.count('group="3"') == solid + 4
    assert xml.count("<geom") == solid + 4 + drawn
    # six locks; four corner flaps and two inner leaves that follow; flat + rolled for each ridge
    assert fb.equality_xml(p).count("<joint ") == len(fb.HINGES) + 4 + 2 + 2 * 2
    assert fb.contact_xml().count("<exclude") == solid * (solid - 1) // 2


def test_video_start_pose_is_the_real_blank_as_the_clip_starts():
    for seed in range(20):
        ang = dict(zip(fb.HINGES, fb.sample_pose(seed, video_start=True).angles, strict=True))
        assert all(0.0 <= ang[w] <= 0.16 for w in ("end_pos", "end_neg"))  # side walls flat
        assert math.radians(60) <= ang["front"] <= math.radians(80) and ang["back"] == pytest.approx(FOLDED)
        assert -0.45 <= ang["lid"] + ang["back"] <= -0.15  # the lid slopes down to the bench behind the back wall
        assert not fb.judge_fold(list(ang.values())).folded


def test_drawn_outlines_are_thin_prisms_and_every_leaf_follows_a_robot_crease():
    p = fb.FoldingBoxParams()
    for _panel, _part, top, bot in fb._outlines(p):
        assert np.allclose(np.linalg.norm(top - bot, axis=1), p.board_t)
    assert {drive for _, drive in fb.FOLLOWERS.values()} == set(fb.WALLS)


def test_the_blank_is_drawn_flat_at_scale_and_every_part_takes_its_own_piece(tmp_path):
    """One image of the flat blank per face: parts do not overlap on it, stay inside it, and the painted creases
    and slots land where the geometry has them."""
    pytest.importorskip("PIL")
    from PIL import Image

    p = fb.FoldingBoxParams()
    origin = fb.flat_origins(p)
    assert np.allclose(origin["lid"], (0.0, p.floor_w / 2 + p.wall_h)) and np.allclose(
        origin["end_pos"], (p.floor_l / 2, 0)
    )
    parts = fb._drawn_parts(p)
    assert [body for body, part, _ in parts[:7]] == list(fb.PANELS) and len(parts) == 7 + len(fb._outlines(p))
    boxes = []
    for body, _part, poly in parts:
        q = (origin[body] + poly[:, :2] - fb.blank_centre(p)) / fb.SHEET + 0.5
        assert q.min() > 0.02 and q.max() < 0.98, body  # inside the sheet, with a margin for filtering
        boxes.append((q.min(axis=0), q.max(axis=0)))
    for i, (alo, ahi) in enumerate(boxes):  # bounding boxes on the sheet: no two parts share an area
        for blo, bhi in boxes[i + 1 :]:
            overlap = np.minimum(ahi, bhi) - np.maximum(alo, blo)
            assert not (overlap > 2e-3).all()
    fb.write_textures(tmp_path, p)
    atlas = np.asarray(Image.open(tmp_path / "tex_fbox_atlas.png").convert("RGB"), float) / 255
    assert atlas.shape == (fb.SHEET_PX + fb.EDGE_ROWS, 2 * fb.SHEET_PX, 3)
    inside = atlas[fb.EDGE_ROWS :, : fb.SHEET_PX]

    def at(xy):
        col, row = fb._sheet_px(p, np.array(xy)).round().astype(int)
        return inside[row - 1 : row + 2, col - 1 : col + 2].mean()

    plain = at((0.0, 0.0))  # the middle of the floor
    assert 0.55 < plain < 0.80  # kraft, not white and not dark
    assert at((p.floor_l / 2 - 3 * fb._GAP, 0.0)) < 0.25  # a lock slot of the floor
    assert at((0.02, p.floor_w / 2)) < plain - 0.05  # the back wall's crease is scored
    assert at((0.02, p.floor_w / 2 + p.wall_h)) < plain - 0.05  # and the lid's
    edge = atlas[: fb.EDGE_ROWS]
    assert edge.std() > 0.1 and edge[fb.EDGE_ROWS // 2].min() < 0.2  # fluting: paper and dark hollows alternate


def test_a_white_top_board_is_white_outside_only(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    fb.write_textures(tmp_path, fb.FoldingBoxParams(outer="white"))
    atlas = np.asarray(Image.open(tmp_path / "tex_fbox_atlas.png").convert("RGB"), float) / 255
    body = atlas[fb.EDGE_ROWS :]
    inside, outside = body[400:600, 400:600], body[400:600, fb.SHEET_PX + 400 : fb.SHEET_PX + 600]
    assert outside.mean() > inside.mean() + 0.1 and np.ptp(outside.mean(axis=(0, 1))) < 0.1  # pale and nearly grey
    with pytest.raises(ValueError):
        fb.FoldingBoxParams(outer="blue")


@pytest.mark.parametrize("p", [fb.FoldingBoxParams(), fb.FoldingBoxParams(tab_len=0.025, ridge_w=0.010)])
def test_floor_mesh_has_two_through_slots_and_recessed_scores(p):
    """Check the generated triangles, including the board edges lining each hole."""
    import xml.etree.ElementTree as et

    floor = et.fromstring(fb._mesh_xml("fbox", p, "floor", "panel", fb._panel_rect(p, "floor")))
    vertices = np.fromstring(floor.attrib["vertex"], sep=" ").reshape(-1, 3)
    faces = np.fromstring(floor.attrib["face"], sep=" ", dtype=int).reshape(-1, 3)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert (np.linalg.norm(normals, axis=1) > 0).all()
    width, length = p.board_t + 0.0008, p.tab_len + 0.002
    for sign in (-1, 1):
        face = normals[:, 2] * sign > 0
        area = abs(normals[face, 2].sum()) / 2
        assert area == pytest.approx(p.floor_l * p.floor_w - 2 * width * length)
        cx = sign * (p.floor_l / 2 - p.ridge_w)
        x, y, _ = triangles.mean(axis=1).T
        walls = triangles[(normals[:, 2] == 0) & (abs(x - cx) <= width) & (abs(y) < p.floor_w / 2 - 0.001)]
        assert len(walls) == 8
        assert np.ptp(walls[:, :, 2]) == pytest.approx(p.board_t)
    assert (vertices[:, 2] == p.board_t / 2).any()
    assert ((vertices[:, 2] > 0) & (vertices[:, 2] < p.board_t / 2)).any()
