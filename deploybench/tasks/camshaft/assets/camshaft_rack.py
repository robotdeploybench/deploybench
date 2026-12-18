"""Camshaft rack: a tall blue steel cage with black liners whose upper bay holds camshafts standing on end.

The cage is the supply of the task: the robot takes the camshafts out of it. Each part stands in a
socket on the bay's floor, collar end down, and leans back against a comb (a stand for long round
parts, like a rifle rack): a V stop in front of its foot and a V notch in the comb behind it centre it.
A gripper takes it by its middle journal from the open front of the bay, tilts it forward out of the
comb (pivoting on its foot), lifts it out of the socket and pulls it out towards itself. A low lip
closes the front of the bay.

Look (artistic, not measured, from the source clip's racks, nothing sampled from it): blue square-tube
frame on a base with fork pockets, black liner sheets on the back and the sides of the upper bay (cut
down at the front, where the corner posts stop at the bay floor so the arms reach in), a dark lower
deck, yellow guards on the four corner posts. Collision: the frame, liners, decks and the dunnage are
boxes (and the comb rods capsules); the guards, skids and fork pockets are visual only.

The boxes that collide are in the hidden geom group 3. What is seen is a drawn layer over them, one mesh
per material (``plant_look``): tube with rounded corners and black plastic caps in its open ends,
liner sheets and dunnage with eased edges, guards bolted on with hexagon heads, skids and hollow fork tubes.
The comb rods are drawn as the capsules they are.

Frame: origin on the floor at the middle of the cage, x along the row of sockets, +y away from the
front (the side the robot reaches in from), z up. All dimensions are assumptions (see
``deploybench.tasks.camshaft.params``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.camshaft.assets import plant_look
from deploybench.tasks.camshaft.assets.plant_look import HIDDEN_GROUP, Look, rot
from deploybench.tasks.common.assets import geometry as meshkit
from deploybench.tasks.common.assets.fixtures import surfaces

DESIGN = "rack-stand-4"
TUBE = 0.050  # m, square steel tube of the frame
LINER = 0.004  # m, liner sheet thickness
GUARD_OUT = 0.006  # m: a corner guard stands this far beyond the frame (drawn only)
STOP_PLATE = (0.030, 0.004)  # m: length and thickness of a foot-stop plate
CORE_R = 0.0115  # m: the round section a foot stop is sized for (camshaft core)
ROD_R = 0.006  # m: radius of a comb rod
LOBE_R = 0.020  # m: the comb rods are placed for the widest sections of a part (cams and collar)
# A 1.1 kg part standing on the rim of its end face is one point contact: with MuJoCo's default soft contact it sank
# 2.7 mm into the bay floor (and 1.3 mm into the comb) and stuck there, so a gripper could not tip it out. The rack's
# surfaces get a stiff contact (time constant at the two-step minimum of the 5 ms step, hard impedance) that dominates
# the mix with the part's defaults.
HARD_SOLREF = "0.01 1"
HARD_SOLIMP = "0.95 0.99 0.001"
HARD_SOLMIX = "20"
# material -> size in metres of one repeat of its map (None: a plain colour), and the edge radius its boxes
# are drawn with
MATERIALS = {"steel": 0.40, "liner": 0.30, "yellow": 0.30, "dunnage": 0.10, "bolt": None}
EDGE = {"steel": 0.005, "liner": 0.0015, "yellow": 0.004, "dunnage": 0.001}


@dataclass(frozen=True)
class RackGeom:
    n_slots: int = 5
    slot_pitch: float = 0.08  # m between parts along the row
    length: float = 0.64  # m, outer, along the row (x)
    depth: float = 0.50  # m, outer, front to back (y)
    height: float = 1.25  # m: top of the corner posts above the floor
    deck_h: float = 0.835  # m: top of the socket plate (the bay floor) above the floor
    row_y: float = -0.15  # m: rack-frame y of the foot (lower end) of a standing part
    lean_deg: float = 8.0  # parts lean back, away from the open front, by this much
    comb_s: tuple[float, float] = (0.05, 0.18)  # m: the comb rods span this stretch of a standing part, from its foot
    lip_h: float = 0.030  # m: front lip above the bay floor
    stop_h: float = 0.010  # m: height of the V stop in front of each foot (below the collar, 16 mm above the end)
    lower_deck_h: float = 0.16  # m: top of the lower deck above the floor
    side_front: float = -0.08  # m: rack-frame y of the mid posts; in front of them the sides are cut down ...
    low_side_h: float = 0.12  # m: ... to this height above the bay floor

    def slot_x(self, k: int) -> float:
        """Rack-frame x of socket k."""
        return (k - (self.n_slots - 1) / 2) * self.slot_pitch

    @property
    def up(self) -> np.ndarray:
        """Rack-frame direction from the foot of a standing part to its upper end (leaning back)."""
        a = math.radians(self.lean_deg)
        return np.array([0.0, math.sin(a), math.cos(a)])

    def foot(self, k: int) -> np.ndarray:
        """Rack-frame centre of the lower end face of a part standing in socket k (resting on its rim)."""
        rim = CORE_R * math.sin(math.radians(self.lean_deg))
        return np.array([self.slot_x(k), self.row_y, self.deck_h + rim])


def rack_parameters(geom: RackGeom) -> dict:
    return {**asdict(geom), "design": DESIGN}


def _f(v: float) -> str:
    return f"{v:.5f}"


def _bay_hardware(skin: Look, g: RackGeom, front: float, lip_top: float, bar_y: float, bar_z: float) -> None:
    """Pressed liner beads, keeper strips and replaceable wear plates on the open faces."""
    x_edge = g.length / 2 - TUBE
    back = g.depth / 2 - TUBE - LINER / 2
    # The liner faces the sockets. Shallow folded ribs stiffen the thin sheet.
    rib = meshkit.prism(
        np.array([[-0.014, 0], [-0.008, -0.004], [0.008, -0.004], [0.014, 0]]), g.height - g.deck_h - 0.105
    )
    for k in range(g.n_slots + 1):
        skin.add("liner", rib, (g.slot_x(k) - g.slot_pitch / 2, back, (g.deck_h + g.height - 0.05) / 2))
    for z in (g.deck_h + 0.024, g.height - 0.065):
        skin.box("dunnage", (x_edge - 0.004, 0.001, 0.011), (0, back - 0.001, z), 0.0006)
        for x in (-x_edge + 0.02, 0, x_edge - 0.02):
            skin.cylinder("bolt", 0.005, 0.002, (x, back - 0.003, z), "y", 0.0005, 12)
    # Slot pitch is also visible on the retaining lip and the comb, including when empty.
    for k in range(g.n_slots):
        x = g.slot_x(k)
        skin.box("dunnage", (0.030, 0.001, g.lip_h * 0.36), (x, front - 0.001, lip_top - g.lip_h / 2), 0.0006)
        for dx in (-0.021, 0.021):
            skin.cylinder("bolt", 0.0035, 0.0018, (x + dx, front - 0.0028, lip_top - g.lip_h / 2), "y", 0.0004, 10)
        skin.add("bolt", plant_look.hex_head(0.012, 0.004), (x, bar_y, bar_z + 0.016))
    for sign in (-1, 1):
        post_x = sign * (x_edge + TUBE / 2)
        face = g.side_front - TUBE / 2
        z0 = g.deck_h + g.low_side_h + 0.016
        z1 = g.height - 0.009
        skin.box("dunnage", (0.019, 0.001, (z1 - z0) / 2), (post_x, face - 0.001, (z0 + z1) / 2), 0.0006)
        for z in (z0 + 0.02, z1 - 0.02):
            skin.add("bolt", plant_look.hex_head(0.014, 0.003), (post_x, face - 0.0034, z), "y")
        for z in (g.deck_h + 0.045, g.height - 0.05):
            for y in (0.002, back - 0.03):
                skin.cylinder("bolt", 0.006, 0.002, (sign * (x_edge + LINER / 2 + 0.001), y, z), "x", 0.0005, 12)
        skin.add("bolt", plant_look.hex_head(0.014, 0.004), (sign * (x_edge - 0.020), bar_y - 0.027, bar_z), "y")


def build_rack_asset(geom: RackGeom, directory: Path) -> None:
    g = geom
    directory.mkdir(parents=True, exist_ok=True)
    geoms: list[str] = []

    skin = Look("frame", MATERIALS)  # drawn over what collides
    decor = Look("base", MATERIALS)  # drawn only

    def box(name, half, pos, material, collide=True, euler=None) -> None:
        """A box of the rack: a hidden collision box and its drawn shape with eased edges, or (``collide`` false)
        the drawn shape alone. ``euler`` turns it about z only."""
        turn = rot("z", euler[2]) if euler else None
        (skin if collide else decor).box(material, half, pos, EDGE[material], turn)
        if not collide:
            return
        at = " ".join(_f(v) for v in pos)
        hs = " ".join(_f(v) for v in half)
        turned = f' euler="{euler[0]:.3f} {euler[1]:.3f} {euler[2]:.3f}"' if euler else ""
        geoms.append(
            f'<geom name="{name}" type="box" size="{hs}" pos="{at}"{turned} material="{material}" '
            f'group="{HIDDEN_GROUP}" density="0"/>'
        )

    def cap(x: float, y: float, top: float) -> None:
        """A black plastic cap in the open top of a tube."""
        skin.box("dunnage", (TUBE / 2 - 0.003, TUBE / 2 - 0.003, 0.0015), (x, y, top + 0.0008), 0.001)

    L, D, H, t = g.length, g.depth, g.height, TUBE
    px, py = L / 2 - t / 2, D / 2 - t / 2
    skid = 0.10  # m: height of the base (fork pockets)
    # corner posts (the front pair stops at the bay floor: the bay is open towards the robot) and the yellow
    # guards over their feet; mid posts carry the side liners and the top frame
    bay_top = g.deck_h + g.lip_h
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        top = H if sy > 0 else bay_top
        box(f"post{i}", (t / 2, t / 2, (top - skid) / 2), (sx * px, sy * py, skid + (top - skid) / 2), "steel")
        # A guard stands GUARD_OUT beyond the frame's footprint and its collar 1 mm more: two racks side by side
        # (20 mm apart in the cell) keep 6 mm between their guards. Earlier guards stood out 10 and 12 mm, and
        # the collars of neighbouring racks ran 4 mm into each other.
        gx, gy = sx * (px + 0.002), sy * (py + 0.002)
        guard = t / 2 + GUARD_OUT - 0.002
        box(f"guard{i}", (guard, guard, 0.17), (gx, gy, skid + 0.17), "yellow", collide=False)
        box(f"guard{i}_cap", (guard + 0.001, guard + 0.001, 0.008), (gx, gy, skid + 0.345), "yellow", collide=False)
        cap(sx * px, sy * py, top)
        for z in (skid + 0.06, skid + 0.28):  # bolted on from the front or the back: hexagon heads on that face
            decor.add("bolt", plant_look.hex_head(0.013, 0.005), (gx, gy + sy * (guard + 0.0015), z), "y")
    # base: two skids along y with fork pockets, front and back sills
    for i, sx in enumerate((1, -1)):
        box(f"skid{i}", (0.045, D / 2, skid / 2), (sx * (L / 2 - 0.045), 0.0, skid / 2), "steel", collide=False)
        # Bent steel fork sleeve, open all the way through. Its upper wall supports the sill.
        for side in (-1, 1):
            decor.box("steel", (0.005, D / 2, 0.040), (sx * 0.16 + side * 0.045, 0, 0.06), 0.002)
            decor.box("steel", (0.040, D / 2, 0.005), (sx * 0.16, 0, 0.06 + side * 0.035), 0.002)
    for i, sy in enumerate((1, -1)):
        box(f"sill{i}", (L / 2, t / 2, 0.025), (0.0, sy * py, skid + 0.025), "steel")
    # lower deck and the rails of the lower bay
    box("lower_deck", (L / 2 - t, D / 2 - t, 0.006), (0.0, 0.0, g.lower_deck_h - 0.006), "liner")
    for i, sx in enumerate((1, -1)):
        box(f"lowrail{i}", (t / 2, py, t / 2), (sx * px, 0.0, g.lower_deck_h - t / 2), "steel")
        box(f"midrail{i}", (t / 2, py, t / 2), (sx * px, 0.0, 0.50), "steel")
    box("midrail_back", (px, t / 2, t / 2), (0.0, py, 0.50), "steel")
    # upper bay: its floor carries the sockets; frame rails under it, front lip, liners on back and sides
    deck_t = 0.016
    box("deck", (L / 2 - t, D / 2 - t, deck_t / 2), (0.0, 0.0, g.deck_h - deck_t / 2), "liner")
    for i, sy in enumerate((1, -1)):
        box(f"deckrail{i}", (px, t / 2, t / 2), (0.0, sy * py, g.deck_h - deck_t - t / 2), "steel")
    for i, sx in enumerate((1, -1)):
        box(f"deckside{i}", (t / 2, py, t / 2), (sx * px, 0.0, g.deck_h - deck_t - t / 2), "steel")
    front_y = -D / 2 + t
    box("lip", (L / 2 - t, 0.006, g.lip_h / 2), (0.0, front_y + 0.006, g.deck_h + g.lip_h / 2), "steel")
    liner_h = H - g.deck_h - 0.02
    box("liner_back", (L / 2 - t, LINER / 2, liner_h / 2), (0.0, D / 2 - t, g.deck_h + liner_h / 2), "liner")
    mid = g.side_front  # rack-frame y of the mid posts: in front of them the side liners are cut down
    back_d = D / 2 - t - mid
    low_d = mid - front_y
    for i, sx in enumerate((1, -1)):
        x = sx * (L / 2 - t)
        box(
            f"liner_side{i}",
            (LINER / 2, back_d / 2, liner_h / 2),
            (x, mid + back_d / 2, g.deck_h + liner_h / 2),
            "liner",
        )
        box(f"liner_low{i}", (LINER / 2, low_d / 2, g.low_side_h / 2), (x, front_y + low_d / 2, g.deck_h + g.low_side_h / 2),
            "liner")  # fmt: skip
        box(f"midpost{i}", (t / 2, t / 2, (H - g.deck_h) / 2), (sx * px, mid, g.deck_h + (H - g.deck_h) / 2), "steel")
        cap(sx * px, mid, H)
        box(f"lowtop{i}", (t / 2, low_d / 2, 0.012), (sx * px, front_y + low_d / 2 - t / 2, g.deck_h + g.low_side_h),
            "steel")  # fmt: skip
    # top frame on the back and the sides, back from the mid posts (the front stays open for the arms)
    for i, sx in enumerate((1, -1)):
        box(f"top_side{i}", (t / 2, (py - mid) / 2, t / 2), (sx * px, (py + mid) / 2, H - t / 2), "steel")
    box("top_back", (px, t / 2, t / 2), (0.0, py, H - t / 2), "steel")
    # dunnage: per socket a V stop in front of the foot (apex towards the front), and behind the part a comb of
    # two round rods parallel to the lean, in a V: only round sides touch the part, so no shoulder of its stepped
    # profile can hook under an edge (flat notch plates wedged the part against the floor)
    s = math.sqrt(0.5)
    a = math.radians(g.lean_deg)
    up = g.up
    back = np.array([0.0, math.cos(a), -math.sin(a)])  # perpendicular to the lean, away from the front
    s_mid, half = (g.comb_s[0] + g.comb_s[1]) / 2, (g.comb_s[1] - g.comb_s[0]) / 2
    for k in range(g.n_slots):
        x = g.slot_x(k)
        apex = np.array([x, g.row_y - CORE_R * math.sqrt(2.0)])
        for sign, tag in ((1, "r"), (-1, "l")):
            d = np.array([sign * s, s])  # from the apex backwards
            n = np.array([-sign * s, s])  # into the V
            c = apex + d * STOP_PLATE[0] / 2 - n * STOP_PLATE[1] / 2
            box(
                f"stop{k}{tag}", (STOP_PLATE[0] / 2, STOP_PLATE[1] / 2, g.stop_h / 2), (c[0], c[1], g.deck_h + g.stop_h / 2),
                "dunnage", euler=(0.0, 0.0, 45.0 * sign),
            )  # fmt: skip
        foot = g.foot(k)
        for sign, tag in ((1, "r"), (-1, "l")):
            c = foot + s_mid * up + (LOBE_R + ROD_R) * (sign * s * np.array([1.0, 0.0, 0.0]) + s * back)
            geoms.append(
                f'<geom name="comb{k}{tag}" type="capsule" size="{ROD_R:.4f} {half:.4f}" pos="{_f(c[0])} {_f(c[1])} {_f(c[2])}" '
                f'euler="{-g.lean_deg:.3f} 0 0" material="rod" group="2" density="0"/>'
            )
    # the rods hang from a bar behind them, carried by brackets on the side liners
    top = foot + g.comb_s[1] * up + (LOBE_R + ROD_R) * s * back
    bar_y, bar_z = top[1] + 0.032, top[2] + 0.004
    box("comb_bar", (L / 2 - t, 0.010, 0.014), (0.0, bar_y, bar_z), "dunnage")
    for k in range(g.n_slots):  # a short arm from the bar to the top of each rod pair
        box(f"comb_arm{k}", (0.022, 0.013, 0.005), (g.slot_x(k), top[1] + 0.012, bar_z), "dunnage", collide=False)
    for i, sx in enumerate((1, -1)):
        box(f"comb_bracket{i}", (0.02, 0.025, 0.025), (sx * (L / 2 - t - 0.02), bar_y, bar_z), "steel")

    _bay_hardware(skin, g, front_y, bay_top, bar_y, bar_z)
    # The open lower bay is braced at the rear, between the lower and intermediate rails.
    span, rise = L - 2 * t, 0.50 - t / 2 - g.lower_deck_h
    for sign in (-1, 1):
        decor.box(
            "steel",
            (math.hypot(span, rise) / 2, 0.004, 0.014),
            (0, py + sign * 0.005, g.lower_deck_h + rise / 2),
            0.002,
            turn=rot("y", sign * math.degrees(math.atan2(rise, span))),
        )
    # Light scuffs on the blue enamel of the handling frame.
    paint = plant_look.satin(61, 384, (0.075, 0.235, 0.43), 0.17)
    surfaces.scratches(np.random.default_rng(61), paint, 120, 0.07)
    surfaces.save_map(directory / "tex_steel.png", paint)
    surfaces.save_map(directory / "tex_liner.png", plant_look.satin(62, 256, (0.115, 0.13, 0.15), 0.18))
    surfaces.save_map(directory / "tex_yellow.png", plant_look.satin(63, 128, (0.88, 0.70, 0.08), 0.04))
    surfaces.save_map(directory / "tex_dunnage.png", plant_look.satin(64, 128, (0.13, 0.14, 0.15), 0.14))
    skin_assets, skin_geoms = skin.write(directory)
    decor_assets, decor_geoms = decor.write(directory)
    geoms += skin_geoms + decor_geoms
    meshes = "\n    ".join(skin_assets + decor_assets)
    newline = "\n"
    (directory / "model.xml").write_text(f"""<mujoco model="camshaft_rack">
  <compiler texturedir="." meshdir="."/>
  <default><geom friction="0.7 0.005 0.0001" solref="{HARD_SOLREF}" solimp="{HARD_SOLIMP}" solmix="{HARD_SOLMIX}"/></default>
  <asset>
    <texture name="t_steel" type="2d" file="tex_steel.png"/>
    <texture name="t_liner" type="2d" file="tex_liner.png"/>
    <texture name="t_yellow" type="2d" file="tex_yellow.png"/>
    <texture name="t_dunnage" type="2d" file="tex_dunnage.png"/>
    <material name="steel" texture="t_steel" specular="0.35" shininess="0.35"/>
    <material name="liner" texture="t_liner" specular="0.15" shininess="0.15"/>
    <material name="yellow" texture="t_yellow" specular="0.3" shininess="0.3"/>
    <material name="dunnage" texture="t_dunnage" specular="0.2" shininess="0.2"/>
    <material name="rod" rgba="0.075 0.075 0.085 1" specular="0.2" shininess="0.2"/>
    <material name="bolt" rgba="0.52 0.55 0.57 1" specular="0.7" shininess="0.7"/>
    {meshes}
  </asset>
  <worldbody>
    <body name="rack">
{newline.join("      " + s for s in geoms)}
    </body>
  </worldbody>
</mujoco>
""")


def rack_asset(geom: RackGeom, *, model_dir: str = "fixtures/camshaft_rack/v0") -> Path:
    parameters = rack_parameters(geom)
    return resolve_model(model_dir, parameters, lambda d: build_rack_asset(geom, d))
