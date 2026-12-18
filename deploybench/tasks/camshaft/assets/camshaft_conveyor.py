"""Camshaft conveyor: a slat chain running in a steel trough; each slat carries one camshaft in its pockets.

The chain is modelled as ``n_carriers`` slats, each a body on a slide joint along the travel axis; the
task process moves them (and wraps one from the downstream to the upstream end under the covers).
Parts lie across the line, their axes along y, one per slat: two V-block pockets under the end journals
carry a part (collision), two more under the inner journals are drawn only.

Frame: x' points upstream, the origin is on the floor at the downstream end of the chain, y is across
the line (the part axis), z up. Slats travel towards -x'. Slat k sits at x' = L - pitch/2 at slide
position 0 and moves to x' = -pitch/2 at slide position L (L = n_carriers * pitch), so slide position
q is the distance travelled.

Collision: the trough walls with their lips, the covers and the slats with their two outer pockets, all
boxes in the hidden geom group 3 (the same boxes that were drawn before; nothing of the physics reads
the look). The housing, the bed and the inner pockets do not collide.

Look (artistic, not measured, after the source clip; nothing sampled from it; ``plant_look``): one
mesh per material over those boxes. The trough walls are folded stainless sheet (a rounded fold, a lip
with a hem); a cover plate with button screws lies between the walls over each end, on side brackets,
and a sheet closes each end; the cream housing has eased edges, access panels with quarter-turn
fasteners, a louvre panel and a stainless trim, on a recessed plinth; the slats have eased edges and
moulded black V blocks. All dimensions are assumptions (see ``deploybench.tasks.camshaft.params``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from deploybench.core.assets import resolve_model
from deploybench.tasks.camshaft.assets import cradle, plant_look
from deploybench.tasks.camshaft.assets.cradle import SHADED
from deploybench.tasks.camshaft.assets.plant_look import HIDDEN_GROUP, Look, rot
from deploybench.tasks.common.assets import geometry as meshkit
from deploybench.tasks.common.assets.fixtures import surfaces

DESIGN = "conveyor-trough-3"
INNER_POCKETS = 0.084  # m: drawn pockets under the inner journals (|y|), look only
INNER_POCKET_W = 0.018  # m: their width along the part axis
SHEET = 0.004  # m: drawn thickness of the trough's sheet
# material -> size in metres of one repeat of its map (None: a plain colour)
SKIN = {"steel": 0.30, "hood": 0.30, "plastic": 0.10, "bolt": None, "dark": None, "blue": None}
DECOR = {"steel": 0.30, "cream": 0.60, "plastic": 0.10, "dark": None, "bolt": None}


@dataclass(frozen=True)
class ConveyorGeom:
    n_carriers: int = 14
    pitch: float = 0.075  # m between slats
    slat_len: float = 0.54  # m across the line (y); a part is up to ~0.50 m long
    slat_t: float = 0.012  # m
    slat_top: float = 0.8535  # m above the floor
    groove_above_slat: float = 0.006  # m: V groove line above the slat top
    support_y: float = 0.168  # m: the pockets that carry a part sit under its first and last journal
    support_w: float = 0.026  # m: pocket width along the part axis
    hood_far: float = 0.10  # m: upstream cover length (where empty slats come out)
    hood_near: float = 0.0  # m: downstream cover, from x' = -pitch to this x'
    hood_clear: float = 0.060  # m: cover underside above the slat top
    wall_h: float = 0.070  # m: trough walls above the slat top

    @property
    def loop(self) -> float:
        return self.n_carriers * self.pitch


def conveyor_parameters(geom: ConveyorGeom) -> dict:
    return {**asdict(geom), "design": DESIGN}


def _wall_section(wall_y: float, z_low: float, wall_top: float, side: int):
    """Section (y, z) of one trough wall: sheet standing at ``wall_y``, folded outwards into a lip at ``wall_top``
    with a short hem turned down at its edge."""
    fold, hem, out = 0.006, 0.004, 0.031
    z = wall_top + 0.003 - SHEET / 2  # the lip's top face is the collision lip's
    line = [
        (wall_y, z_low),
        *plant_look.arc((wall_y + fold, z - fold), fold, 180.0, 90.0),
        *plant_look.arc((wall_y + out - hem, z - hem), hem, 90.0, 0.0, 3),
        (wall_y + out, z - hem - 0.003),
    ]
    return plant_look.strip_outline([(side * y, zz) for y, zz in line], SHEET)


def _slat_detail(slat: Look, inner_pockets: Look, g: ConveyorGeom) -> None:
    """The chain hardware travels with the shared slat. Dimensions are artistic."""
    # Drainage recesses down the centre, with a narrow pressed steel lip.
    for sign in (-1, 1):
        for size, material, z in ((0.010, "slat", 0.0003), (0.007, "dark", 0.0006)):
            outline = meshkit.rounded_rectangle(size, 0.105 + size, size * 0.45)
            slat.add(material, meshkit.prism(outline, 0.0006), (sign * 0.019, 0, z))
        # Two rows of countersunk socket screws at each chain attachment.
        y = sign * (g.slat_len / 2 - 0.019)
        for x in (-0.018, 0.018):
            slat.cylinder("dark", 0.008, 0.0008, (x, y, 0), segments=16)
            slat.cylinder("bolt", 0.0058, 0.001, (x, y, 0.0004), "z", 0.0003, 16)
            slat.cylinder("dark", 0.003, 0.0006, (x, y, 0.0009), segments=6)
        # The dark side plates carry the ends of the hinge pins.
        end = sign * g.slat_len / 2
        slat.box(
            "plastic",
            (g.pitch / 2 - 0.005, 0.0012, g.slat_t / 2),
            (0, end + sign * 0.0012, -g.slat_t / 2),
            0.0008,
            segments=1,
        )
        for x in (-0.023, 0.023):
            slat.cylinder("bolt", 0.0045, 0.002, (x, end + sign * 0.0034, -g.slat_t / 2), "y", 0.0004, 12)
        # Moulded V-block inserts. The lighter contact strips follow the 45-degree
        # faces, flush to within 0.1 mm. End plugs sit below the bearing surface.
        for pocket, y, width in ((slat, g.support_y, g.support_w), (inner_pockets, INNER_POCKETS, INNER_POCKET_W)):
            for side in (-1, 1):
                z = g.groove_above_slat + 0.013
                pocket.box(
                    "slat",
                    (0.013, width / 2 - 0.002, 0.00025),
                    (side * 0.01315, sign * y, z - 0.00015),
                    0.0001,
                    turn=rot("y", -45 * side),
                    segments=1,
                )
                for face in (-1, 1):
                    pos = (side * 0.021, sign * y + face * width / 2, z + 0.001)
                    pocket.cylinder("slat", 0.0035, 0.0008, pos, "y", 0.0002, 10)


def _metal_maps(directory: Path, g: ConveyorGeom) -> None:
    """Brush along the folded rails, with a darker return towards the bed and oil near the pockets."""
    steel = plant_look.brushed_steel(51, 384, (0.55, 0.56, 0.57), 0.095)
    # The box projection uses z on vertical faces, y on the folded horizontal lip.
    z = (1 - (np.arange(len(steel)) + 0.5) / len(steel)) * SKIN["steel"]
    t = ((z - g.slat_top + 0.04) % SKIN["steel"]) - 0.04
    band = np.interp(
        t, [-0.04, 0.0, 0.015, 0.045, 0.059, 0.067, 0.095, 0.26], [1.0, 0.55, 0.76, 1.12, 0.84, 1.39, 1.05, 1.0]
    )
    surfaces.save_map(directory / "tex_steel.png", steel * band[:, None, None])
    slat = plant_look.brushed_steel(52, 512, (0.24, 0.25, 0.26), 0.14)
    v = (np.arange(len(slat)) + 0.5) / len(slat)
    y = np.minimum(v, 1 - v) * g.slat_len
    for centre, width in ((g.support_y, g.support_w), (INNER_POCKETS, INNER_POCKET_W)):
        gap = np.maximum(abs(y - centre) - width / 2, 0.0)
        slat *= (1 - 0.41 * np.exp(-gap / 0.008))[:, None, None]
    surfaces.save_map(directory / "tex_slat.png", slat)


def build_conveyor_asset(geom: ConveyorGeom, directory: Path) -> None:
    """Export the fixture as ``model.xml``, loadable directly by MuJoCo."""
    g = geom
    directory.mkdir(parents=True, exist_ok=True)
    static: list[str] = []
    skin = Look("trough", SKIN)  # drawn over what collides
    decor = Look("housing", DECOR)  # drawn only

    def solid(name: str, half, pos, material: str) -> None:
        """A collision box, hidden: its look is in ``skin``."""
        at = " ".join(f"{v:.4f}" for v in pos)
        hs = " ".join(f"{v:.4f}" for v in half)
        static.append(
            f'<geom name="{name}" type="box" size="{hs}" pos="{at}" material="{material}" '
            f'group="{HIDDEN_GROUP}" density="0"/>'
        )

    loop = g.loop
    bed_top = g.slat_top - g.slat_t - 0.003
    bed_t = 0.008
    x0, x1 = -g.pitch - 0.02, loop + 0.02
    xm, hx = (x0 + x1) / 2, (x1 - x0) / 2
    wall_y = g.slat_len / 2 + 0.022
    wall_top = g.slat_top + g.wall_h
    # bed under the slats (a plain dark box, look only) and the housing down to the floor
    at = f"{xm:.4f} 0.0000 {bed_top - bed_t / 2:.4f}"
    static.append(
        f'<geom name="bed" type="box" size="{hx:.4f} {wall_y:.4f} {bed_t / 2:.4f}" pos="{at}" material="dark" '
        f"{plant_look.LOOK_ATTRS}/>"
    )
    house_top = bed_top - bed_t
    plinth = 0.08
    house_y = wall_y + 0.012
    house_h = (house_top - plinth) / 2
    decor.box("cream", (hx, house_y, house_h), (xm, 0.0, plinth + house_h), 0.006)
    decor.box("dark", (hx - 0.02, wall_y - 0.01, plinth / 2), (xm, 0.0, plinth / 2), 0.004)
    panel_lo, panel_hi = plinth + 0.035, house_top - 0.075
    panel_z, panel_h = (panel_lo + panel_hi) / 2, (panel_hi - panel_lo) / 2
    for sy in (1, -1):
        # stainless trim under the trough and three access panels with quarter-turn fasteners; louvres in the middle
        decor.box("steel", (hx - 0.004, 0.0015, 0.006), (xm, sy * (house_y + 0.0015), house_top - 0.05), 0.001)
        width = (2 * hx - 0.10) / 3
        for k in range(3):
            cx = x0 + 0.03 + width / 2 + k * (width + 0.02)
            y = sy * (house_y + 0.0010)
            decor.box("cream", (width / 2, 0.0015, panel_h), (cx, y, panel_z), 0.001)
            for dx in (-1, 1):
                for dz in (-1, 1):
                    screw = (cx + dx * (width / 2 - 0.022), sy * (house_y + 0.0028), panel_z + dz * (panel_h - 0.022))
                    decor.cylinder("bolt", 0.006, 0.0012, screw, "y", 0.0004, 12)
            if k == 1:
                for j in range(7):
                    slot = (cx, sy * (house_y + 0.0024), panel_lo + 0.07 + j * 0.022)
                    decor.box("dark", (width / 2 - 0.06, 0.0006, 0.005), slot, 0.0004)
    for sx, x_end in ((-1, x0), (1, x1)):  # one panel on each end of the housing
        decor.box("cream", (0.0015, wall_y - 0.03, panel_h), (x_end + sx * 0.0010, 0.0, panel_z), 0.001)
        for dy in (-1, 1):
            for dz in (-1, 1):
                screw = (x_end + sx * 0.0028, dy * (wall_y - 0.052), panel_z + dz * (panel_h - 0.022))
                decor.cylinder("bolt", 0.006, 0.0012, screw, "x", 0.0004, 12)
        # a stainless sheet closes the end of the trough between the walls, up to the cover
        top = g.slat_top + g.hood_clear + 0.006
        end = (0.0015, wall_y - 0.004, (top - house_top) / 2)
        decor.box("steel", end, (x_end - sx * 0.0015, 0.0, house_top + end[2]), 0.001)
        # Hinges, a panel latch and pressed vents on the exposed end doors.
        for z in (panel_lo + 0.09, panel_hi - 0.09):
            decor.cylinder("steel", 0.006, 0.065, (x_end + sx * 0.006, wall_y - 0.03, z), "z", 0.001)
        latch = (x_end + sx * 0.004, -wall_y + 0.065, panel_z)
        decor.cylinder("dark", 0.019, 0.005, latch, "x", 0.001)
        decor.cylinder("bolt", 0.012, 0.009, latch, "x", 0.001)
        for j in range(6):
            z = panel_lo + 0.08 + j * 0.023
            decor.box("dark", (0.0007, 0.135, 0.005), (x_end + sx * 0.003, 0, z), 0.0004, segments=1)
            decor.box(
                "cream",
                (0.003, 0.137, 0.004),
                (x_end + sx * 0.005, 0, z + 0.005),
                0.001,
                turn=rot("y", -sx * 30),
                segments=1,
            )
    # trough: walls along the line with a folded lip
    wall_low = bed_top - 0.04
    for i, sy in enumerate((1, -1)):
        h = wall_top - wall_low
        solid(f"wall{i}", (hx, 0.003, h / 2), (xm, sy * wall_y, wall_low + h / 2), "steel")
        solid(f"lip{i}", (hx, 0.018, 0.003), (xm, sy * (wall_y + 0.015), wall_top), "steel")
        skin.add("steel", meshkit.prism(_wall_section(wall_y, wall_low, wall_top, sy), 2 * hx), (xm, 0, 0), "x")
        # Edge guide and its recessed fasteners, below the rim and outside the moving slats.
        skin.box("dark", (hx - 0.002, 0.001, 0.008), (xm, sy * (wall_y - 0.003), g.slat_top + 0.012), 0.0006)
        for x in np.linspace(x0 + 0.035, x1 - 0.035, 8):
            skin.cylinder("bolt", 0.005, 0.002, (x, sy * (wall_y - 0.005), g.slat_top + 0.012), "y", 0.0006, 12)
            skin.cylinder("dark", 0.006, 0.0008, (x, sy * (wall_y + 0.015), wall_top + 0.003), segments=12)
            skin.cylinder("bolt", 0.004, 0.0014, (x, sy * (wall_y + 0.015), wall_top + 0.0036), "z", 0.0004, 12)
    # covers where the slats wrap: roof and two side panels each. Drawn as a plate lying between the walls (the
    # walls and lips run on past it) and a bracket outside each wall, under the lip
    hood_top = g.slat_top + g.hood_clear
    for tag, xa, xb in (("far", loop - g.hood_far, x1), ("near", x0, g.hood_near)):
        cx, h = (xa + xb) / 2, (xb - xa) / 2
        solid(f"hood_{tag}_roof", (h, wall_y + 0.02, 0.004), (cx, 0.0, hood_top + 0.004), "hood")
        inner = wall_y - 0.003
        outline = meshkit.rounded_rectangle(2 * h, 2 * inner - 0.001, 0.004)
        skin.add("hood", meshkit.plate(outline, 0.008, chamfer=0.0012), (cx, 0.0, hood_top))
        # Cobalt keeper rails on the service covers, as seen at the end of the line.
        for sign in (-1, 1):
            y = sign * (inner - 0.016)
            skin.box("blue", (h - 0.005, 0.009, 0.001), (cx, y, hood_top + 0.009), 0.0006)
        for dx in (-1, 1):
            for dy in (-1, 1):
                screw = (cx + dx * (h - 0.014), dy * (inner - 0.016), hood_top + 0.0106)
                skin.cylinder("bolt", 0.0045, 0.0012, screw, "z", 0.0005, 12)
        for i, sy in enumerate((1, -1)):
            half = (h, 0.004, (hood_top - g.slat_top) / 2 + 0.01)
            pos = (cx, sy * (wall_y + 0.012), g.slat_top + (hood_top - g.slat_top) / 2 - 0.006)
            solid(f"hood_{tag}_side{i}", half, pos, "hood")
            skin.box("hood", half, pos, 0.0015)

    _metal_maps(directory, g)
    surfaces.save_map(directory / "tex_hood.png", plant_look.brushed_steel(53, 256, (0.56, 0.57, 0.57), 0.05))
    surfaces.save_map(directory / "tex_cream.png", plant_look.satin(55, 256, (0.80, 0.77, 0.68), 0.02))
    surfaces.save_map(directory / "tex_plastic.png", plant_look.satin(54, 128, (0.105, 0.115, 0.13), 0.18))

    # one slat with its pockets, drawn once and used by every carrier (carrier frame: origin on the slat's top)
    slat = Look("slat", {"slat": g.slat_len, "plastic": SKIN["plastic"], "bolt": None, "dark": None})
    inner_pockets = Look("pockets", {"plastic": SKIN["plastic"], "slat": g.slat_len})
    slat_half = (g.pitch / 2 - 0.0025, g.slat_len / 2, g.slat_t / 2)
    slat.box("slat", slat_half, (0.0, 0.0, -g.slat_t / 2), 0.0015)
    vee = plant_look.vee_outline(cradle.PLATE, cradle.THICK, g.groove_above_slat)
    upright = rot("x", 90.0)  # a section drawn in (x, z), extruded along y
    for sy in (1, -1):
        slat.add("plastic", meshkit.prism(vee, g.support_w), (0.0, sy * g.support_y, 0.0), turn=upright)
        slat.box("plastic", (0.012, g.support_w / 2, g.groove_above_slat / 2),
                 (0.0, sy * g.support_y, g.groove_above_slat / 2), 0.0008)  # fmt: skip
        inner_pockets.add("plastic", meshkit.prism(vee, INNER_POCKET_W), (0.0, sy * INNER_POCKETS, 0.0), turn=upright)
    _slat_detail(slat, inner_pockets, g)
    slat_assets, slat_geoms = slat.write(directory)
    pocket_assets, pocket_geoms = inner_pockets.write(directory)

    carriers = []
    for k in range(g.n_carriers):
        geoms = [
            f'<geom name="slat{k:02d}" type="box" size="{slat_half[0]:.4f} {slat_half[1]:.4f} {slat_half[2]:.4f}" '
            f'pos="0 0 {-g.slat_t / 2:.4f}" material="slat" density="2700" group="{HIDDEN_GROUP}"/>'
        ]
        for sy, tag in ((1, "p"), (-1, "n")):
            geoms += cradle.vblock(
                f"v{k:02d}{tag}", 0.0, sy * g.support_y, g.groove_above_slat, g.support_w,
                rgba=SHADED, extra=f'material="plastic" density="1100" group="{HIDDEN_GROUP}"',
            )  # fmt: skip
            geoms.append(
                f'<geom name="base{k:02d}{tag}" type="box" size="0.012 {g.support_w / 2:.4f} {g.groove_above_slat / 2:.4f}" '
                f'pos="0 {sy * g.support_y:.4f} {g.groove_above_slat / 2:.4f}" material="plastic" density="1100" '
                f'group="{HIDDEN_GROUP}"/>'
            )
        geoms += [s.replace('name="', f'name="c{k:02d}_') for s in slat_geoms + pocket_geoms]
        carriers.append(
            f'<body name="carrier{k:02d}" pos="{loop - g.pitch / 2:.5f} 0 {g.slat_top:.5f}">\n'
            f'        <joint name="slide{k:02d}" type="slide" axis="-1 0 0" damping="0" armature="0.5"/>\n'
            + "\n".join("        " + s for s in geoms)
            + "\n      </body>"
        )
    skin_assets, skin_geoms = skin.write(directory)
    decor_assets, decor_geoms = decor.write(directory)
    static += skin_geoms + decor_geoms
    meshes = "\n    ".join(skin_assets + decor_assets + slat_assets + pocket_assets)
    newline = "\n"
    (directory / "model.xml").write_text(f"""<mujoco model="camshaft_conveyor">
  <compiler texturedir="." meshdir="."/>
  <default><geom friction="0.7 0.005 0.0001"/></default>
  <asset>
    <texture name="t_steel" type="2d" file="tex_steel.png"/>
    <texture name="t_slat" type="2d" file="tex_slat.png"/>
    <texture name="t_hood" type="2d" file="tex_hood.png"/>
    <texture name="t_cream" type="2d" file="tex_cream.png"/>
    <texture name="t_plastic" type="2d" file="tex_plastic.png"/>
    <material name="steel" texture="t_steel" specular="0.6" shininess="0.55"/>
    <material name="slat" texture="t_slat" specular="0.3" shininess="0.3"/>
    <material name="hood" texture="t_hood" specular="0.5" shininess="0.5"/>
    <material name="cream" texture="t_cream" specular="0.15" shininess="0.2"/>
    <material name="plastic" texture="t_plastic" specular="0.2" shininess="0.2"/>
    <material name="blue" rgba="0.08 0.23 0.44 1" specular="0.3" shininess="0.45"/>
    <material name="dark" rgba="0.06 0.06 0.065 1"/>
    <material name="bolt" rgba="0.48 0.5 0.53 1" specular="0.7" shininess="0.7"/>
    {meshes}
  </asset>
  <worldbody>
    <body name="conveyor">
{newline.join("      " + s for s in static)}
    </body>
      {newline.join(carriers)}
  </worldbody>
</mujoco>
""")


def conveyor_asset(geom: ConveyorGeom, *, model_dir: str = "fixtures/camshaft_conveyor/v0") -> Path:
    parameters = conveyor_parameters(geom)
    return resolve_model(model_dir, parameters, lambda d: build_conveyor_asset(geom, d))
