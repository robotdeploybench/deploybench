"""Deterministic visual conditions, applied once before backend and renderer creation."""

from dataclasses import dataclass

import numpy as np

# Work surface, floor, walls and storage. Leave labels, warning paint and robot finishes alone.
PALETTES = {
    "original": None,
    "modern": ("bfc6cb", "4276ad", "e5e6e3", "285785"),
    "heavy": ("858e98", "86847e", "aeb0af", "bf602a"),
    "clean": ("e3e7e5", "86b99f", "ececea", "479290"),
    "workshop": ("ae7440", "958f82", "e1caab", "47665c"),
    "dark": ("555b62", "474d55", "848b94", "bb8536"),
}
LIGHTS = {"neutral": (1.0, 1.0, 1.0), "warm": (1.08, 0.96, 0.80), "cool": (0.82, 0.95, 1.08)}
_GROUPS = (
    "bench/laminate bench/wood bench/wood_side bench/ply workshop/maple_top conveyor/cream conveyor/hood station/aluminium station_far/aluminium",
    "floor",
    "room/wall_lo room/wall_hi hall/wall_lo hall/wall_hi workshop/wall surround/wall surround/paint",
    "bench/frame bench/tote bench/drawers hall/post hall/basket room/post room/tote bin/plastic bin/plastic_flat bin/plastic_rim bin/plastic_rib surround/rack_blue surround/bin_blue conveyor/blue workshop/bin_blue",
)
_GROUP = {name: i for i, group in enumerate(_GROUPS) for name in group.split()}


@dataclass(frozen=True)
class Appearance:
    style: str = "original"
    lighting: str = "neutral"
    seed: int = 0
    jitter_cameras: bool = False
    tint_objects: bool = False

    def __post_init__(self):
        if self.style not in PALETTES or self.lighting not in LIGHTS:
            raise ValueError(f"Unknown appearance: {self.style}, {self.lighting}")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("Appearance seed must be a nonnegative integer")

    def apply(self, model):
        """Recolour material textures while retaining their grain and painted markings."""
        import mujoco

        palette = PALETTES[self.style]
        surface, camera, object_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(self.seed).spawn(3)]
        tint = object_rng.uniform(0.83, 1, 3)
        role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        changed = set()
        if palette:
            colors = np.array([list(bytes.fromhex(v)) for v in palette]) / 255 * surface.uniform(0.94, 1.04, (4, 1))
        for j in range(model.nmat):
            name = model.material(j).name
            if self.tint_objects and name.startswith(("box_", "blank/", "camshaft_", "screw_")):
                model.mat_rgba[j, :3] *= tint
            if not palette or name not in _GROUP:
                continue
            group = _GROUP[name]
            color = colors[group]
            tex = model.mat_texid[j, role]
            if tex < 0:
                model.mat_rgba[j, :3] = color
            elif tex not in changed:
                changed.add(tex)
                start = model.tex_adr[tex]
                channels = model.tex_nchannel[tex]
                size = model.tex_width[tex] * model.tex_height[tex] * channels
                pixels = model.tex_data[start : start + size].reshape(-1, channels)[:, :3]
                grain = pixels.mean(axis=1)
                # Preserve contrasting safety stripes on the packing floor.
                mask = (pixels[:, 0] > 150) & (pixels[:, 1] > 100) & (pixels[:, 2] < 90) if group == 1 else None
                rgb = np.clip(color * 255 + (grain - grain.mean())[:, None], 0, 255).astype(np.uint8)
                if mask is not None:
                    rgb[mask] = pixels[mask]
                pixels[:] = rgb
            if group == 0:
                model.mat_specular[j] = 0.48 if self.style == "heavy" else 0.18
        if self.lighting != "neutral":
            model.light_diffuse[:] *= LIGHTS[self.lighting]
            model.vis.headlight.ambient[:] *= LIGHTS[self.lighting]
        if self.jitter_cameras:
            for j in range(model.ncam):
                if model.cam_bodyid[j] == 0:
                    model.cam_pos[j] += camera.uniform(-0.008, 0.008, 3)
