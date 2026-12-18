"""V-block cradles for long round parts, drawn by code (collision boxes plus a plain look).

A cradle is a pair of plates meeting at 90 degrees along an axis: a round part of radius ``r``
lying in it has its axis ``r * sqrt(2)`` above the groove line. Conveyor carriers and rack trays
use the same cradle, so a part seated on one is seated the same way on the other.
"""

from __future__ import annotations

import math

# rgba of a cradle that carries a textured material: white leaves the material's map as it is. A dark rgba
# multiplies the (already dark) map, and the cradles rendered as flat black cut-outs with no shading.
SHADED = "1 1 1 1"
PLATE = 0.038  # m, length of one plate along its incline
THICK = 0.010  # m
SEAT_FACTOR = math.sqrt(2.0)  # axis height above the groove line, in radii of the seated round part


def vblock(name: str, x: float, y: float, z_groove: float, width: float, rgba: str, extra: str = "") -> list[str]:
    """Two collision plates of a V-groove whose axis runs along y, at (x, y), groove line at ``z_groove``.

    ``width`` is the extent along y. The plates are boxes rotated 45 degrees about y.
    """
    s = math.sqrt(0.5)
    out = []
    for sign, tag in ((1, "r"), (-1, "l")):
        cx = x + sign * s * PLATE / 2 + sign * s * THICK / 2
        cz = z_groove + s * PLATE / 2 - s * THICK / 2
        out.append(
            f'<geom name="{name}_{tag}" type="box" size="{PLATE / 2:.4f} {width / 2:.4f} {THICK / 2:.4f}" '
            f'pos="{cx:.5f} {y:.5f} {cz:.5f}" euler="0 {-45 * sign} 0" rgba="{rgba}" {extra}/>'
        )
    return out
