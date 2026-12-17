"""Shared typeface for the README cover and visual review sheets."""

from pathlib import Path


def space_grotesk(size: int, weight: int = 500):
    from PIL import ImageFont

    package = Path(__file__).resolve().parents[1]
    fonts = package / "fonts"
    if not fonts.is_dir():
        fonts = package.parent / "docs/site/fonts"
    font = ImageFont.truetype(fonts / "SpaceGrotesk.ttf", size)
    font.set_variation_by_axes([weight])
    return font
