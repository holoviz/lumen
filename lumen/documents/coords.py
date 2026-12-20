"""Unrotated PDF user space, original origin, x right and y up."""

from dataclasses import dataclass
from math import cos, isfinite, sin

type Box = tuple[float, float, float, float]
type Point = tuple[float, float]
type Quad = tuple[Point, Point, Point, Point]


def box(values) -> Box:
    left, bottom, right, top = values
    if not all(map(isfinite, values)) or left > right or bottom > top:
        raise ValueError('Invalid PDF coordinates.')
    return left, bottom, right, top


def quad(values) -> Quad:
    """Clockwise from top left. Do not apply page rotation or subtract the crop."""
    left, bottom, right, top = box(values)
    return (left, top), (right, top), (right, bottom), (left, bottom)


@dataclass(frozen=True, slots=True)
class PageGeometry:
    media_box: Box
    crop_box: Box
    rotation: int
    user_unit: float

    def __post_init__(self):
        if self.rotation not in (0, 90, 180, 270) or not isfinite(self.user_unit) or self.user_unit <= 0:
            raise ValueError('Invalid PDF page geometry.')

    @property
    def visible(self) -> Box:
        l, b, r, t = self.media_box
        x, y, x1, y1 = self.crop_box
        return max(l, x), max(b, y), min(r, x1), min(t, y1)

    def matches_raster(self, width, height, dpi):
        l, b, r, t = self.visible
        if self.rotation in (90, 270):
            width, height = height, width
        scale = dpi / 72 * self.user_unit
        # PDFium rounds the page size to float before rounding up to device pixels.
        return abs(width - (r - l) * scale) <= 1 and abs(height - (t - b) * scale) <= 1

    def raster_quad(self, width: int, height: int, bounds: Box, *, deskew: float = 0) -> Quad:
        """Undo a clockwise centre deskew (radians), device scaling, /Rotate and crop."""
        l, b, r, t = self.visible
        if r <= l or t <= b or width <= 0 or height <= 0:
            raise ValueError('Invalid raster geometry.')
        c, s = cos(deskew), sin(deskew)

        def point(px, py):
            dx, dy = px - width / 2, py - height / 2
            u = .5 + (dx * c + dy * s) / width
            v = .5 + (dy * c - dx * s) / height
            for _ in range(self.rotation // 90):
                u, v = v, 1 - u
            return l + u * (r - l), t - v * (t - b)

        left, top, right, bottom = box(bounds)
        return point(left, top), point(right, top), point(right, bottom), point(left, bottom)
