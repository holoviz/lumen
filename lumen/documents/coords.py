"""Unrotated PDF user space, original origin, x right and y up."""

from dataclasses import dataclass
from math import isfinite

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
