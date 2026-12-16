"""Parametric 2D geometry for the immersed-boundary solver."""

from src.geometry.base import Geometry, MarkerSet, PlacedGeometry
from src.geometry.naca import NACA4
from src.geometry.primitives import Cylinder, Ellipse, Rectangle

__all__ = [
    "NACA4",
    "Cylinder",
    "Ellipse",
    "Geometry",
    "MarkerSet",
    "PlacedGeometry",
    "Rectangle",
]
