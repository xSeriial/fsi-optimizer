"""Selectable displacement supports for the FEM solver.

Supports are defined in the body frame in **lattice cells** (the same frame
and units as the geometry), so they stay valid when the physical scale ``dx``
changes. Each support fixes every node inside its region; ``fix_x`` /
``fix_y`` allow roller-type supports. All supports round-trip through
``to_dict``/``support_from_dict`` for agents and the MCP interface.

``ClampWall`` is the one support defined in the world frame: it fixes the part
of a body that touches or reaches into a channel wall. It must be turned into
a body-frame ``ClampHalfPlane`` with ``ClampWall.resolve`` once the body is
placed (``src.physics.case.setup`` does this).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Literal, get_args

import numpy as np

from src.physics.fem.mesh import TriMesh6

WallSide = Literal["bottom", "top"]
WALL_SIDES: tuple[str, ...] = get_args(WallSide)


@dataclass(frozen=True)
class Support(ABC):
    """A region of nodes with prescribed zero displacement.

    Attributes:
        fix_x: Whether the x displacement is fixed.
        fix_y: Whether the y displacement is fixed.
    """

    _registry: ClassVar[dict[str, type[Support]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Registers the subclass by class name.

        Args:
            **kwargs: Forwarded to the parent implementation.
        """
        super().__init_subclass__(**kwargs)
        Support._registry[cls.__name__] = cls

    @abstractmethod
    def contains(self, points: np.ndarray) -> np.ndarray:
        """Tests which body-frame points (lattice cells) lie in the region.

        Args:
            points: Positions, shape (n, 2).

        Returns:
            Boolean mask, shape (n,).
        """

    def nodes(self, mesh: TriMesh6) -> np.ndarray:
        """Selects the mesh nodes inside the region.

        Args:
            mesh: The mesh (coordinates in m).

        Returns:
            Node indices.
        """
        return np.flatnonzero(self.contains(mesh.nodes / mesh.dx))

    def to_dict(self) -> dict[str, Any]:
        """Serialises the support.

        Returns:
            ``{"type": <class name>, <parameters>...}``.
        """
        return {"type": type(self).__name__, **asdict(self)}


@dataclass(frozen=True)
class ClampCircle(Support):
    """Clamps all nodes within a circle, e.g. a mount or pin at the body origin.

    Attributes:
        center: Circle centre in the body frame (lattice cells); the default is
            the body reference point.
        radius: Circle radius in lattice cells.
        fix_x: Whether the x displacement is fixed.
        fix_y: Whether the y displacement is fixed.
    """

    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 2.0
    fix_x: bool = True
    fix_y: bool = True

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If ``radius`` is not positive or nothing is fixed.
        """
        if not np.all(np.isfinite(self.center)) or not np.isfinite(self.radius):
            raise ValueError("center and radius must be finite")
        if self.radius <= 0:
            raise ValueError("radius must be positive")
        if not (self.fix_x or self.fix_y):
            raise ValueError("a support must fix at least one direction")
        object.__setattr__(self, "center", tuple(map(float, self.center)))

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Tests which points lie in the circle.

        Args:
            points: Positions in lattice cells, shape (n, 2).

        Returns:
            Boolean mask, shape (n,).
        """
        d = np.linalg.norm(points - np.asarray(self.center), axis=1)
        return d <= self.radius * (1 + 1e-9)


@dataclass(frozen=True)
class ClampBox(Support):
    """Clamps all nodes within an axis-aligned box (body frame).

    Use it to clamp e.g. one side of a rectangle (cantilever) or the leading
    edge of an airfoil.

    Attributes:
        xmin: Lower x bound in lattice cells; ``None`` for unbounded.
        xmax: Upper x bound in lattice cells; ``None`` for unbounded.
        ymin: Lower y bound in lattice cells; ``None`` for unbounded.
        ymax: Upper y bound in lattice cells; ``None`` for unbounded.
        fix_x: Whether the x displacement is fixed.
        fix_y: Whether the y displacement is fixed.
    """

    xmin: float | None = None
    xmax: float | None = None
    ymin: float | None = None
    ymax: float | None = None
    fix_x: bool = True
    fix_y: bool = True

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If a lower bound exceeds its upper bound or nothing is
                fixed.
        """
        bounds = (self.xmin, self.xmax, self.ymin, self.ymax)
        if any(b is not None and np.isnan(b) for b in bounds):
            raise ValueError("box bounds must not be NaN")
        for lo, hi in ((self.xmin, self.xmax), (self.ymin, self.ymax)):
            if lo is not None and hi is not None and lo > hi:
                raise ValueError("box bounds must satisfy min <= max")
        if not (self.fix_x or self.fix_y):
            raise ValueError("a support must fix at least one direction")

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Tests which points lie in the box (bounds inclusive).

        Args:
            points: Positions in lattice cells, shape (n, 2).

        Returns:
            Boolean mask, shape (n,).
        """
        tol = 1e-9 * max(1.0, float(np.abs(points).max(initial=1.0)))
        mask = np.ones(len(points), dtype=bool)
        for k, lo, hi in ((0, self.xmin, self.xmax), (1, self.ymin, self.ymax)):
            if lo is not None:
                mask &= points[:, k] >= lo - tol
            if hi is not None:
                mask &= points[:, k] <= hi + tol
        return mask


@dataclass(frozen=True)
class ClampHalfPlane(Support):
    """Clamps all nodes on one side of a straight line (body frame).

    A node at ``p`` is clamped when ``(p - point) . normal >= 0``.

    Attributes:
        point: A point on the boundary line in the body frame (lattice cells).
        normal: Direction pointing into the clamped side; normalised on
            construction.
        fix_x: Whether the x displacement is fixed.
        fix_y: Whether the y displacement is fixed.
    """

    point: tuple[float, float] = (0.0, 0.0)
    normal: tuple[float, float] = (0.0, -1.0)
    fix_x: bool = True
    fix_y: bool = True

    def __post_init__(self) -> None:
        """Validates the parameters and normalises ``normal``.

        Raises:
            ValueError: If a value is not finite, ``normal`` is zero or nothing
                is fixed.
        """
        point = tuple(map(float, self.point))
        normal = np.asarray(tuple(map(float, self.normal)))
        if len(point) != 2 or normal.shape != (2,):
            raise ValueError("point and normal must have two components")
        if not (np.all(np.isfinite(point)) and np.all(np.isfinite(normal))):
            raise ValueError("point and normal must be finite")
        length = float(np.linalg.norm(normal))
        if length == 0:
            raise ValueError("normal must not be zero")
        if not (self.fix_x or self.fix_y):
            raise ValueError("a support must fix at least one direction")
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "normal", tuple(float(v) for v in normal / length))

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Tests which points lie on the clamped side (line inclusive).

        Args:
            points: Positions in lattice cells, shape (n, 2).

        Returns:
            Boolean mask, shape (n,).
        """
        d = (points - np.asarray(self.point)) @ np.asarray(self.normal)
        return d >= -1e-6


@dataclass(frozen=True)
class ClampWall(Support):
    """Fixes a body to a channel wall it touches or reaches into.

    Every node within ``depth`` of the wall line, or beyond it, is clamped. The
    wall lies in the world frame, so this support has to be resolved against
    the body placement with ``resolve`` before it can select nodes.

    Attributes:
        wall: ``"bottom"`` or ``"top"``.
        depth: Extent of the clamped band on the fluid side of the wall line
            (lattice cells in the solver, m in a case); 0 clamps only what
            lies on or beyond the wall line. A case clamps at least one FEM
            element (``src.physics.case.setup.resolve_supports``).
        fix_x: Whether the x displacement is fixed.
        fix_y: Whether the y displacement is fixed.
    """

    wall: WallSide = "bottom"
    depth: float = 0.0
    fix_x: bool = True
    fix_y: bool = True

    def __post_init__(self) -> None:
        """Validates the parameters.

        Raises:
            ValueError: If the wall is unknown, the depth is negative or not
                finite, or nothing is fixed.
        """
        if self.wall not in WALL_SIDES:
            raise ValueError(f"unknown wall {self.wall!r}; choose from {WALL_SIDES}")
        if (
            isinstance(self.depth, bool)
            or not isinstance(self.depth, int | float)
            or not np.isfinite(self.depth)
            or self.depth < 0
        ):
            raise ValueError(f"depth must be a finite number >= 0, got {self.depth!r}")
        if not (self.fix_x or self.fix_y):
            raise ValueError("a support must fix at least one direction")
        object.__setattr__(self, "depth", float(self.depth))

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Always raises: the wall is not in the body frame.

        Args:
            points: Positions in lattice cells, shape (n, 2).

        Raises:
            ValueError: Always; call ``resolve`` first.
        """
        raise ValueError(
            "ClampWall must be resolved against the body placement "
            "(ClampWall.resolve) before it can select nodes"
        )

    def resolve(
        self, position: tuple[float, float], angle: float, wall_y: float
    ) -> ClampHalfPlane:
        """Converts the support to the body frame of a placed body.

        Args:
            position: Lattice position of the body reference point.
            angle: Counter-clockwise body rotation in radians.
            wall_y: Lattice y coordinate of the wall line.

        Returns:
            The equivalent body-frame half-plane clamp.
        """
        sign = -1.0 if self.wall == "bottom" else 1.0  # into the wall
        n_world = np.array([0.0, sign])
        p_world = np.array([float(position[0]), wall_y - sign * self.depth])
        c, s = np.cos(angle), np.sin(angle)
        rot_t = np.array([[c, s], [-s, c]])  # inverse rotation
        p_body = rot_t @ (p_world - np.asarray(position, dtype=float))
        return ClampHalfPlane(
            point=(float(p_body[0]), float(p_body[1])),
            normal=tuple(float(v) for v in rot_t @ n_world),
            fix_x=self.fix_x,
            fix_y=self.fix_y,
        )


def support_from_dict(data: dict[str, Any]) -> Support:
    """Builds a support from ``to_dict`` output.

    Args:
        data: Dictionary with a ``type`` key and the constructor parameters.

    Returns:
        The support.

    Raises:
        ValueError: If the type is unknown or the parameters are invalid.
    """
    params = dict(data)
    name = params.pop("type", None)
    cls = Support._registry.get(name) if isinstance(name, str) else None
    if cls is None:
        raise ValueError(f"unknown support type {name!r}")
    for key in ("center", "point", "normal"):
        if key in params:
            params[key] = tuple(params[key])
    try:
        return cls(**params)  # type: ignore[call-arg]
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {name}: {exc}") from exc


def fixed_dofs(mesh: TriMesh6, supports: list[Support]) -> np.ndarray:
    """Collects the constrained degrees of freedom of all supports.

    A rigid body motion must be impossible: at least two distinct points must
    be fixed and both directions must be constrained somewhere. A rotation about
    a single fixed point is detected by requiring that the fixed DOFs are not
    all at one node.

    Args:
        mesh: The mesh.
        supports: The supports.

    Returns:
        Sorted unique DOF indices (``2 node + direction``).

    Raises:
        ValueError: If no support is given, a support catches no node, or the
            supports leave a rigid-body mode free.
    """
    if not supports:
        raise ValueError("at least one support is required")
    dofs = []
    for sup in supports:
        nodes = sup.nodes(mesh)
        if len(nodes) == 0:
            raise ValueError(f"support {sup.to_dict()} contains no mesh node")
        if sup.fix_x:
            dofs.append(2 * nodes)
        if sup.fix_y:
            dofs.append(2 * nodes + 1)
    out = np.unique(np.concatenate(dofs))
    _check_rigid_modes(mesh, out)
    return out


def _check_rigid_modes(mesh: TriMesh6, dofs: np.ndarray) -> None:
    """Raises if the constrained DOFs cannot suppress all rigid-body modes."""
    pts = mesh.nodes / mesh.dx
    c = pts.mean(axis=0)
    modes = np.zeros((mesh.n_dofs, 3))
    modes[0::2, 0] = 1.0
    modes[1::2, 1] = 1.0
    modes[0::2, 2] = -(pts[:, 1] - c[1])
    modes[1::2, 2] = pts[:, 0] - c[0]
    sv = np.linalg.svd(modes[dofs], compute_uv=False)
    scale = np.linalg.norm(pts - c, axis=1).max()
    if len(sv) < 3 or sv.min() < 1e-6 * max(scale, 1.0):
        raise ValueError(
            "supports leave a rigid-body mode free (fix at least two distinct "
            "points, or a region, in both directions)"
        )
