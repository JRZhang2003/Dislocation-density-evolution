"""Physics helpers for 2D two-dislocation system with periodic boundaries."""

from __future__ import annotations

import numpy as np


def minimum_image(delta: np.ndarray, box_length: float) -> np.ndarray:
    """
    Apply minimum image convention to one coordinate delta under PBC.

    Parameters
    ----------
    delta:
        Relative displacement array.
    box_length:
        Box size along this coordinate.
    """
    return delta - box_length * np.round(delta / box_length)


def relative_position_minimum_image(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    box_lx: float,
    box_ly: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute relative position (x2-x1, y2-y1) with minimum image convention."""
    dx = minimum_image(x2 - x1, box_lx)
    dy = minimum_image(y2 - y1, box_ly)
    return dx, dy


def tau_internal(
    x_geom: np.ndarray,
    y_geom: np.ndarray,
    s1s2: np.ndarray,
    core_eps: float = 1e-6,
) -> np.ndarray:
    """
    Compute analytic interaction stress feature:
    tau_int = s1*s2 * x*(x^2-y^2)/(x^2+y^2)^2

    core_eps regularizes denominator near r=0.
    """
    x2 = x_geom * x_geom
    y2 = y_geom * y_geom
    r2 = x2 + y2 + core_eps * core_eps
    numerator = x_geom * (x2 - y2)
    return s1s2 * numerator / (r2 * r2)


def tau_image(
    x_geom: np.ndarray,
    y_geom: np.ndarray,
    s1s2: np.ndarray,
    box_lx: float,
    box_ly: float,
    image_order: int = 3,
    core_eps: float = 1e-6,
) -> np.ndarray:
    """
    Compute image stress from periodic image cells using lattice summation:
    tau_image = s1*s2 * sum_{(nx,ny)!=0} K(x+nx*Lx, y+ny*Ly)
    with K(dx,dy)=dx*(dx^2-dy^2)/(dx^2+dy^2)^2.

    Notes
    -----
    - Local (nx=0, ny=0) interaction is excluded by definition and represented by tau_internal.
    - image_order controls the truncation radius of the periodic image lattice.
    """
    if image_order < 1:
        return np.zeros_like(x_geom, dtype=np.float32)

    x = x_geom.astype(np.float64)
    y = y_geom.astype(np.float64)
    accum = np.zeros_like(x, dtype=np.float64)

    for nx in range(-image_order, image_order + 1):
        for ny in range(-image_order, image_order + 1):
            if nx == 0 and ny == 0:
                continue
            dx = x + nx * box_lx
            dy = y + ny * box_ly
            x2 = dx * dx
            y2 = dy * dy
            r2 = x2 + y2 + core_eps * core_eps
            accum += dx * (x2 - y2) / (r2 * r2)

    return (s1s2.astype(np.float64) * accum).astype(np.float32)


def velocity_linear_mobility(
    tau_ext: np.ndarray,
    tau_int_local: np.ndarray,
    tau_image_field: np.ndarray,
    mobility: float = 1.0,
    burgers: float = 1.0,
    s1: np.ndarray | None = None,
    use_dislocation_sign: bool = False,
) -> np.ndarray:
    """
    Compute dislocation velocity from Peach-Koehler force with linear mobility:
    Default:
        v = M * b * (tau_ext + tau_int_local + tau_image)

    Legacy option:
        v = M * b * s1 * (tau_ext + tau_int_local + tau_image)
    """
    tau_total = tau_ext + tau_int_local + tau_image_field
    if use_dislocation_sign:
        if s1 is None:
            raise ValueError("s1 must be provided when use_dislocation_sign=True")
        return mobility * burgers * s1 * tau_total
    return mobility * burgers * tau_total
