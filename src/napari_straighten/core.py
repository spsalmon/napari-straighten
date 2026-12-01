"""Viewer-free straightening logic: thin wrappers around ``align_toolbox.straightening``.

Conventions: all coordinates are (row, col) = (y, x) in *image data pixels*.
The straightened image has shape ``(..., ceil(width), ceil(length))``: the midline runs
left -> right, from the first control point to the last, and sits in the middle row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from align_toolbox.straightening import Warper
from align_toolbox.straightening.straightening_tools import (
    _fit_spline,
    _from_spline_coords_to_raw,
    _refine_spline,
)
from numpy.typing import NDArray
from scipy.interpolate import BSpline

MIN_POINTS = 4  # cubic spline fitting (splprep, k=3) needs at least 4 points


@dataclass
class Midline:
    """An arc-length parametrised midline: ``spline(u)`` is (y, x) for ``u`` in [0, length]."""

    spline: BSpline
    length: float


def fit_midline(points_yx: NDArray, smoothing: float = 0.0) -> Midline:
    """Fit a midline through ordered control points.

    Parameters
    ----------
    points_yx : (N, 2) array
        Ordered control points (head -> tail) in image data pixels.
    smoothing : float
        ``s`` passed to ``scipy.interpolate.splprep`` (via align_toolbox ``_fit_spline``).
        0 = the spline passes exactly through every control point.

    Raises
    ------
    ValueError
        If there are fewer than 4 distinct points or the spline fit fails.
    """
    pts = np.asarray(points_yx, dtype=float)[:, -2:]
    # drop consecutive duplicates (napari's double-click to finish a path can add one);
    # splprep fails on zero-length segments
    if len(pts) > 1:
        keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]
        pts = pts[keep]
    if len(pts) < MIN_POINTS:
        raise ValueError(f"Need at least {MIN_POINTS} distinct control points, got {len(pts)}.")
    raw = _fit_spline(pts, parametrisation=None, smoothing_factor=float(smoothing))
    if raw is None:
        raise ValueError("Spline fitting failed (see console for details).")
    spline, length, _ = _refine_spline(raw)
    if spline is None:
        raise ValueError("Spline refinement failed (see console for details).")
    return Midline(spline=spline, length=float(length))


def preview_paths(
    midline: Midline, width: float, n_samples: int | None = None
) -> tuple[NDArray, NDArray, NDArray]:
    """Sample the midline and the two borders of the straightening band.

    Uses the same spline -> image mapping as the warp itself
    (``_from_spline_coords_to_raw``), so the preview shows exactly the region that will be sampled.

    Returns
    -------
    midline_yx, left_yx, right_yx : (n_samples, 2) arrays in image data pixels.
    """
    if n_samples is None:
        n_samples = int(np.clip(midline.length, 2, 1000))
    u = np.linspace(0, midline.length, n_samples)
    out = []
    for v in (0.0, -width / 2, width / 2):
        coords = np.c_[np.full_like(u, v), u]  # col0: across the midline, col1: along it
        out.append(_from_spline_coords_to_raw(midline.spline, coords))
    return tuple(out)


def straighten(
    data: NDArray,
    midline: Midline,
    width: float,
    mirror: bool = False,
    interpolation_order: int = 1,
) -> NDArray:
    """Straighten the last two axes of ``data`` along ``midline``.

    All leading axes (Z, T, C, ...) are kept and warped with the same midline.
    The output keeps the input dtype and value range.
    """
    data = np.asarray(data)
    if data.ndim < 2:
        raise ValueError("Data must have at least 2 dimensions.")
    if width <= 0:
        raise ValueError("Width must be positive.")

    if data.ndim == 2:
        warper = Warper(midline.length, width, [midline.spline])
        return warper.warp_2D_img(data, 0, mirror=mirror, interpolation_order=interpolation_order)

    lead_shape = data.shape[:-2]
    stack = data.reshape(-1, *data.shape[-2:])
    warper = Warper(midline.length, width, [midline.spline] * len(stack))
    warped = warper.warp_3D_img(stack, mirror=mirror, interpolation_order=interpolation_order)
    return warped.reshape(*lead_shape, *warped.shape[-2:])
