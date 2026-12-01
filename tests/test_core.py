import numpy as np
import pytest

from napari_straighten.core import fit_midline, preview_paths, straighten


def _horizontal_midline(y=50.0, x0=10.0, x1=90.0, n=6):
    return np.c_[np.full(n, y), np.linspace(x0, x1, n)]


def test_fit_midline_length_matches_straight_line():
    ml = fit_midline(_horizontal_midline())
    # align_toolbox's _refine_spline extrapolates 1% on each end -> +2%
    assert ml.length == pytest.approx(80 * 1.02, rel=1e-3)


def test_fit_passes_through_control_points():
    t = np.linspace(0, np.pi, 7)
    pts = np.c_[50 + 20 * np.sin(t), 10 + 30 * t]
    ml = fit_midline(pts, smoothing=0)
    curve = ml.spline(np.linspace(0, ml.length, 2000))
    for p in pts:
        assert np.min(np.linalg.norm(curve - p, axis=1)) < 0.5


def test_too_few_points_and_duplicates():
    with pytest.raises(ValueError, match="at least 4"):
        fit_midline(np.array([[0, 0], [1, 1], [1, 1], [2, 2]]))
    # a trailing duplicate (napari double-click) is tolerated
    pts = np.vstack([_horizontal_midline(), [[50, 90]]])
    fit_midline(pts)


def test_preview_borders_are_offset_by_half_width():
    ml = fit_midline(_horizontal_midline(y=50))
    mid, left, right = preview_paths(ml, width=20)
    assert np.allclose(mid[:, 0], 50, atol=1e-6)
    assert sorted([left[:, 0].mean(), right[:, 0].mean()]) == pytest.approx([40, 60])


def test_straighten_horizontal_line_is_a_crop():
    yy, xx = np.mgrid[:100, :100]
    img = (xx * 2 + yy * 0).astype(np.uint16)  # intensity encodes x
    ml = fit_midline(_horizontal_midline(y=50, x0=10, x1=90))
    out = straighten(img, ml, width=20)
    assert out.dtype == img.dtype
    assert out.shape == (20, int(np.ceil(ml.length)))
    # along the length intensity increases with x, constant across the width
    row = out[10].astype(float)
    assert np.all(np.diff(row[2:-2]) > 0)
    assert np.ptp(out[:, 40].astype(float)) <= 1


def test_straighten_curved_worm_puts_signal_on_centre_row():
    t = np.linspace(0, 2 * np.pi, 12)
    pts = np.c_[100 + 40 * np.sin(t), 20 + 25 * t]
    ml = fit_midline(pts)
    # paint the curve into an image
    img = np.zeros((200, 200), np.float32)
    curve = ml.spline(np.linspace(0, ml.length, 5000))
    r, c = np.round(curve).astype(int).T
    ok = (r >= 0) & (r < 200) & (c >= 0) & (c < 200)
    img[r[ok], c[ok]] = 1
    out = straighten(img, ml, width=31)
    profile = out[:, 5:-5].mean(axis=1)
    assert abs(int(np.argmax(profile)) - 15) <= 1


def test_straighten_nd_keeps_leading_axes():
    rng = np.random.default_rng(0)
    data = rng.random((2, 3, 100, 100)).astype(np.float32)
    ml = fit_midline(_horizontal_midline())
    out = straighten(data, ml, width=10)
    assert out.shape[:2] == (2, 3) and out.shape[2] == 10
    np.testing.assert_allclose(out[1, 2], straighten(data[1, 2], ml, width=10))
