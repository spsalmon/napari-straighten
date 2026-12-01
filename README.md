# napari-straighten

Minimal napari plugin to straighten worms (e.g. *C. elegans*) for presentations, **without a mask**:
draw the midline by hand, check the preview, click *Straighten*.

All the geometry (spline fitting, arc-length refinement and image warping) comes from
[`align_toolbox.straightening`](https://github.com/spsalmon/align_toolbox). This plugin only wires
it to napari.

## Install

```bash
micromamba activate napari
pip install -e ~/align_toolbox        # align_toolbox is not on PyPI
pip install -e ".[dev]"               # this plugin (+ pytest, pytest-qt, ruff)
```

## Usage

1. Open your image, then *Plugins → Straighten*.
2. Pick the **Layer** to straighten and click **New midline layer**. This creates a Shapes layer
   `midline` in polyline mode, with the same pixel scale as the image.
3. Click along the worm **from head to tail**, at least 4 points. Put the first and last points on
   the tips, because the straightened image starts and ends there. Double-click or press Esc to finish.
4. The preview layer shows the fitted midline (yellow) and the band borders (cyan). Adjust
   **Width** (image pixels) until the band contains the worm. To fix the path, select the `midline`
   layer and move vertices (direct-select tool), or insert or remove them (vertex tools). The
   preview updates live.
5. Click **Straighten**. A new layer `<name> straightened` is added. The worm runs left → right
   (head → tail), the midline is the middle row, and the pixel size is unchanged.

Options:
- **Smoothing**: `s` of `scipy.interpolate.splprep`. 0 means the spline passes exactly through your clicks.
  Increase it for a smoother curve from sloppy clicks (the value scales with the squared pixel error
  summed over points).
- **Interp. order**: 0 nearest, 1 linear (default), 3 cubic. Labels layers always use 0.
- **Mirror**: flips the axis across the worm (its left/right sides swap).

Any Shapes layer works as a midline: the **last** path or line in it is used. Its scale and translate
are taken into account, so control points are mapped to image pixels through world coordinates.

## Design decisions

- **nD data**: the midline is drawn in Y/X and the same midline is applied to every plane of the
  leading axes (Z, T, C, …) with `Warper.warp_3D_img`. A worm that moves between planes is not tracked.
- **Functions used from align_toolbox**: `_fit_spline` (splprep fit of the control points),
  `_refine_spline` (arc-length parametrisation, extended by 1 % beyond each end, as in the
  mask-based pipeline), `_from_spline_coords_to_raw` (preview borders: the same mapping the warp
  uses), and `Warper.warp_2D_img` / `warp_3D_img` (warping, keeping dtype and range).
- The only extra logic in the plugin is dropping consecutive duplicate vertices (napari's double-click
  can add one, and splprep fails on it), plus layer and coordinate bookkeeping.
- The straightened layer copies the source's colormap, contrast limits, gamma and blending, and stores
  the control points, width and settings in `layer.metadata["straighten"]`.
- Not supported: RGB layers (split the channels first) and affine-transformed or rotated layers
  (only scale and translate are used). Multiscale layers use their full-resolution level.

## Development

```bash
pytest -q          # headless (QT_QPA_PLATFORM=offscreen set in tests/conftest.py)
ruff check . && ruff format --check .
```

Code layout: `core.py` (pure numpy, no Qt) and `_widget.py` (Qt dock widget).
