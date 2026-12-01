import numpy as np
import pytest

from napari_straighten._widget import PREVIEW_NAME, StraightenWidget


def test_widget_preview_and_straighten(make_napari_viewer):
    viewer = make_napari_viewer()
    img = np.random.default_rng(0).random((3, 120, 120)).astype(np.float32)
    viewer.add_image(img, name="worm", scale=(1, 0.5, 0.5))
    w = StraightenWidget(viewer)
    w.new_midline_layer()
    midline = viewer.layers["midline"]
    assert w.midline_combo.currentText() == "midline"
    assert midline.mode == "add_polyline"
    # the midline layer shares the image's scale, so its data coords are image px
    np.testing.assert_allclose(midline.scale, (0.5, 0.5))
    path = np.c_[np.full(6, 60.0), np.linspace(10, 110, 6)]
    midline.add_paths([path])
    preview = viewer.layers[PREVIEW_NAME]
    assert len(preview.data) == 3
    np.testing.assert_allclose(preview.data[0][:, 0], 60, atol=1e-6)

    w.width_spin.setValue(20)
    assert np.ptp(preview.data[1][:, 0] - preview.data[2][:, 0]) < 1e-6

    w.run_straighten()
    out = viewer.layers["worm straightened"]
    assert out.data.shape[:2] == (3, 20)
    length = out.metadata["straighten"]["length_px"]
    assert length == pytest.approx(100 * 1.02, rel=1e-3)
    assert out.data.shape[2] == int(np.ceil(length))
    assert out.metadata["straighten"]["source"] == "worm"


def test_widget_straighten_labels(make_napari_viewer):
    viewer = make_napari_viewer()
    lab = np.zeros((100, 100), np.uint8)
    lab[45:55, 10:90] = 3
    viewer.add_labels(lab, name="mask")
    w = StraightenWidget(viewer)
    w.new_midline_layer()
    viewer.layers["midline"].add_paths([np.c_[np.full(5, 50.0), np.linspace(10, 90, 5)]])
    w.width_spin.setValue(20)
    w.run_straighten()
    out = viewer.layers["mask straightened"].data
    assert set(np.unique(out)) <= {0, 3}


def test_shapes_layer_with_other_scale_is_mapped_to_image_pixels(make_napari_viewer):
    viewer = make_napari_viewer()
    viewer.add_image(np.zeros((120, 120), np.float32), name="worm", scale=(0.5, 0.5))
    shapes = viewer.add_shapes(ndim=2, name="my path")  # scale 1: data == world
    shapes.add_paths([np.c_[np.full(6, 30.0), np.linspace(5, 55, 6)]])
    w = StraightenWidget(viewer)
    w.midline_combo.setCurrentText("my path")
    np.testing.assert_allclose(w._control_points()[:, 0], 60)  # world 30 -> image px 60
    np.testing.assert_allclose(w._control_points()[[0, -1], 1], [10, 110])
