"""Dock widget: draw a midline path, preview the band, straighten a layer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from napari.layers import Image, Labels, Shapes
from napari.utils.notifications import show_error, show_info
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .core import Midline, fit_midline, preview_paths, straighten

if TYPE_CHECKING:
    import napari

MIDLINE_NAME = "midline"
PREVIEW_NAME = "straighten preview"
PREVIEW_COLORS = ["yellow", "cyan", "cyan"]  # midline, left border, right border


def _yx_affine(layer) -> tuple[np.ndarray, np.ndarray]:
    """Scale and translate of the last two (Y, X) axes of a layer."""
    return np.asarray(layer.scale)[-2:], np.asarray(layer.translate)[-2:]


class StraightenWidget(QWidget):
    def __init__(self, napari_viewer: napari.viewer.Viewer):
        super().__init__()
        self.viewer = napari_viewer
        self._midline_layer: Shapes | None = None
        self._name_hooked: set[int] = set()

        self.image_combo = QComboBox()
        self.image_combo.setToolTip("Layer to straighten (Image or Labels).")
        self.midline_combo = QComboBox()
        self.midline_combo.setToolTip("Shapes layer holding the midline path (last path is used).")
        self.new_midline_btn = QPushButton("New midline layer")
        self.new_midline_btn.setToolTip("Create a Shapes layer in polyline mode; click head->tail.")

        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(1, 10000)
        self.width_spin.setDecimals(1)
        self.width_spin.setValue(60)
        self.width_spin.setSuffix(" px")
        self.width_spin.setToolTip("Width of the straightened band, in image pixels.")

        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0, 1e6)
        self.smooth_spin.setDecimals(1)
        self.smooth_spin.setToolTip(
            "Spline smoothing (splprep s). 0 = pass exactly through the control points."
        )

        self.order_spin = QSpinBox()
        self.order_spin.setRange(0, 5)
        self.order_spin.setValue(1)
        self.order_spin.setToolTip("Interpolation order (0 nearest, 1 linear, 3 cubic).")

        self.mirror_check = QCheckBox("Mirror")
        self.mirror_check.setToolTip("Flip the axis across the midline (left/right of the worm).")
        self.preview_check = QCheckBox("Show preview")
        self.preview_check.setChecked(True)
        self.preview_check.setToolTip("Show the fitted midline and band borders.")

        self.straighten_btn = QPushButton("Straighten")

        form = QFormLayout()
        form.addRow("Layer", self.image_combo)
        form.addRow("Midline", self.midline_combo)
        form.addRow(self.new_midline_btn)
        form.addRow("Width", self.width_spin)
        form.addRow("Smoothing", self.smooth_spin)
        form.addRow("Interp. order", self.order_spin)
        form.addRow(self.mirror_check)
        form.addRow(self.preview_check)
        form.addRow(self.straighten_btn)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addStretch()

        self.new_midline_btn.clicked.connect(self.new_midline_layer)
        self.straighten_btn.clicked.connect(self.run_straighten)
        self.midline_combo.currentTextChanged.connect(self._on_midline_layer_changed)
        self.image_combo.currentTextChanged.connect(self.update_preview)
        self.width_spin.valueChanged.connect(self.update_preview)
        self.smooth_spin.valueChanged.connect(self.update_preview)
        self.preview_check.toggled.connect(self.update_preview)

        for ev in (
            self.viewer.layers.events.inserted,
            self.viewer.layers.events.removed,
            self.viewer.layers.events.moved,
        ):
            ev.connect(self._refresh_combos)
        self._refresh_combos()

    # ------------------------------------------------------------------ layers
    def _layer(self, name: str):
        return self.viewer.layers[name] if name in self.viewer.layers else None

    def _refresh_combos(self, event=None):
        for layer in self.viewer.layers:
            # keep combos in sync with renames
            if id(layer) not in self._name_hooked:
                layer.events.name.connect(self._refresh_combos)
                self._name_hooked.add(id(layer))
        self._fill(
            self.image_combo,
            [ly.name for ly in self.viewer.layers if isinstance(ly, (Image, Labels))],
        )
        self._fill(
            self.midline_combo,
            [
                ly.name
                for ly in self.viewer.layers
                if isinstance(ly, Shapes) and ly.name != PREVIEW_NAME
            ],
        )

    @staticmethod
    def _fill(combo: QComboBox, names: list[str]):
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(names)
        if current in names:
            combo.setCurrentText(current)
        combo.blockSignals(False)
        if combo.currentText() != current:
            combo.currentTextChanged.emit(combo.currentText())

    def _on_midline_layer_changed(self, name: str):
        if self._midline_layer is not None:
            try:
                self._midline_layer.events.data.disconnect(self.update_preview)
            except (TypeError, ValueError, RuntimeError):
                pass
        layer = self._layer(name)
        self._midline_layer = layer if isinstance(layer, Shapes) else None
        if self._midline_layer is not None:
            self._midline_layer.events.data.connect(self.update_preview)
        self.update_preview()

    def new_midline_layer(self):
        image = self._layer(self.image_combo.currentText())
        kwargs = {}
        if image is not None:
            kwargs["scale"], kwargs["translate"] = _yx_affine(image)
        # create the preview first: adding a layer later would interrupt path drawing
        if self._layer(PREVIEW_NAME) is None:
            self._add_preview_layer([], **kwargs)
        layer = self.viewer.add_shapes(
            ndim=2, name=MIDLINE_NAME, edge_color="red", edge_width=2, **kwargs
        )
        self.midline_combo.setCurrentText(layer.name)
        self.viewer.layers.selection.active = layer
        layer.mode = "add_polyline"  # click-by-click vertices (add_path is freehand)
        show_info("Click along the worm from head to tail; double-click or Esc to finish.")

    # ----------------------------------------------------------------- midline
    def _control_points(self) -> np.ndarray | None:
        """Vertices of the last path/line shape, in image data pixels (y, x)."""
        layer, image = self._midline_layer, self._layer(self.image_combo.currentText())
        if layer is None or image is None:
            return None
        paths = [
            d for d, t in zip(layer.data, layer.shape_type, strict=True) if t in ("path", "line")
        ]
        if not paths:
            return None
        s_scale, s_trans = _yx_affine(layer)
        i_scale, i_trans = _yx_affine(image)
        world = np.asarray(paths[-1])[:, -2:] * s_scale + s_trans
        return (world - i_trans) / i_scale

    def _fit(self) -> Midline:
        pts = self._control_points()
        if pts is None:
            raise ValueError("Select a layer and draw a midline path first.")
        return fit_midline(pts, self.smooth_spin.value())

    # ----------------------------------------------------------------- preview
    def update_preview(self, *args):
        preview = self._layer(PREVIEW_NAME)
        image = self._layer(self.image_combo.currentText())
        midline = None
        if self.preview_check.isChecked() and image is not None:
            try:
                midline = self._fit()
            except ValueError:
                midline = None
        if midline is None:
            if preview is not None:
                preview.data = []
            return
        paths = list(preview_paths(midline, self.width_spin.value()))
        scale, translate = _yx_affine(image)
        if preview is None:
            self._add_preview_layer(paths, scale=scale, translate=translate)
            # keep drawing on the midline layer
            if self._midline_layer is not None:
                self.viewer.layers.selection.active = self._midline_layer
            return
        preview.scale, preview.translate = scale, translate
        if len(preview.data) == len(paths):
            preview.data = paths  # keeps shape types and colours
        else:
            preview.data = []
            preview.add_paths(paths, edge_color=PREVIEW_COLORS, edge_width=1)

    def _add_preview_layer(self, paths, **kwargs):
        layer = self.viewer.add_shapes(ndim=2, name=PREVIEW_NAME, **kwargs)
        if paths:
            layer.add_paths(paths, edge_color=PREVIEW_COLORS, edge_width=1)
        return layer

    # -------------------------------------------------------------- straighten
    def run_straighten(self):
        image = self._layer(self.image_combo.currentText())
        if image is None:
            show_error("No layer selected.")
            return
        if getattr(image, "rgb", False):
            show_error("RGB layers are not supported; split the channels first.")
            return
        try:
            midline = self._fit()
            data = image.data[0] if image.multiscale else image.data
            is_labels = isinstance(image, Labels)
            order = 0 if is_labels else self.order_spin.value()
            out = straighten(
                data, midline, self.width_spin.value(), self.mirror_check.isChecked(), order
            )
        except Exception as e:  # noqa: BLE001 - report every failure in the GUI
            show_error(f"Straightening failed: {e}")
            return

        scale = np.asarray(image.scale)
        translate = np.asarray(image.translate).copy()
        translate[-2:] = 0
        kwargs = dict(
            name=f"{image.name} straightened",
            scale=scale,
            translate=translate,
            metadata={
                **image.metadata,
                "straighten": {
                    "source": image.name,
                    "control_points_yx": self._control_points().tolist(),
                    "width_px": self.width_spin.value(),
                    "length_px": midline.length,
                    "smoothing": self.smooth_spin.value(),
                    "mirror": self.mirror_check.isChecked(),
                    "interpolation_order": order,
                },
            },
        )
        if is_labels:
            new = self.viewer.add_labels(out, **kwargs)
        else:
            new = self.viewer.add_image(
                out,
                colormap=image.colormap,
                contrast_limits=image.contrast_limits,
                gamma=image.gamma,
                blending=image.blending,
                **kwargs,
            )
        show_info(f"Straightened '{image.name}' -> shape {out.shape}")
        self.viewer.layers.selection.active = new
