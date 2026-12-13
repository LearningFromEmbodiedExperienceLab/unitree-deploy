"""Dockable Viser views of camera frames and policy input snapshots."""

from html import escape
from pathlib import Path
import time

import numpy as np
import viser

from unitree_deploy.runtime.transport.realsense import RealSenseReader
from unitree_deploy.utils.import_utils import import_symbol


# Sampled Turbo palette, interpolated once so display needs no OpenCV installation.
_STOPS = np.frombuffer(bytes.fromhex(
    "30123b392a734040a24456c7466be34680f64294ff37a8fa28bceb1ccdd818ddc2"
    "1fe9af32f2984ef97d6dfe628bff4ba4fc3cb7f735cbed34dde037ecd13af7c13a"
    "fdae35fe992cfb8122f56918ec530fe14109d23105c12302ac1701950d017a0403"
), dtype=np.uint8).reshape(-1, 3)
_TURBO = np.stack([np.interp(np.linspace(0, 32, 256), np.arange(33), c) for c in _STOPS.T], axis=1).astype(np.uint8)


# Mirror Viser's adjacent live image in a separate window without another camera subscription.
_POPOUT = """
const popup = window.open('', '_blank', 'popup,width=720,height=450');
if (popup) {
  popup.document.title = this.dataset.title;
  const canvas = popup.document.createElement('canvas');
  popup.document.body.style = 'margin:0;background:#11151b;display:grid;place-items:center';
  canvas.style = 'width:100vw;height:100vh;object-fit:contain;image-rendering:pixelated';
  popup.document.body.append(canvas);
  const id = this.id;
  popup.setInterval(() => {
    const button = document.getElementById(id);
    const image = button?.parentElement.previousElementSibling?.querySelector('img');
    if (!image) {
      canvas.width = 0;
    } else if (image.complete && image.naturalWidth) {
      if (canvas.width !== image.naturalWidth || canvas.height !== image.naturalHeight) {
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
      }
      canvas.getContext('2d').drawImage(image, 0, 0);
    }
  }, 50);
  window.addEventListener('pagehide', () => popup.close(), {once:true});
}
"""


class ImageView:
    def __init__(self, gui, spec: dict, directory: Path, number: int):
        name = spec["name"]
        self.source = spec["source"]
        self.channel = spec["channel"]
        self.index = spec.get("index")
        self.processor = import_symbol(spec["processor"], directory)(directory) if "processor" in spec else None
        self.palette = spec.get("colormap", "gray")
        self.low, self.high = spec.get("range", [0, 1])
        if self.channel not in ("color", "depth", "raw_depth") or self.palette not in ("gray", "turbo"):
            raise ValueError(f"{name}: unknown image channel or colormap")
        if not self.low < self.high:
            raise ValueError(f"{name}: image range must increase")

        self.panel = gui.add_panel(visible=spec.get("visible", True))
        toggle = gui.add_checkbox(name, initial_value=self.panel.visible, order=number)

        @toggle.on_update
        def _(_event):
            self.panel.visible = toggle.value

        self.last_publish = None
        self.blank = np.zeros((90, 160, 3), dtype=np.uint8)
        with self.panel.add_tab(name):
            self.image = gui.add_image(self.blank, label="Waiting for frames",
                                       format="jpeg" if self.channel == "color" else "png")
            gui.add_html(
                """<style>
                [data-dock-leaf]:has(.image-popout) {container-type:size}
                div:has(> div > .image-popout) {position:relative}
                div:has(+ div > .image-popout) img {
                    width:100%; max-height:max(48px, calc(100cqh - 92px)); object-fit:contain; image-rendering:pixelated
                }
                .image-popout {
                    position:absolute; top:8px; right:9px; cursor:pointer; color:#2484db;
                    background:none; border:0; padding:0; font-size:12px
                }
                </style>"""
                f'<button class="image-popout" id="image-{number}" data-title="{escape(name)}" '
                f'onclick="{escape(_POPOUT)}">Open window ↗</button>'
            )

    def update(self, frame):
        if not self.panel.visible:
            return
        if frame is None and self.last_publish is not None and time.monotonic() - self.last_publish < 0.5:
            return  # A reader can miss one frame while the publisher holds the write lock.
        if frame is not None and frame.published_at == self.last_publish:
            return
        values = getattr(frame, self.channel, None)
        if values is not None and self.processor is not None:
            values = self.processor(frame)
        if values is not None and self.index is not None:
            values = values[self.index] if values.ndim == 3 and 0 <= self.index < len(values) else None
        if values is not None and values.ndim == 3 and values.shape[2] != 3:
            raise ValueError(f"{self.source}: select one image from the stack with index")
        if values is None:
            if self.last_publish is not None:
                self.image.image = self.blank
                self.image.label = "Waiting for frames"
                self.last_publish = None
            return
        self.last_publish = frame.published_at
        height, width = values.shape[:2]
        label = f"{width} × {height}"
        if values.ndim == 2:
            normalized = np.clip((values - self.low) / (self.high - self.low), 0, 1)
            pixels = (255 * np.nan_to_num(normalized)).round().astype(np.uint8)
            if self.palette == "turbo":
                invalid = ~np.isfinite(values) | (values <= 0)
                values = _TURBO[pixels]
                values[invalid] = 0
            else:
                values = np.repeat(pixels[..., None], 3, axis=2)
            label += f"  ·  {self.low} – {self.high}"
        self.image.label = label
        self.image.image = values


class ImageViews:
    def __init__(self, server: viser.ViserServer, specs: list[dict], directory: Path, cameras):
        self.cameras = cameras
        gui = server.gui
        gui.main_panel.dock_right()
        columns = {"left": [], "right": []}
        for i, spec in enumerate(specs):
            side = spec.get("side", "left")
            if side not in columns:
                raise ValueError(f"{spec['name']}: side must be left or right")
            columns[side].append(i)
        views = {}

        def stack(indices, anchor):
            # Viser replays panels in creation order. Bisect each stack to keep its bottom panes usable.
            if not indices:
                return
            mid = (len(indices) - 1) // 2 if anchor is not None else 0
            i = indices[mid]
            view = ImageView(gui, specs[i], directory, i)
            views[i] = view
            if anchor is None:
                view.panel.dock_left()
            else:
                view.panel.dock_below(anchor)
            stack(indices[:mid], anchor)
            stack(indices[mid + 1:], view.panel)

        with gui.add_folder("Image views", order=-1):
            stack(columns["left"], None)
            stack(columns["right"], gui.main_panel)
        self.views = [views[i] for i in range(len(specs))]
        self.readers = {}
        camera_names = {camera.config.camera_name for camera in cameras}
        for source in {view.source for view in self.views} - camera_names:
            self.readers[source] = RealSenseReader(source, include_raw_depth=True)

    def update(self):
        frames = {camera.config.camera_name: camera.latest_frame for camera in self.cameras}
        frames.update({name: reader.read() for name, reader in self.readers.items()})
        for view in self.views:
            view.update(frames[view.source])

    def close(self):
        for reader in self.readers.values():
            reader.close()
