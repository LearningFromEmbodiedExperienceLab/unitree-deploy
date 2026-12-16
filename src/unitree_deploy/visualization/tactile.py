"""Render fingertip forces in the same tracked scene as the robot."""

import numpy as np

from unitree_deploy.robot_model.revo2 import DIGITS
from unitree_deploy.runtime.transport.tactile import TactileReader


def force_table(side, status, forces):
    title = f"<b>{side.title()} · {status}</b>"
    if forces is None:
        return title
    rows = []
    for name, vector in zip(DIGITS, forces):
        values = [*vector, np.linalg.norm(vector)]
        cells = "".join(f"<td>{v:.2f}</td>" if np.isfinite(v) else "<td>—</td>" for v in values)
        rows.append(f"<tr><td>{name.title()}</td>{cells}</tr>")
    return (
        title + '<table style="width:100%;text-align:right;font-size:12px;font-variant-numeric:tabular-nums">'
        "<tr><th>N</th><th>Fx</th><th>Fy</th><th>Fz</th><th>|F|</th></tr>"
        + "".join(rows) + "</table>"
    )


class TactileView:
    def __init__(self, server, model, *, allow_preview):
        with server.gui.add_folder("Fingertip forces · N"):
            self.enabled = server.gui.add_checkbox("Show arrows", initial_value=True)
            self.scale = server.gui.add_slider("mm / N", min=1, max=100, step=1, initial_value=25)
            self.preview = None
            if allow_preview:
                self.preview = server.gui.add_checkbox("Force demo · simulated", initial_value=False)
                self.finger = server.gui.add_dropdown("Finger", ("All", *DIGITS), visible=False)
                self.components = [
                    server.gui.add_slider(axis, min=-5.0, max=5.0, step=0.05, initial_value=value, visible=False)
                    for axis, value in zip(("Fx", "Fy", "Fz"), (0.8, 0.4, 1.6))
                ]

                @self.preview.on_update
                def toggle(_):
                    for control in [self.finger, *self.components]:
                        control.visible = self.preview.value

            self.tables = {side: server.gui.add_html("") for side in ("left", "right")}
        self.sites = {
            side: [model.site(f"{side}_{digit}_touch").id for digit in DIGITS] for side in self.tables
        }
        self.arrows = {}
        for side, color in (("left", (0, 200, 232)), ("right", (255, 142, 25))):
            self.arrows[side] = server.scene.add_arrows(
                f"/tactile/{side}", points=np.array([[[0, 0, 0], [0, 0, 0.01]]], dtype=np.float32),
                colors=color, shaft_radius=0.0017, head_radius=0.004, head_length=0.008, visible=False,
            )
        self.readers = {side: TactileReader(side) for side in self.tables}

    def update(self, data, offset, hand):
        side = hand.reader.side
        demo = self.preview is not None and self.preview.value
        if demo:
            status = "Simulated"
            forces = np.zeros((len(DIGITS), 3))
            selected = self.finger.value
            forces[:] = [slider.value for slider in self.components]
            if selected != "All":
                forces[np.arange(len(DIGITS)) != DIGITS.index(selected)] = 0
        else:
            status, forces = self.readers[side].read()
        pose_ok = demo or hand.live
        if not pose_ok and forces is not None:
            status += " · no live pose"
        html = force_table(side, status, forces)
        if self.tables[side].content != html:
            self.tables[side].content = html

        arrow = self.arrows[side]
        if not self.enabled.value or forces is None or not pose_ok:
            arrow.visible = False
            return
        magnitude = np.linalg.norm(forces, axis=1)
        active = magnitude >= 0.01  # Invalid sensors (NaN) also stay hidden.
        if not active.any():
            arrow.visible = False
            return
        ids = np.asarray(self.sites[side])[active]
        starts = data.site_xpos[ids] + offset
        rotations = data.site_xmat[ids].reshape(-1, 3, 3)
        directions = np.einsum("nij,nj->ni", rotations, forces[active]) / magnitude[active, None]
        lengths = np.clip(magnitude[active] * self.scale.value / 1000, 0.009, 0.15)
        ends = starts + directions * lengths[:, None]
        arrow.points = np.stack([starts, ends], axis=1).astype(np.float32)
        arrow.visible = True

    def close(self):
        for reader in self.readers.values():
            reader.close()
