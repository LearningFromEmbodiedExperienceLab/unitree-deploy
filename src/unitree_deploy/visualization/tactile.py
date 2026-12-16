"""Render fingertip forces in the same tracked scene as the robot."""

from html import escape

import numpy as np

from unitree_deploy.robot_model.revo2 import DIGITS
from unitree_deploy.runtime.transport.tactile import TactileReader


# Keep the stylesheet outside the frequently replaced per-hand HTML.
_STYLE = """
<style>
.rv-hand {
  --ink:#203044; --muted:#596b81; --line:#dfe6ee; --tint:#f4f7fb;
  --ok:#087953; --warn:#a45208; --accent:#037e98;
  color:var(--ink); border:1px solid var(--line); border-radius:10px;
  container-type:inline-size; margin:8px 6px; overflow:hidden;
  font-size:12px; line-height:1.4; font-variant-numeric:tabular-nums;
}
.rv-hand.rv-right { --accent:#c4600b }
.rv-hand.rv-left svg { transform:scaleX(-1) }
[data-mantine-color-scheme="dark"] .rv-hand {
  --ink:#e5edf6; --muted:#abb9cc; --line:#404955; --tint:#2c333e;
  --ok:#55d9a4; --warn:#ffc278; --accent:#57d7ee;
}
[data-mantine-color-scheme="dark"] .rv-hand.rv-right { --accent:#ffaa54 }
.rv-hand header { display:flex; align-items:center; flex-wrap:wrap; gap:6px; padding:9px 10px }
.rv-hand strong { display:flex; align-items:center; gap:7px; margin-right:auto; font-size:14px }
.rv-hand svg {
  color:var(--accent); background:color-mix(in srgb,currentColor 10%,transparent);
  box-sizing:content-box; padding:4px; border-radius:7px;
}
.rv-hand .rv-chip {
  display:inline-flex; align-items:center; gap:5px; padding:3px 7px; border-radius:10px;
  font-size:11px; font-weight:550; color:var(--muted); background:var(--tint);
}
.rv-hand .rv-chip::before { content:""; width:6px; height:6px; border-radius:50%; background:currentColor }
.rv-hand .rv-live { color:var(--ok); background:color-mix(in srgb,var(--ok) 9%,transparent) }
.rv-hand .rv-alert, .rv-hand footer {
  color:var(--warn); background:color-mix(in srgb,var(--warn) 9%,transparent);
}
.rv-hand footer { padding:5px 10px; font-size:11px }
.rv-hand .rv-scroll { overflow-x:auto }
.rv-hand table { width:100%; min-width:336px; border-collapse:collapse; white-space:nowrap }
.rv-hand th, .rv-hand td { text-align:right; padding:6px 5px; border-top:1px solid var(--line) }
.rv-hand tr > :first-child { text-align:left; padding-left:11px; width:16% }
.rv-hand th:nth-child(n+2):nth-child(-n+4) { width:11% }
.rv-hand th:nth-child(5) { width:14% }
.rv-hand th:nth-child(6) { width:20% }
.rv-hand tr > :last-child { padding-right:11px }
.rv-hand thead { font-size:11px; background:var(--tint); color:var(--muted) }
.rv-hand th { font-weight:600 }
.rv-hand td { color:var(--muted) }
.rv-hand .rv-total { color:var(--ink); font-weight:650 }
.rv-hand .rv-contact { color:var(--accent) }
.rv-hand tbody .rv-word { font:11px ui-monospace,monospace; letter-spacing:-.2px }
.rv-hand .rv-alert td { color:inherit }
.rv-hand .rv-alert th { box-shadow:inset 3px 0 var(--warn) }
.rv-hand tbody tr:not(.rv-alert):hover { background:var(--tint) }
@container (max-width:435px) {
  .rv-hand th, .rv-hand td { padding:6px 2px }
  .rv-hand thead { font-size:10.5px }
  .rv-hand tr > :first-child { padding-left:7px }
  .rv-hand tr > :last-child { padding-right:7px }
}
@container (max-width:335px) {
  .rv-hand table { min-width:274px; font-size:11px }
  .rv-hand header { padding:8px 6px; gap:4px }
  .rv-hand strong { font-size:12px; gap:4px }
  .rv-hand .rv-chip { font-size:10px; padding:3px 5px }
  .rv-hand thead th:nth-child(7) { display:none }
  .rv-hand tr > :nth-child(6) { padding-right:7px }
  .rv-hand thead th:nth-child(-n+6) { width:auto }
  .rv-hand tbody tr { position:relative }
  .rv-hand tbody th { padding-bottom:18px }
  .rv-hand tbody .rv-word {
    position:absolute; left:7px; bottom:4px; font-size:10px; border:0; padding:0;
  }
}
</style>
"""

# A mirrored palm follows the cyan and orange arrows in the scene.
_PALM = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
<path d="M8 12V5a1.5 1.5 0 0 1 3 0v5-7a1.5 1.5 0 0 1 3 0v7-5.5a1.5 1.5 0 0 1 3 0V11
V8a1.5 1.5 0 0 1 3 0v6a8 8 0 0 1-14 5l-4-6a1.7 1.7 0 0 1 2.6-2.1L8 14z"/></svg>"""


def _source(label, status):
    if status == "DDS live":
        tone = "rv-live"
    elif status in ("Simulated", "Preview only", "Waiting for DDS"):
        tone = ""
    else:
        tone = "rv-alert"
    short = {"DDS live": "Live", "Waiting for DDS": "Waiting", "Preview only": "Preview",
             "Stale · last pose": "Stale"}.get(status, status)
    return (f'<span class="rv-chip {tone}" title="{escape(status)}">'
            f'{label} · {escape(short)}</span>')


def force_table(side, status, forces, frame=None, *, pose=None):
    source, _, detail = status.partition(" · ")
    chips = _source("Pose", pose) if pose else ""
    chips += _source("Touch", source)
    header = f"<header><strong>{_PALM}{side.title()} hand</strong>{chips}</header>"
    if forces is None:
        return f'<section class="rv-hand rv-{side}">{header}</section>'

    columns = ["Digit", "Fx", "Fy", "Fz", "|F| (N)"]
    if frame is not None:
        columns.extend(("Prox. (raw)", "Status"))
    headings = "".join(f"<th>{label}</th>" for label in columns)

    rows = []
    notes = [detail] if detail else []
    for i, vector in enumerate(forces):
        name = DIGITS[i].title()
        total = np.linalg.norm(vector)
        invalid = not np.isfinite(total)
        values = [f"{v:.2f}" if np.isfinite(v) else "—" for v in (*vector, total)]
        cells = "".join(f"<td>{v}</td>" for v in values[:3])
        color = "rv-contact" if total >= 0.01 else ""
        cells += f'<td class="rv-total {color}">{values[3]}</td>'
        if frame is not None:
            raw = frame.proximity[i, 0]  # One physical proximity channel per finger.
            code = int(frame.status[i])
            value = f"{raw:.0f}" if np.isfinite(raw) else "—"
            cells += f'<td>{value}</td><td class="rv-word">0x{code:04x}</td>'
            invalid = invalid or not np.isfinite(raw) or bool(code & 0xff)
            if code & 0xff:
                reason = "sensor timeout" if code & 4 else f"sensor flags 0x{code & 0xff:02x}"
                notes.append(f"{name} · {reason}")
        row_class = ' class="rv-alert"' if invalid else ""
        rows.append(f'<tr{row_class}><th scope="row">{name}</th>{cells}</tr>')

    table = (f'<div class="rv-scroll"><table><thead><tr>{headings}</tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>')
    footer = f'<footer>{escape("  /  ".join(notes))}</footer>' if notes else ""
    return f'<section class="rv-hand rv-{side}">{header}{table}{footer}</section>'


class TactileView:
    def __init__(self, server, model, *, allow_preview):
        with server.gui.add_folder("Fingertip forces & proximity"):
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

            server.gui.add_html(_STYLE)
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
        frame = None
        demo = self.preview is not None and self.preview.value
        if demo:
            status = "Simulated"
            forces = np.zeros((len(DIGITS), 3))
            selected = self.finger.value
            forces[:] = [slider.value for slider in self.components]
            if selected != "All":
                forces[np.arange(len(DIGITS)) != DIGITS.index(selected)] = 0
        else:
            status, frame = self.readers[side].read_touch()
            forces = frame.forces if frame is not None else None
        pose_ok = demo or hand.live
        html = force_table(side, status, forces, frame, pose=hand.status)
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
