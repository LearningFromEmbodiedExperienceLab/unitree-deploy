"""Revo2 feedback and optional manual preview for the Mode 15 model."""

from unitree_deploy.runtime.transport.revo2 import FINGERS, Revo2Hand


class HandView:
    """Independent read-only DDS stream per side. Preview never publishes."""

    def __init__(self, side, kinematics, gui, *, allow_preview):
        self.kinematics = kinematics
        self.last_feedback = None
        self.live = False
        self.preview = None
        with gui.add_folder(f"Revo2 · {side.title()}"):
            self.status = gui.add_text("Source", initial_value="Waiting for DDS", disabled=True)
            if allow_preview:
                self.preview = gui.add_checkbox("Manual preview", initial_value=False)
                self.sliders = [
                    gui.add_slider(label.replace("_", " ").title(), min=0.0, max=1.0, step=0.01,
                                   initial_value=0.0, visible=False)
                    for label in FINGERS
                ]

                @self.preview.on_update
                def toggle_preview(_):
                    for slider in self.sliders:
                        slider.visible = self.preview.value

        self.reader = Revo2Hand(side)

    def update(self, data):
        self.live = False
        if self.preview is not None and self.preview.value:
            positions = [slider.value for slider in self.sliders]
            status = "Preview only"
        else:
            positions = self.reader.positions()
            if positions is not None:
                self.live = True
                self.last_feedback = positions
                status = "DDS live"
            else:
                status = "Stale · last pose" if self.last_feedback else "Waiting for DDS"
                positions = self.last_feedback or (0.0,) * len(FINGERS)
        if self.status.value != status:
            self.status.value = status
        self.kinematics.apply(data, positions)

    def close(self):
        self.reader.close()
