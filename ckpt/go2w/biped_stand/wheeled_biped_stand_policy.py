from pathlib import Path

from unitree_deploy.policy.wheel_legged_policy import WheelLeggedPolicy
from unitree_deploy.utils.import_utils import import_symbol


BipedStandPolicy = import_symbol(
    "../../go2/biped_stand/biped_stand_policy:BipedStandPolicy", Path(__file__).parent
)


class WheeledBipedStandPolicy(BipedStandPolicy, WheelLeggedPolicy):
    """Apply the same leg transition while retaining wheel velocity control."""
