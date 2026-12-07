from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig

from .config_teleop import DualsenseSettings, as_dualsense_settings


@dataclass
class SOLeaderSettings:
    """Plain nested SO101 settings matching LeRobot 0.4.4's leader config."""

    port: str = "/dev/ttyACM0"
    use_degrees: bool = True
    id: str | None = "the_leader"
    calibration_dir: Path | None = None

    def to_teleop_config(self) -> SO101LeaderConfig:
        return SO101LeaderConfig(**asdict(self))


@TeleoperatorConfig.register_subclass("so_leader_plus_dualsense")
@dataclass
class SOLeaderPlusDualsenseConfig(TeleoperatorConfig):
    # Plain nested settings prevent recursive expansion of the choice registry.
    so: SOLeaderSettings = field(default_factory=SOLeaderSettings)
    ds: DualsenseSettings = field(default_factory=DualsenseSettings)

    # Behavior
    allow_partial: bool = True

    # Optional prefixes to prevent key collisions
    prefix_so: str = ""
    prefix_ds: str = ""

    def __post_init__(self) -> None:
        # Preserve existing callers that pass registered config objects directly.
        if isinstance(self.so, SO101LeaderConfig):
            self.so = SOLeaderSettings(**asdict(self.so))
        self.ds = as_dualsense_settings(self.ds)
