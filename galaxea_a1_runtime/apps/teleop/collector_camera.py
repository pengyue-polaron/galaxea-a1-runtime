"""Raw Camera Bridge consumption for one teleop collection process."""

from __future__ import annotations

from galaxea_a1_runtime.hardware.camera_bridge import CameraBridgeReaders
from galaxea_a1_runtime.teleop.config_schema import TeleopConfig


class TeleopCameraSession:
    def __init__(self, config: TeleopConfig):
        self.config = config
        self.camera_bridge: CameraBridgeReaders | None = None

    def start(self) -> str:
        cameras = self.config.system.cameras
        front = cameras.front
        try:
            self.camera_bridge = CameraBridgeReaders(cameras)
            self.camera_bridge.start(timeout_s=self.config.collection.ready_timeout_s)
        except BaseException:
            self.close()
            raise
        depth = "on" if front.depth else "off"
        assert self.camera_bridge is not None
        metadata = self.camera_bridge.metadata
        return (
            f"wrist={metadata.wrist_source}, "
            f"realsense_usb={metadata.front_usb_type}, "
            f"depth={depth}"
        )

    def close(self) -> None:
        if self.camera_bridge is not None:
            try:
                self.camera_bridge.close()
            finally:
                self.camera_bridge = None
