"""Canonical tracked configuration locations used by repository entrypoints."""

from pathlib import Path

SYSTEM_CONFIG = Path("configs/system/a1.toml")
TELEOP_CONFIG = Path("configs/teleop/a1_so100.toml")
COLLECTION_TASKS_DIR = Path("configs/tasks")
LINGBOT_CONFIG = Path("configs/deployments/lingbot/fruit_placement_eef.toml")
LINGBOT_BATCH_CONFIG = Path("configs/runs/lingbot/fruit_placement.toml")
A1_RESET_POSE = Path("configs/poses/a1_collection_start.toml")
PI05_CONFIG = Path("configs/deployments/pi05/fruit_placement_eef.toml")
KITCHEN_CONFIG = Path("configs/deployments/pi05/kitchen_object_placement.toml")
TFP_CONFIG = Path("configs/deployments/tfp/press_button_joint.toml")
DIFFUSION2ONE_CONFIG = Path("configs/deployments/diffusion2one/fruit_blocks_eef.toml")
