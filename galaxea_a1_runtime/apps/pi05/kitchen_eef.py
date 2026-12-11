"""Episode-relative π0.5 targets and guarded EEF-to-joint conversion."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from galaxea_a1_runtime.hardware.eef_bridge import check_ik_feedback
from galaxea_a1_runtime.policies.eef_actions import (
    EefActionTransformConfig,
    relative_action_to_absolute,
    validate_policy_action,
)
from galaxea_a1_runtime.schema import JOINT_ACTION_NAMES_RAD

if TYPE_CHECKING:
    from galaxea_a1_runtime.hardware.fast_ik import FastLmIkSolver


def absolute_eef_chunk(
    actions: np.ndarray,
    episode_origin: np.ndarray,
    config: EefActionTransformConfig,
    steps: int,
) -> list[np.ndarray]:
    """Validate an action prefix against the same measured episode origin."""
    return [
        validate_policy_action(
            relative_action_to_absolute(
                action, episode_origin, min_quat_norm=config.min_quat_norm
            ),
            config,
            clip_xyz=False,
        )
        for action in actions[:steps]
    ]


def eef_joint_command(
    action: np.ndarray,
    solver: FastLmIkSolver,
    read_joints: Callable[[], Sequence[float] | None],
) -> dict[str, float]:
    """Solve against fresh measured joints and recheck before the RPC."""
    current = read_joints()
    if current is None:
        raise RuntimeError("Cannot solve π0.5 EEF target without fresh joint feedback")
    solution = solver.solve(current, action[:3], action[3:7])
    solution = check_ik_feedback(solver, solution, read_joints())
    return dict(
        zip(
            JOINT_ACTION_NAMES_RAD,
            (*solution.joint_positions, float(action[7])),
            strict=True,
        )
    )
