"""Single-source ``SkillRegistry`` schemas and HTTP ``RouteBinding``s for Galaxea A1."""

from __future__ import annotations

from typing import TYPE_CHECKING

from embodied_ops.skills import RouteBinding, SkillRegistry, SkillSpec

if TYPE_CHECKING:
    from .service import A1SkillService


def build_a1_skill_registry(service: A1SkillService) -> SkillRegistry:
    """Build the single-source ``embodied_ops.skills.SkillRegistry`` for Galaxea A1."""
    reg = SkillRegistry(robot_id="galaxea_a1", gate=service.gate)
    pos_schema = {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3,
    }
    quat_schema = {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 4,
        "maxItems": 4,
    }

    reg.register(
        SkillSpec(
            name="get_state",
            description="Read Galaxea A1 6-DoF joint angles, TCP pose, normalized gripper state, and safety status.",
            access="read",
        ),
        lambda _a, _c: service.get_state(),
    )
    reg.register(
        SkillSpec(
            name="observe_scene",
            description="Observe Galaxea A1 state and optionally capture a fresh JPEG snapshot.",
            input_schema={
                "type": "object",
                "properties": {
                    "camera": {"type": "string", "default": "front"},
                    "include_image_b64": {"type": "boolean", "default": False},
                },
            },
            access="read",
        ),
        lambda a, _c: service.observe_scene(
            camera=str(a.get("camera", "front")),
            include_image_b64=bool(a.get("include_image_b64", False)),
        ),
    )
    reg.register(
        SkillSpec(
            name="plan_move_eef",
            description="Dry-run 6-DoF analytical LM IK with URDF FK verification without moving Galaxea A1.",
            input_schema={
                "type": "object",
                "required": ["position"],
                "properties": {
                    "position": pos_schema,
                    "quat_wxyz": quat_schema,
                    "quat_xyzw": quat_schema,
                    "max_joint_delta_rad": {"type": "number"},
                },
            },
            access="read",
        ),
        lambda a, _c: service.plan_move_eef(a),
    )
    reg.register(
        SkillSpec(
            name="move_eef",
            description="Solve verified 6-DoF IK and execute a guarded end-effector motion on Galaxea A1.",
            input_schema={
                "type": "object",
                "required": ["position"],
                "properties": {
                    "position": pos_schema,
                    "quat_wxyz": quat_schema,
                    "quat_xyzw": quat_schema,
                    "speed_scale": {"type": "number", "default": 0.8},
                    "max_joint_delta_rad": {"type": "number"},
                },
            },
            access="mutate",
        ),
        lambda a, c: service.move_eef(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="move_joints",
            description="Execute a guarded 6-DoF joint-space move on Galaxea A1 (radians or degrees).",
            input_schema={
                "type": "object",
                "properties": {
                    "q_rad": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 6,
                        "maxItems": 6,
                    },
                    "q_deg": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 6,
                        "maxItems": 6,
                    },
                    "speed_scale": {"type": "number", "default": 0.8},
                },
            },
            access="mutate",
        ),
        lambda a, c: service.move_joints(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="set_gripper",
            description="Set Galaxea A1 gripper open fraction in [0.0, 1.0].",
            input_schema={
                "type": "object",
                "required": ["open_frac"],
                "properties": {"open_frac": {"type": "number"}},
            },
            access="mutate",
        ),
        lambda a, c: service.set_gripper(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="go_ready",
            description="Move Galaxea A1 to its tracked ready hover pose with open gripper.",
            input_schema={
                "type": "object",
                "properties": {"speed_scale": {"type": "number", "default": 0.8}},
            },
            access="mutate",
        ),
        lambda a, c: service.go_ready(
            speed_scale=float(a.get("speed_scale", 0.8)), token=c.token
        ),
    )
    reg.register(
        SkillSpec(
            name="go_park",
            description="Return Galaxea A1 to its tracked park pose with closed gripper.",
            input_schema={
                "type": "object",
                "properties": {"speed_scale": {"type": "number", "default": 0.6}},
            },
            access="mutate",
        ),
        lambda a, c: service.go_park(
            speed_scale=float(a.get("speed_scale", 0.6)), token=c.token
        ),
    )
    reg.register(
        SkillSpec(
            name="stop",
            description="Immediately cancel any executing Galaxea A1 skill.",
            access="control",
        ),
        lambda a, _c: service.stop(str(a.get("reason", "stop_requested"))),
    )
    return reg


def a1_http_routes() -> tuple[RouteBinding, ...]:
    """Return ergonomic Galaxea A1 REST routes bound onto ``SkillRegistry``."""
    return (
        RouteBinding("GET", "/api/state", "get_state"),
        RouteBinding(
            "GET",
            "/api/scene",
            "observe_scene",
            arg_builder=lambda _b, qs: {
                "camera": qs.get("camera", ["front"])[0],
                "include_image_b64": qs.get("include_image", ["0"])[0]
                in ("1", "true", "yes"),
            },
        ),
        RouteBinding("POST", "/api/plan/move_eef", "plan_move_eef"),
        RouteBinding("POST", "/api/skill/move_eef", "move_eef"),
        RouteBinding("POST", "/api/skill/move_joints", "move_joints"),
        RouteBinding("POST", "/api/skill/gripper", "set_gripper"),
        RouteBinding("POST", "/api/skill/ready", "go_ready"),
        RouteBinding("POST", "/api/skill/park", "go_park"),
        RouteBinding("POST", "/api/skill/stop", "stop"),
    )
