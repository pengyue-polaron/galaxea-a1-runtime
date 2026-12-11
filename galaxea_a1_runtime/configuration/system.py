"""Typed configuration for the physical A1 system shared by every app."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from dataclasses import dataclass
from ipaddress import AddressValueError, IPv4Address
from pathlib import Path

from galaxea_a1_runtime.configuration.base import (
    boolean,
    float_tuple,
    floating,
    integer,
    integer_tuple,
    load_toml,
    number,
    repo_path,
    require_exact_keys,
    required_table,
    shell_assign,
    string,
    string_tuple,
)
from galaxea_a1_runtime.configuration.cameras import (
    SystemCameraDeviceConfig,
    SystemCamerasConfig,
    SystemRealSenseCameraConfig,
    SystemV4l2CameraConfig,
    parse_system_cameras,
)
from galaxea_a1_runtime.configuration.camera_diagnostics import (
    CameraDiagnosticsConfig,
    parse_camera_diagnostics_config,
)
from galaxea_a1_runtime.configuration.cli import run_config_renderer
from galaxea_a1_runtime.configuration.paths import SYSTEM_CONFIG
from galaxea_a1_runtime.configuration.observability import (
    ObservabilityConfig,
    parse_observability_config,
)
from galaxea_a1_runtime.configuration.web_preview import (
    WebPreviewConfig,
    parse_web_preview_config,
)
from galaxea_a1_runtime.constants import ARM_JOINT_COUNT

__all__ = [
    "SYSTEM_CONFIG",
    "CameraDiagnosticsConfig",
    "SystemCameraDeviceConfig",
    "SystemCamerasConfig",
    "SystemConfig",
    "SystemEefConfig",
    "SystemEefIkConfig",
    "SystemRobotServiceConfig",
    "SystemGripperConfig",
    "SystemHostConfig",
    "SystemJointSafetyConfig",
    "SystemOperatorPanelConfig",
    "ObservabilityConfig",
    "SystemRealSenseCameraConfig",
    "SystemRelayConfig",
    "SystemStartupConfig",
    "SystemV4l2CameraConfig",
    "bash_config",
    "load_system_config",
    "render_shell_values",
]


@dataclass(frozen=True)
class SystemHostConfig:
    a1_serial: str


@dataclass(frozen=True)
class SystemRelayConfig:
    rate_hz: float
    status_rate_hz: float
    enable_timeout_s: float
    max_status_age_s: float
    max_input_age_s: float
    arming_timeout_s: float
    gripper_ignored_error_mask: int
    allowed_control_modes: tuple[int, ...]


@dataclass(frozen=True)
class SystemStartupConfig:
    joint_feedback_timeout_s: float
    feedback_timeout_s: float
    tmux_process_grace_s: int


@dataclass(frozen=True)
class SystemRobotServiceConfig:
    endpoint: str
    device_connect_timeout_s: float
    rpc_timeout_s: float
    command_timeout_s: float
    lease_timeout_s: float
    server_startup_timeout_s: float
    server_shutdown_timeout_s: float


@dataclass(frozen=True)
class SystemOperatorPanelConfig:
    bind: str
    port: int
    control_enabled: bool


@dataclass(frozen=True)
class SystemJointSafetyConfig:
    names: tuple[str, ...]
    lower_limits: tuple[float, ...]
    upper_limits: tuple[float, ...]
    initial_alignment_tolerance_rad: float
    state_timeout_s: float
    max_feedback_age_s: float


@dataclass(frozen=True)
class SystemEefConfig:
    xyz_min: tuple[float, float, float]
    xyz_max: tuple[float, float, float]
    min_quat_norm: float
    max_feedback_age_s: float
    feedback_wait_timeout_s: float


@dataclass(frozen=True)
class SystemEefIkConfig:
    urdf: Path
    base_link: str
    tip_link: str
    position_tolerance_m: float
    orientation_tolerance_rad: float
    max_solution_delta_rad: float


@dataclass(frozen=True)
class SystemGripperConfig:
    stroke_min_mm: float
    stroke_max_mm: float


@dataclass(frozen=True)
class SystemConfig:
    path: Path
    host: SystemHostConfig
    relay: SystemRelayConfig
    startup: SystemStartupConfig
    robot_service: SystemRobotServiceConfig
    joint_safety: SystemJointSafetyConfig
    eef: SystemEefConfig
    eef_ik: SystemEefIkConfig
    gripper: SystemGripperConfig
    cameras: SystemCamerasConfig
    camera_diagnostics: CameraDiagnosticsConfig
    web_preview: WebPreviewConfig
    observability: ObservabilityConfig
    operator_panel: SystemOperatorPanelConfig


def load_system_config(path: Path, *, repo_root: Path | None = None) -> SystemConfig:
    path, repo_root, data = load_toml(path, repo_root=repo_root)
    require_exact_keys(
        data,
        required={
            "host",
            "relay",
            "startup",
            "robot_service",
            "joint_safety",
            "eef",
            "eef_ik",
            "gripper",
            "cameras",
            "camera_diagnostics",
            "web_preview",
            "observability",
            "operator_panel",
        },
        label="system config",
    )
    host = required_table(data, "host")
    relay = required_table(data, "relay")
    startup = required_table(data, "startup")
    robot_service = required_table(data, "robot_service")
    joint = required_table(data, "joint_safety")
    eef = required_table(data, "eef")
    eef_ik = required_table(data, "eef_ik")
    gripper = required_table(data, "gripper")
    cameras = required_table(data, "cameras")
    operator_panel = required_table(data, "operator_panel")
    require_exact_keys(host, required={"a1_serial"}, label="host")
    require_exact_keys(
        relay, required=set(SystemRelayConfig.__annotations__), label="relay"
    )
    require_exact_keys(
        startup, required=set(SystemStartupConfig.__annotations__), label="startup"
    )
    require_exact_keys(
        robot_service,
        required=set(SystemRobotServiceConfig.__annotations__),
        label="robot_service",
    )
    require_exact_keys(
        joint,
        required=set(SystemJointSafetyConfig.__annotations__),
        label="joint_safety",
    )
    require_exact_keys(eef, required=set(SystemEefConfig.__annotations__), label="eef")
    require_exact_keys(
        eef_ik, required=set(SystemEefIkConfig.__annotations__), label="eef_ik"
    )
    require_exact_keys(
        gripper, required=set(SystemGripperConfig.__annotations__), label="gripper"
    )
    require_exact_keys(
        operator_panel,
        required=set(SystemOperatorPanelConfig.__annotations__),
        label="operator_panel",
    )
    config = SystemConfig(
        path=path,
        host=SystemHostConfig(a1_serial=string(host, "a1_serial")),
        relay=SystemRelayConfig(
            rate_hz=floating(relay, "rate_hz"),
            status_rate_hz=floating(relay, "status_rate_hz"),
            enable_timeout_s=floating(relay, "enable_timeout_s"),
            max_status_age_s=floating(relay, "max_status_age_s"),
            max_input_age_s=floating(relay, "max_input_age_s"),
            arming_timeout_s=floating(relay, "arming_timeout_s"),
            gripper_ignored_error_mask=integer(relay, "gripper_ignored_error_mask"),
            allowed_control_modes=integer_tuple(relay, "allowed_control_modes"),
        ),
        startup=SystemStartupConfig(
            joint_feedback_timeout_s=floating(startup, "joint_feedback_timeout_s"),
            feedback_timeout_s=floating(startup, "feedback_timeout_s"),
            tmux_process_grace_s=integer(startup, "tmux_process_grace_s"),
        ),
        robot_service=SystemRobotServiceConfig(
            endpoint=string(robot_service, "endpoint"),
            device_connect_timeout_s=floating(
                robot_service, "device_connect_timeout_s"
            ),
            rpc_timeout_s=floating(robot_service, "rpc_timeout_s"),
            command_timeout_s=floating(robot_service, "command_timeout_s"),
            lease_timeout_s=floating(robot_service, "lease_timeout_s"),
            server_startup_timeout_s=floating(
                robot_service, "server_startup_timeout_s"
            ),
            server_shutdown_timeout_s=floating(
                robot_service, "server_shutdown_timeout_s"
            ),
        ),
        joint_safety=SystemJointSafetyConfig(
            names=string_tuple(joint, "names", ARM_JOINT_COUNT),
            lower_limits=float_tuple(joint, "lower_limits", ARM_JOINT_COUNT),
            upper_limits=float_tuple(joint, "upper_limits", ARM_JOINT_COUNT),
            initial_alignment_tolerance_rad=floating(
                joint, "initial_alignment_tolerance_rad"
            ),
            state_timeout_s=floating(joint, "state_timeout_s"),
            max_feedback_age_s=floating(joint, "max_feedback_age_s"),
        ),
        eef=SystemEefConfig(
            xyz_min=float_tuple(eef, "xyz_min", 3),
            xyz_max=float_tuple(eef, "xyz_max", 3),
            min_quat_norm=floating(eef, "min_quat_norm"),
            max_feedback_age_s=floating(eef, "max_feedback_age_s"),
            feedback_wait_timeout_s=floating(eef, "feedback_wait_timeout_s"),
        ),
        eef_ik=SystemEefIkConfig(
            urdf=repo_path(repo_root, string(eef_ik, "urdf")),
            base_link=string(eef_ik, "base_link"),
            tip_link=string(eef_ik, "tip_link"),
            position_tolerance_m=floating(eef_ik, "position_tolerance_m"),
            orientation_tolerance_rad=floating(eef_ik, "orientation_tolerance_rad"),
            max_solution_delta_rad=floating(eef_ik, "max_solution_delta_rad"),
        ),
        gripper=SystemGripperConfig(
            stroke_min_mm=floating(gripper, "stroke_min_mm"),
            stroke_max_mm=floating(gripper, "stroke_max_mm"),
        ),
        cameras=parse_system_cameras(cameras),
        camera_diagnostics=parse_camera_diagnostics_config(
            required_table(data, "camera_diagnostics"), repo_root=repo_root
        ),
        web_preview=parse_web_preview_config(
            required_table(data, "web_preview"), repo_root=repo_root
        ),
        observability=parse_observability_config(
            required_table(data, "observability"), repo_root=repo_root
        ),
        operator_panel=SystemOperatorPanelConfig(
            bind=string(operator_panel, "bind"),
            port=integer(operator_panel, "port"),
            control_enabled=boolean(operator_panel, "control_enabled"),
        ),
    )
    validate_system_config(config)
    return config


def _validate_robot_service_endpoint(endpoint: str) -> None:
    """Validate the configured local socket without importing the plugin stack."""

    if endpoint.strip() != endpoint or not endpoint.startswith("unix:///"):
        raise ValueError("robot_service.endpoint must use an absolute unix:/// path")
    socket_path = Path(endpoint.removeprefix("unix://"))
    if not socket_path.is_absolute() or socket_path == Path("/"):
        raise ValueError(
            "robot_service.endpoint must use an absolute, non-root Unix socket path"
        )
    if len(str(socket_path).encode()) > 100:
        raise ValueError("robot_service.endpoint is too long for portable AF_UNIX use")


def validate_system_config(config: SystemConfig) -> None:
    try:
        IPv4Address(config.operator_panel.bind)
    except AddressValueError as exc:
        raise ValueError("operator_panel.bind must be an IPv4 address") from exc
    if not 1 <= config.operator_panel.port <= 65535:
        raise ValueError("operator_panel.port must be in [1, 65535]")
    if not config.host.a1_serial.startswith("/dev/") or any(
        character.isspace() for character in config.host.a1_serial
    ):
        raise ValueError("host.a1_serial must be a whitespace-free path under /dev")
    ports = {
        "observability.port": config.observability.port,
        "observability.viser_port": config.observability.viser_port,
        "operator_panel.port": config.operator_panel.port,
        "web_preview.port": config.web_preview.port,
    }
    if len(set(ports.values())) != len(ports):
        raise ValueError(f"Web endpoint ports must be distinct: {ports}")
    if any(
        lo >= hi
        for lo, hi in zip(
            config.joint_safety.lower_limits,
            config.joint_safety.upper_limits,
            strict=True,
        )
    ):
        raise ValueError("joint_safety lower_limits must be below upper_limits")
    if len(set(config.joint_safety.names)) != len(config.joint_safety.names):
        raise ValueError("joint_safety.names must not contain duplicates")
    for name, value in (
        (
            "initial_alignment_tolerance_rad",
            config.joint_safety.initial_alignment_tolerance_rad,
        ),
        ("state_timeout_s", config.joint_safety.state_timeout_s),
        ("max_feedback_age_s", config.joint_safety.max_feedback_age_s),
    ):
        if value <= 0:
            raise ValueError(f"joint_safety.{name} must be positive")
    if any(
        lo >= hi for lo, hi in zip(config.eef.xyz_min, config.eef.xyz_max, strict=True)
    ):
        raise ValueError("eef.xyz_min must be below xyz_max")
    if (
        min(
            config.eef.min_quat_norm,
            config.eef.max_feedback_age_s,
            config.eef.feedback_wait_timeout_s,
        )
        <= 0
    ):
        raise ValueError("eef quaternion and feedback limits must be positive")
    if not config.eef_ik.urdf.is_file():
        raise ValueError(f"eef_ik.urdf is missing: {config.eef_ik.urdf}")
    if (
        min(
            config.eef_ik.position_tolerance_m,
            config.eef_ik.orientation_tolerance_rad,
            config.eef_ik.max_solution_delta_rad,
        )
        <= 0
    ):
        raise ValueError("eef_ik numeric settings must be positive")
    if config.gripper.stroke_max_mm <= config.gripper.stroke_min_mm:
        raise ValueError("gripper stroke range is invalid")
    if (
        min(
            config.relay.enable_timeout_s,
            config.relay.rate_hz,
            config.relay.status_rate_hz,
            config.relay.max_status_age_s,
            config.relay.max_input_age_s,
            config.relay.arming_timeout_s,
        )
        <= 0
    ):
        raise ValueError("relay timeouts must be positive")
    if not config.relay.allowed_control_modes:
        raise ValueError("relay.allowed_control_modes must not be empty")
    if not 0 <= config.relay.gripper_ignored_error_mask <= 0xFFFFFFFF:
        raise ValueError("relay.gripper_ignored_error_mask must be a uint32 mask")
    if len(set(config.relay.allowed_control_modes)) != len(
        config.relay.allowed_control_modes
    ) or any(mode < 0 or mode > 255 for mode in config.relay.allowed_control_modes):
        raise ValueError("relay.allowed_control_modes must contain unique uint8 values")
    if (
        min(
            config.startup.joint_feedback_timeout_s,
            config.startup.feedback_timeout_s,
            config.startup.tmux_process_grace_s,
        )
        < 1
    ):
        raise ValueError("startup timeouts must be at least one second")
    _validate_robot_service_endpoint(config.robot_service.endpoint)
    if (
        min(
            config.robot_service.device_connect_timeout_s,
            config.robot_service.rpc_timeout_s,
            config.robot_service.command_timeout_s,
            config.robot_service.lease_timeout_s,
            config.robot_service.server_startup_timeout_s,
            config.robot_service.server_shutdown_timeout_s,
        )
        <= 0
    ):
        raise ValueError("robot_service timeouts must be positive")
    if config.robot_service.rpc_timeout_s >= config.robot_service.lease_timeout_s:
        raise ValueError("robot_service.rpc_timeout_s must be below lease_timeout_s")
    if not (
        config.robot_service.rpc_timeout_s
        < config.robot_service.command_timeout_s
        <= config.robot_service.lease_timeout_s
    ):
        raise ValueError(
            "robot_service.command_timeout_s must be above rpc_timeout_s "
            "and no greater than lease_timeout_s"
        )


def shell_values(config: SystemConfig) -> dict[str, str]:
    """Return the canonical system-to-shell lifecycle mapping."""

    return {
        "SYSTEM_CONFIG_PATH": str(config.path),
        "SERIAL": config.host.a1_serial,
        "A1_URDF": str(config.eef_ik.urdf),
        "WRIST_BACKEND": config.cameras.wrist.backend,
        "WRIST_CAMERA": (
            config.cameras.wrist.device
            if isinstance(config.cameras.wrist, SystemV4l2CameraConfig)
            else ""
        ),
        "WEB_PREVIEW_BIND": config.web_preview.bind,
        "WEB_PREVIEW_PORT": str(config.web_preview.port),
        "WEB_PREVIEW_STARTUP_TIMEOUT_S": number(config.web_preview.startup_timeout_s),
        "WEB_PREVIEW_SHUTDOWN_TIMEOUT_S": number(config.web_preview.shutdown_timeout_s),
        "OBSERVABILITY_ENABLED": "true" if config.observability.enabled else "false",
        "VISER_PORT": str(config.observability.viser_port),
        "VISER_BIND": config.observability.viser_bind,
        "OBSERVABILITY_STARTUP_TIMEOUT_S": number(
            config.observability.startup_timeout_s
        ),
        "OBSERVABILITY_SHUTDOWN_TIMEOUT_S": number(
            config.observability.shutdown_timeout_s
        ),
        "GRIPPER_MIN_STROKE_MM": number(config.gripper.stroke_min_mm),
        "GRIPPER_MAX_STROKE_MM": number(config.gripper.stroke_max_mm),
        "JOINT_FEEDBACK_STARTUP_TIMEOUT_S": number(
            config.startup.joint_feedback_timeout_s
        ),
        "FEEDBACK_STARTUP_TIMEOUT_S": number(config.startup.feedback_timeout_s),
        "TMUX_STARTUP_GRACE_S": str(config.startup.tmux_process_grace_s),
        "A1_ROBOT_SERVICE_ENDPOINT": config.robot_service.endpoint,
        "A1_ROBOT_SERVICE_SERVER_STARTUP_TIMEOUT_S": number(
            config.robot_service.server_startup_timeout_s
        ),
        "A1_ROBOT_SERVICE_SERVER_SHUTDOWN_TIMEOUT_S": number(
            config.robot_service.server_shutdown_timeout_s
        ),
    }


def render_shell_values(config: SystemConfig, names: Iterable[str]) -> str:
    values = shell_values(config)
    requested = tuple(names)
    unknown = tuple(name for name in requested if name not in values)
    if unknown:
        raise ValueError(f"unknown system shell value(s): {list(unknown)}")
    return "\n".join(shell_assign(name, values[name]) for name in requested)


def bash_config(config: SystemConfig) -> str:
    """Emit the physical runtime contract for the boring shell entrypoints."""

    return render_shell_values(
        config,
        (
            "SYSTEM_CONFIG_PATH",
            "SERIAL",
            "A1_URDF",
            "WEB_PREVIEW_BIND",
            "WEB_PREVIEW_PORT",
            "WEB_PREVIEW_STARTUP_TIMEOUT_S",
            "WEB_PREVIEW_SHUTDOWN_TIMEOUT_S",
            "OBSERVABILITY_ENABLED",
            "VISER_PORT",
            "VISER_BIND",
            "OBSERVABILITY_STARTUP_TIMEOUT_S",
            "OBSERVABILITY_SHUTDOWN_TIMEOUT_S",
            "JOINT_FEEDBACK_STARTUP_TIMEOUT_S",
            "FEEDBACK_STARTUP_TIMEOUT_S",
            "TMUX_STARTUP_GRACE_S",
            "A1_ROBOT_SERVICE_ENDPOINT",
            "A1_ROBOT_SERVICE_SERVER_STARTUP_TIMEOUT_S",
            "A1_ROBOT_SERVICE_SERVER_SHUTDOWN_TIMEOUT_S",
        ),
    )


def main(argv: list[str] | None = None) -> int:
    return run_config_renderer(
        argv,
        description="Read the unique A1 physical system config.",
        default_config=SYSTEM_CONFIG,
        load_config=load_system_config,
        render_shell=bash_config,
    )


if __name__ == "__main__":
    sys.exit(main())
