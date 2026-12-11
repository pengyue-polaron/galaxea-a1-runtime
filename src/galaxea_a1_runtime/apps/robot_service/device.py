"""A1 backend hosted by the supervised Robot service."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from galaxea_a1_protocol.contracts import (
    A1_CONTROL_FEATURE_NAMES,
    FeatureSpec,
    HealthReport,
    HealthStatus,
    RuntimeManifest,
    validate_feature_values,
)
from galaxea_a1_protocol.contracts import (
    RuntimeLifecycleError as LifecycleError,
)

from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.constants import IDLE_TIMEOUT_CODE
from galaxea_a1_runtime.gripper import denormalize_stroke, normalize_stroke
from galaxea_a1_runtime.runtime.a1_client import A1Client, A1ClientError

JOINT_FEATURE_KEYS = A1_CONTROL_FEATURE_NAMES[:-1]
GRIPPER_FEATURE_KEY = A1_CONTROL_FEATURE_NAMES[-1]


class _Session(Protocol):
    @property
    def is_connected(self) -> bool: ...

    def connect(self) -> None: ...

    def observe(self) -> Mapping[str, object]: ...

    def acquire_command_lease(self) -> None: ...

    def release_command_lease(self) -> None: ...

    def command(self, action: Mapping[str, object]) -> Mapping[str, object]: ...

    def health(self) -> HealthReport: ...

    def disconnect(self) -> None: ...


SessionFactory = Callable[[SystemConfig, float], _Session]


class A1RuntimeDevice:
    """Strict device whose construction performs no hardware access."""

    def __init__(
        self,
        *,
        system: SystemConfig,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.system = system
        self.device_connect_timeout_s = system.robot_service.device_connect_timeout_s
        self._session_factory = session_factory or _A1Session
        self._session: _Session | None = None
        self._manifest = _manifest_from_system(self.system)

    @property
    def manifest(self) -> RuntimeManifest:
        return self._manifest

    @property
    def is_connected(self) -> bool:
        return self._session is not None and self._session.is_connected

    def connect(self) -> None:
        if self.is_connected:
            raise LifecycleError("Galaxea A1 runtime device is already connected")
        session = self._session_factory(self.system, self.device_connect_timeout_s)
        try:
            session.connect()
        except BaseException as connect_error:
            try:
                session.disconnect()
            except BaseException as cleanup_error:
                raise BaseExceptionGroup(
                    "Galaxea A1 observation connection and cleanup failed",
                    [connect_error, cleanup_error],
                ) from connect_error
            raise
        self._session = session

    def observe(self) -> Mapping[str, object]:
        session = self._require_session()
        return validate_feature_values(
            session.observe(),
            self.manifest.observation_features,
        )

    def command(self, action: Mapping[str, object]) -> Mapping[str, object]:
        session = self._require_session()
        requested = validate_feature_values(action, self.manifest.action_features)
        sent = session.command(requested)
        return validate_feature_values(sent, self.manifest.action_features)

    def acquire_command_lease(self) -> None:
        self._require_session().acquire_command_lease()

    def release_command_lease(self) -> None:
        if self._session is not None:
            self._session.release_command_lease()

    def health(self) -> HealthReport:
        if not self.is_connected:
            return HealthReport(
                HealthStatus.UNKNOWN, "A1 runtime backend is disconnected"
            )
        return self._require_session().health()

    def disconnect(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            session.disconnect()

    def _require_session(self) -> _Session:
        if not self.is_connected or self._session is None:
            raise LifecycleError("Galaxea A1 runtime device is not connected")
        return self._session


def _manifest_from_system(system: SystemConfig) -> RuntimeManifest:
    observations = (
        *(FeatureSpec(name, unit="rad") for name in JOINT_FEATURE_KEYS),
        FeatureSpec(GRIPPER_FEATURE_KEY, minimum=0.0, maximum=1.0),
    )
    actions = (
        *(
            FeatureSpec(name, unit="rad", minimum=lower, maximum=upper)
            for name, lower, upper in zip(
                JOINT_FEATURE_KEYS,
                system.joint_safety.lower_limits,
                system.joint_safety.upper_limits,
                strict=True,
            )
        ),
        FeatureSpec(GRIPPER_FEATURE_KEY, minimum=0.0, maximum=1.0),
    )
    return RuntimeManifest(
        identifier="galaxea-a1",
        observation_features=observations,
        action_features=actions,
        metadata={
            "robot_type": "galaxea_a1",
            "control_path": "joint_target->planner->relay->serial",
        },
    )


class _A1Session:
    """Robot service peer for runtime feedback and fail-closed relay."""

    def __init__(self, system: SystemConfig, connect_timeout_s: float) -> None:
        self.system = system
        self.connect_timeout_s = connect_timeout_s
        self._client = A1Client()
        self._action_features = _manifest_from_system(system).action_features
        self._connected = False
        self._staged = False
        self._active = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self._connected:
            raise LifecycleError("A1 observation session is already open")
        deadline = time.monotonic() + self.connect_timeout_s
        while True:
            report = self._live_health()
            if report.status is HealthStatus.HEALTHY:
                self._connected = True
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LifecycleError(f"A1 is not ready: {report.summary}")
            time.sleep(min(0.05, remaining))

    def observe(self) -> Mapping[str, object]:
        if not self._connected:
            raise LifecycleError("A1 observation session is not connected")
        try:
            joints, gripper = self._feedback(self._client.status())
        except A1ClientError as exc:
            raise LifecycleError(str(exc)) from exc
        if joints is None or gripper is None:
            raise LifecycleError(
                "A1 observation is missing fresh joint or gripper feedback"
            )
        return {
            **dict(zip(JOINT_FEATURE_KEYS, joints, strict=True)),
            GRIPPER_FEATURE_KEY: normalize_stroke(
                gripper,
                stroke_min_mm=self.system.gripper.stroke_min_mm,
                stroke_max_mm=self.system.gripper.stroke_max_mm,
            ),
        }

    def acquire_command_lease(self) -> None:
        if not self._connected or self._staged:
            raise LifecycleError("A1 needs a connected session without a lease")
        try:
            status = self._client.status()
            report = self._status_health(status)
            if (
                report.status is not HealthStatus.HEALTHY
                or status.get("relay_state") != "LOCKED"
            ):
                raise LifecycleError(
                    f"A1 requires healthy LOCKED feedback: {report.summary}"
                )
            if status.get("readonly") is not False:
                raise LifecycleError("A1 runtime is read-only")
            joints, gripper = self._feedback(status)
            if joints is None or gripper is None:
                raise LifecycleError("A1 feedback expired before staging")

            self._client.command(joints, gripper)
            self._staged = True
            deadline = time.monotonic() + self.system.relay.enable_timeout_s
            status = self._client.arm(True)
            while status.get("relay_state") == "ARMING":
                remaining = deadline - time.monotonic()
                delay = min(0.05, self.system.relay.max_input_age_s / 2)
                if remaining <= delay:
                    raise LifecycleError(
                        f"A1 arming timed out: {_relay_summary(status)}"
                    )
                time.sleep(delay)
                # Refresh only the original aligned hold during arming.
                status = self._client.command(joints, gripper)
            if status.get("relay_state") != "ACTIVE":
                raise LifecycleError(f"A1 failed to arm: {_relay_summary(status)}")
            self._active = True
        except BaseException as exc:
            try:
                self.release_command_lease()
            except BaseException as cleanup_error:
                raise BaseExceptionGroup(
                    "A1 command acquisition and disarm failed",
                    [exc, cleanup_error],
                ) from exc
            if isinstance(exc, A1ClientError):
                raise LifecycleError(str(exc)) from exc
            raise

    def command(self, action: Mapping[str, object]) -> Mapping[str, object]:
        if not self._active:
            raise LifecycleError("A1 command lease is not active")
        try:
            values = validate_feature_values(action, self._action_features)
            joints = tuple(values[name] for name in JOINT_FEATURE_KEYS)
            gripper = denormalize_stroke(
                values[GRIPPER_FEATURE_KEY],
                stroke_min_mm=self.system.gripper.stroke_min_mm,
                stroke_max_mm=self.system.gripper.stroke_max_mm,
            )
            status = self._client.command(joints, gripper)
            if status.get("relay_state") != "ACTIVE":
                raise LifecycleError(f"A1 relay left ACTIVE: {_relay_summary(status)}")
        except BaseException as exc:
            try:
                self.release_command_lease()
            except BaseException as cleanup_error:
                # Leave the staged flag set so service cleanup can retry disarm.
                raise LifecycleError(
                    f"A1 command failed ({exc}); disarm failed ({cleanup_error})"
                ) from cleanup_error
            if isinstance(exc, A1ClientError):
                raise LifecycleError(str(exc)) from exc
            raise
        return values

    def release_command_lease(self) -> None:
        self._active = False
        # Observation-only sessions must never disarm another peer's lease.
        if self._staged:
            try:
                status = self._client.arm(False)
            except A1ClientError as exc:
                raise LifecycleError(str(exc)) from exc
            if status.get("relay_state") not in ("LOCKED", "FAULT"):
                raise LifecycleError(
                    f"A1 disarm was unconfirmed: {_relay_summary(status)}"
                )
            self._staged = False

    def disconnect(self) -> None:
        self._connected = False
        self.release_command_lease()

    def health(self) -> HealthReport:
        if not self._connected:
            return HealthReport(HealthStatus.UNKNOWN, "A1 session is disconnected")
        return self._live_health()

    def _live_health(self) -> HealthReport:
        try:
            return self._status_health(self._client.status())
        except A1ClientError as exc:
            return HealthReport(HealthStatus.DEGRADED, str(exc), {"socket_live": False})

    def _status_health(self, status: Mapping[str, Any]) -> HealthReport:
        joints, gripper = self._feedback(status)
        motor_status = status.get("motor_status")
        motor_fresh = _sample_fresh(motor_status, self.system.relay.max_status_age_s)
        codes = status.get("motor_errors")
        motor_ok = None
        if (
            motor_fresh
            and isinstance(codes, list)
            and len(codes) == len(JOINT_FEATURE_KEYS) + 1
        ):
            if all(type(code) is int and code >= 0 for code in codes):
                gripper_mask = (
                    IDLE_TIMEOUT_CODE | self.system.relay.gripper_ignored_error_mask
                )
                motor_ok = all(
                    code in (0, IDLE_TIMEOUT_CODE) for code in codes[:-1]
                ) and ((codes[-1] & ~gripper_mask) == 0)
        relay_state = status.get("relay_state")
        details = {
            "socket_live": True,
            "joints_fresh": joints is not None,
            "gripper_fresh": gripper is not None,
            "motor_status_fresh": motor_fresh,
            "motor_errors": codes if isinstance(codes, list) else [],
            "relay_state": str(relay_state),
            "readonly": status.get("readonly") is True,
        }
        summary = _relay_summary(status)
        if motor_ok is False:
            return HealthReport(
                HealthStatus.FAULT, f"{summary}; motor errors: {codes}", details
            )
        if relay_state == "FAULT":
            return HealthReport(HealthStatus.FAULT, summary, details)
        if joints is None or gripper is None or motor_ok is None:
            return HealthReport(
                HealthStatus.DEGRADED,
                f"{summary}; feedback or motor status unavailable or stale",
                details,
            )
        if relay_state not in ("LOCKED", "ARMING", "ACTIVE"):
            return HealthReport(HealthStatus.DEGRADED, summary, details)
        return HealthReport(HealthStatus.HEALTHY, summary, details)

    def _feedback(
        self, status: Mapping[str, Any]
    ) -> tuple[tuple[float, ...] | None, float | None]:
        signals = status.get("signals")
        if not isinstance(signals, dict):
            return None, None
        max_age = self.system.joint_safety.max_feedback_age_s
        raw_joints = _vector(
            signals.get("measured_joints"), len(JOINT_FEATURE_KEYS), max_age
        )
        names = status.get("joint_names")
        expected = self.system.joint_safety.names
        joints = None
        if (
            raw_joints is not None
            and isinstance(names, list)
            and len(names) == len(expected)
            and all(isinstance(name, str) for name in names)
            and set(names) == set(expected)
        ):
            by_name = dict(zip(names, raw_joints, strict=True))
            joints = tuple(by_name[name] for name in expected)
        raw_gripper = _vector(signals.get("measured_gripper"), 1, max_age)
        gripper = None
        if (
            raw_gripper
            and self.system.gripper.stroke_min_mm
            <= raw_gripper[0]
            <= self.system.gripper.stroke_max_mm
        ):
            gripper = raw_gripper[0]
        return joints, gripper


def _sample_fresh(sample: object, max_age_s: float) -> bool:
    if not isinstance(sample, dict):
        return False
    stamp = sample.get("received_at_s")
    return (
        type(stamp) in (int, float)
        and stamp > 0
        and 0 <= time.monotonic() - stamp <= max_age_s
    )


def _vector(sample: Any, count: int, max_age_s: float) -> tuple[float, ...] | None:
    if not _sample_fresh(sample, max_age_s):
        return None
    values = sample.get("values")
    if (
        isinstance(values, list)
        and len(values) == count
        and all(
            type(value) in (int, float) and math.isfinite(value) for value in values
        )
    ):
        return tuple(float(value) for value in values)
    return None


def _relay_summary(status: Mapping[str, Any]) -> str:
    diagnostics = status.get("diagnostics")
    for diagnostic in diagnostics if isinstance(diagnostics, list) else ():
        if isinstance(diagnostic, dict) and diagnostic.get("name") == "A1/Relay":
            return f"A1 relay {diagnostic.get('message')}"
    return f"A1 relay {status.get('relay_state', 'unknown')}"
