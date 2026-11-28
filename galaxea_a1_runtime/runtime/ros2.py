"""Fixed ROS 2 deployment identities shared by application supervisors."""

ROS2_IMAGE = "galaxea-a1-runtime/ros2-jazzy:local"
ROS1_BRIDGE_IMAGE = "galaxea-a1-runtime/ros1-bridge:local"
LEGACY_DIAGNOSTICS_TOPIC = "/a1/legacy/diagnostics"


CAMERA_NAMESPACE = "/a1/cameras"


def camera_info_topic(name: str) -> str:
    """Return the color driver metadata topic, published per camera."""
    return f"{CAMERA_NAMESPACE}/{name}/color/camera_info"
