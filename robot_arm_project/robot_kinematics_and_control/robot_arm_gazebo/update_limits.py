from pathlib import Path
import re

urdf_path = Path.home() / "ros2_ws/src/robot_arm_gazebo/urdf/robot_arm.urdf"

text = urdf_path.read_text()

limits = {
    "shoulder_joint": (10, 1.0),
    "arm2_joint": (10, 1.0),
    "wrist_joint": (5, 1.0),
    "gripper_base": (5, 1.0),
    "left_gear_joint": (2, 1.0),
    "right_link_joint": (2, 1.0),
    "right_gear_joint": (2, 1.0),
    "right_finger_joint": (2, 1.0),
    "left_finger_joint": (2, 1.0),
    "left_link_joint": (2, 1.0),
}

for joint_name, (effort, velocity) in limits.items():
    pattern = (
        rf'(<joint name="{re.escape(joint_name)}"[^>]*>.*?)'
        rf'<limit lower="([^"]+)" upper="([^"]+)" '
        rf'effort="[^"]+" velocity="[^"]+" />'
    )

    replacement = (
        rf'\1<limit lower="\2" upper="\3" '
        rf'effort="{effort}" velocity="{velocity}" />'
    )

    text, count = re.subn(pattern, replacement, text, count=1, flags=re.DOTALL)

    if count != 1:
        raise RuntimeError(f"Could not safely update {joint_name}")

# Add limits to the continuous base joint.
pattern = r'(<joint name="rotating_base_joint"[^>]*>.*?<axis xyz="[^"]+" />)'
replacement = r'\1\n    <limit effort="10" velocity="1.0" />'

text, count = re.subn(pattern, replacement, text, count=1, flags=re.DOTALL)

if count != 1:
    raise RuntimeError("Could not safely update rotating_base_joint")

urdf_path.write_text(text)

print("Simulation joint limits updated successfully.")
