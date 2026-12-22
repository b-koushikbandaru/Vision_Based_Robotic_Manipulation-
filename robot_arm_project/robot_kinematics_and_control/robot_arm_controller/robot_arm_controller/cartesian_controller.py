

import json
import math
import time

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .arm_kinematics import ArmIK


# ============================================================
# ROBOT CONFIGURATION
# ============================================================

ARM_JOINTS = [
    "rotating_base_joint",
    "shoulder_joint",
    "arm2_joint",
    "wrist_joint",
    "gripper_base_joint",
]

GRIPPER_JOINT = "left_gear_joint"

ALL_JOINTS = ARM_JOINTS + [GRIPPER_JOINT]

BASE_INDEX = ARM_JOINTS.index("rotating_base_joint")

WRIST_INDEX = ARM_JOINTS.index("wrist_joint")


# ============================================================
# CARTESIAN MOVEMENT
# ============================================================

CARTESIAN_SPEED = 0.05       # metres per second
MAX_STEP = 0.005             # maximum waypoint distance: 5 mm

IK_TOLERANCE = 0.001         # 1 mm IK position tolerance

WAYPOINT_REACHED_TOLERANCE = 0.002  # 2 mm feedback tolerance

WAYPOINT_TIMEOUT = 1.0       # seconds before a stalled waypoint is dropped


# ============================================================
# TIMING
# ============================================================

UPDATE_INTERVAL = 0.10

TRAJECTORY_TIME = 0.10

COMMAND_TIMEOUT = 0.50


# ============================================================
# ORIENTATION
# ============================================================

MAX_WRIST_ANGLE = math.radians(45.0)

WRIST_MIN = -math.pi
WRIST_MAX = math.pi


# ============================================================
# GRIPPER
# ============================================================

GRIPPER_OPEN_POSITION = -0.3

GRIPPER_CLOSED_POSITION = 0.3


# ============================================================
# CARTESIAN DIRECTIONS
# ============================================================

DIRECTIONS = {

    "RIGHT":     (1.0, 0.0, 0.0),
    "LEFT":      (-1.0, 0.0, 0.0),

    "FORWARD":   (0.0, 1.0, 0.0),
    "BACKWARD":  (0.0, -1.0, 0.0),

    "UP":        (0.0, 0.0, 1.0),
    "DOWN":      (0.0, 0.0, -1.0),
}

# RIGHT / LEFT are executed as an arc about the base axis, so the
# rotating base joint is the primary mover for sideways motion.
LATERAL_SIDES = {

    "RIGHT":  1.0,
    "LEFT":  -1.0,
}


# ============================================================
# CARTESIAN CONTROLLER
# ============================================================

class CartesianController(Node):

    def __init__(self):

        super().__init__("cartesian_controller")

        self.ik = ArmIK()

        # ----------------------------------------------------
        # JOINT STATES
        # ----------------------------------------------------

        self.joint_positions = {}

        self.current_q = None

        # ----------------------------------------------------
        # COMMANDS
        # ----------------------------------------------------

        self.command = {}

        self.last_command_time = 0.0

        self.current_mode = "POSITION"

        # ----------------------------------------------------
        # CARTESIAN WAYPOINT CONTROL
        # ----------------------------------------------------

        self.pending_waypoint = None

        self.pending_waypoint_time = None

        self.last_update_time = time.monotonic()

        self.target_rotation = None

        # Base joint angle at which target_rotation was captured.
        self.target_base_angle = None

        # ----------------------------------------------------
        # ORIENTATION CONTROL
        # ----------------------------------------------------

        self.orientation_reference_angle = None

        self.orientation_reference_wrist = None

        self.orientation_hold_positions = None

        # ----------------------------------------------------
        # GRIPPER CONTROL
        # ----------------------------------------------------

        self.gripper_state = "UNKNOWN"

        self.gripper_target_position = None

        # ----------------------------------------------------
        # TRAJECTORY TRACKING
        # ----------------------------------------------------

        self.last_sent_positions = None

        # ----------------------------------------------------
        # SUBSCRIBERS
        # ----------------------------------------------------

        self.joint_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self.joint_state_callback,
            10
        )

        self.command_sub = self.create_subscription(
            String,
            "/robot_commands",
            self.command_callback,
            10
        )

        # ----------------------------------------------------
        # PUBLISHER
        # ----------------------------------------------------

        self.trajectory_pub = self.create_publisher(
            JointTrajectory,
            "/joint_trajectory_controller/joint_trajectory",
            10
        )

        # ----------------------------------------------------
        # TIMER
        # ----------------------------------------------------

        self.timer = self.create_timer(
            UPDATE_INTERVAL,
            self.control_loop
        )

        self.get_logger().info(
            "Cartesian controller started."
        )

    # ========================================================
    # JOINT STATE CALLBACK
    # ========================================================

    def joint_state_callback(self, msg):

        for name, position in zip(msg.name, msg.position):

            self.joint_positions[name] = position

        if all(name in self.joint_positions for name in ARM_JOINTS):

            self.current_q = [
                self.joint_positions[name]
                for name in ARM_JOINTS
            ]

        # Initialize the gripper target from its actual state.
        if (
            self.gripper_target_position is None
            and GRIPPER_JOINT in self.joint_positions
        ):

            self.gripper_target_position = (
                self.joint_positions[GRIPPER_JOINT]
            )

    # ========================================================
    # COMMAND CALLBACK
    # ========================================================

    def command_callback(self, msg):

        try:

            data = json.loads(msg.data)

            movement = str(
                data.get("movement", "STOP")
            ).upper().strip()

            if movement.startswith("MOVING "):

                movement = movement.replace(
                    "MOVING ",
                    "",
                    1
                )

            mode = str(
                data.get("mode", "POSITION")
            ).upper().strip()

            angle = data.get("angle_deg", None)

            gripper = str(
                data.get("gripper", "UNKNOWN")
            ).upper().strip()

            self.command = {

                "movement": movement,

                "mode": mode,

                "angle_deg": angle,

                "gripper": gripper,
            }

            self.last_command_time = time.monotonic()

        except (json.JSONDecodeError, TypeError, ValueError) as error:

            self.get_logger().warning(
                f"Invalid command: {error}"
            )

    # ========================================================
    # FORWARD KINEMATICS
    # ========================================================

    def get_current_pose(self):

        if self.current_q is None:

            return None, None

        position, rotation = self.ik.forward_pose(
            self.current_q
        )

        return position, rotation

    # ========================================================
    # INITIALIZE POSITION MODE
    # ========================================================

    def initialize_position_control(self):

        position, rotation = self.get_current_pose()

        if position is None:

            return False

        self.target_rotation = rotation

        self.target_base_angle = float(
            self.current_q[BASE_INDEX]
        )

        self.pending_waypoint = None

        self.pending_waypoint_time = None

        self.get_logger().info(
            "POSITION mode initialized."
        )

        return True

    # ========================================================
    # CHECK CARTESIAN WAYPOINT
    # ========================================================

    def waypoint_reached(self):

        if self.pending_waypoint is None:

            return True

        actual_position, _ = self.get_current_pose()

        if actual_position is None:

            return False

        error = math.sqrt(

            sum(

                (
                    actual_position[i]
                    - self.pending_waypoint[i]
                ) ** 2

                for i in range(3)
            )
        )

        if error <= WAYPOINT_REACHED_TOLERANCE:

            self.pending_waypoint = None

            self.pending_waypoint_time = None

            return True

        # Do not stall forever on a waypoint that is never reached.
        if (
            self.pending_waypoint_time is not None
            and time.monotonic() - self.pending_waypoint_time
            > WAYPOINT_TIMEOUT
        ):

            self.pending_waypoint = None

            self.pending_waypoint_time = None

            return True

        return False

    # ========================================================
    # POSITION CONTROL
    # ========================================================

    def position_control(self, movement):

        if self.current_q is None:

            return

        direction = DIRECTIONS.get(movement)

        if direction is None:

            return

        # Initialize the orientation reference.
        if self.target_rotation is None:

            if not self.initialize_position_control():

                return

        # Do not generate another waypoint before reaching
        # the previous waypoint.

        if not self.waypoint_reached():

            return

        now = time.monotonic()

        dt = min(

            now - self.last_update_time,

            UPDATE_INTERVAL * 2.0
        )

        self.last_update_time = now

        distance = min(

            CARTESIAN_SPEED * dt,

            MAX_STEP
        )

        # Use actual measured TCP position as the starting point.
        actual_position, _ = self.get_current_pose()

        if actual_position is None:

            return

        proposed_target = list(actual_position)

        ik_seed = self.current_q

        side = LATERAL_SIDES.get(movement)

        lateral_done = False

        if side is not None:

            # RIGHT / LEFT: arc about the base axis. The base joint
            # provides the sideways motion; the IK seed already
            # contains that base rotation, and the remaining joints
            # only compensate where required.
            status, lateral_target, lateral_seed = (
                self.ik.lateral_step(
                    self.current_q,
                    distance,
                    side
                )
            )

            if status == "OK":

                proposed_target = [
                    float(value) for value in lateral_target
                ]

                ik_seed = [
                    float(value) for value in lateral_seed
                ]

                lateral_done = True

            elif status == "AT_LIMIT":

                self.get_logger().warning(
                    "Base joint limit reached; cannot move "
                    f"{movement} any further.",
                    throttle_duration_sec=2.0
                )

                return

            # "NEAR_AXIS": TCP is too close to the base axis for
            # an arc. Fall through to the generic Cartesian step.

        if not lateral_done:

            # Change only the selected Cartesian coordinate.
            for axis in range(3):

                proposed_target[axis] += (
                    direction[axis] * distance
                )

        # Solve IK using the position-priority solver. The
        # orientation target follows the base rotation so that
        # sideways motion does not fight the orientation task.
        success, q_solution, position_error, orientation_error, iterations = (
            self.ik.inverse_pose(

                proposed_target,

                self.target_rotation,

                seed=ik_seed,

                position_tolerance=IK_TOLERANCE,

                orientation_weight=0.5,

                reference_base_angle=self.target_base_angle
            )
        )

        if not success:

            self.get_logger().warning(

                f"IK failed. Position error: {position_error:.5f} m"
            )

            return

        # Record this waypoint.
        # The next waypoint will not be generated until
        # joint-state feedback confirms this one is reached.

        self.pending_waypoint = proposed_target

        self.pending_waypoint_time = now

        self.publish_trajectory(q_solution)

    # ========================================================
    # INITIALIZE ORIENTATION MODE
    # ========================================================

    def initialize_orientation_control(self, angle):

        if self.current_q is None or angle is None:

            return False

        # Capture all five joint positions at mode entry.
        self.orientation_hold_positions = list(
            self.current_q
        )

        # Capture the camera reference angle.
        self.orientation_reference_angle = float(angle)

        # Capture the wrist starting position.
        self.orientation_reference_wrist = (
            self.current_q[WRIST_INDEX]
        )

        self.get_logger().info(
            "ORIENTATION mode initialized. "
            "Only wrist_joint will move."
        )

        return True

    # ========================================================
    # ORIENTATION CONTROL
    # ========================================================

    def orientation_control(self, angle):

        if angle is None:

            return

        if self.orientation_hold_positions is None:

            if not self.initialize_orientation_control(angle):

                return

        angle_difference = (

            float(angle)
            - self.orientation_reference_angle
        )

        angle_difference = max(

            -45.0,

            min(45.0, angle_difference)
        )

        wrist_target = (

            self.orientation_reference_wrist
            + math.radians(angle_difference)
        )

        wrist_target = max(

            WRIST_MIN,

            min(WRIST_MAX, wrist_target)
        )

        # Start from the saved joint positions, NOT current_q.
        q_target = list(
            self.orientation_hold_positions
        )

        # Change only the wrist.
        q_target[WRIST_INDEX] = wrist_target

        self.publish_trajectory(q_target)

    # ========================================================
    # GRIPPER CONTROL
    # ========================================================

    def update_gripper_target(self):

        gripper = self.command.get(
            "gripper",
            "UNKNOWN"
        )

        if gripper == "OPEN":

            self.gripper_target_position = (
                GRIPPER_OPEN_POSITION
            )

        elif gripper == "CLOSE":

            self.gripper_target_position = (
                GRIPPER_CLOSED_POSITION
            )

        # UNKNOWN deliberately does nothing.
        # Previous gripper target is retained.

    # ========================================================
    # TRAJECTORY PUBLISHER
    # ========================================================

    def publish_trajectory(self, arm_positions):

        if self.current_q is None:

            return

        # Use the stored gripper target.
        # If not initialized, use the measured position.

        if self.gripper_target_position is None:

            if GRIPPER_JOINT in self.joint_positions:

                gripper_position = (
                    self.joint_positions[GRIPPER_JOINT]
                )

            else:

                gripper_position = GRIPPER_OPEN_POSITION

        else:

            gripper_position = self.gripper_target_position

        positions = (
            list(arm_positions)
            + [gripper_position]
        )

        # Avoid identical repeated trajectories.
        if self.last_sent_positions is not None:

            difference = max(

                abs(a - b)

                for a, b in zip(

                    positions,

                    self.last_sent_positions
                )
            )

            if difference < 0.0001:

                return

        trajectory = JointTrajectory()

        trajectory.joint_names = ALL_JOINTS

        point = JointTrajectoryPoint()

        point.positions = positions

        point.time_from_start.sec = int(
            TRAJECTORY_TIME
        )

        point.time_from_start.nanosec = int(

            (TRAJECTORY_TIME % 1.0)
            * 1_000_000_000
        )

        trajectory.points.append(point)

        self.trajectory_pub.publish(trajectory)

        self.last_sent_positions = list(
            positions
        )

    # ========================================================
    # MODE SWITCHING
    # ========================================================

    def switch_mode(self, mode, angle):

        self.current_mode = mode

        self.pending_waypoint = None

        self.pending_waypoint_time = None

        self.target_rotation = None

        self.target_base_angle = None

        self.orientation_reference_angle = None

        self.orientation_reference_wrist = None

        self.orientation_hold_positions = None

        self.last_update_time = time.monotonic()

        self.last_sent_positions = None

        if mode == "POSITION":

            self.initialize_position_control()

        elif mode == "ORIENTATION":

            self.initialize_orientation_control(angle)

        self.get_logger().info(
            f"Switched to {mode} mode."
        )

    # ========================================================
    # MAIN CONTROL LOOP
    # ========================================================

    def control_loop(self):

        if self.current_q is None:

            return

        if not self.command:

            return

        now = time.monotonic()

        command_age = (
            now - self.last_command_time
        )

        if command_age > COMMAND_TIMEOUT:

            self.last_update_time = now

            return

        mode = self.command.get(
            "mode",
            "POSITION"
        )

        movement = self.command.get(
            "movement",
            "STOP"
        )

        angle = self.command.get(
            "angle_deg"
        )

        # ----------------------------------------------------
        # MODE SWITCH
        # ----------------------------------------------------

        if mode != self.current_mode:

            self.switch_mode(
                mode,
                angle
            )

        # ----------------------------------------------------
        # GRIPPER
        # ----------------------------------------------------

        gripper = self.command.get(
            "gripper",
            "UNKNOWN"
        )

        if gripper in ("OPEN", "CLOSE"):

            if gripper != self.gripper_state:

                self.gripper_state = gripper

                self.update_gripper_target()

                # Preserve an outstanding Cartesian target
                # or orientation target when commanding gripper.

                if mode == "POSITION" and self.pending_waypoint is not None:

                    # Existing trajectory already contains the old
                    # gripper target. Republish the pending arm target
                    # with the new gripper target.
                    # The waypoint feedback logic remains active.

                    pass

                elif mode == "ORIENTATION" and self.orientation_hold_positions is not None:

                    q_target = list(
                        self.orientation_hold_positions
                    )

                    q_target[WRIST_INDEX] = (
                        self.orientation_reference_wrist
                    )

                    self.publish_trajectory(q_target)

                else:

                    self.publish_trajectory(
                        self.current_q
                    )

        # ----------------------------------------------------
        # POSITION MODE
        # ----------------------------------------------------

        if mode == "POSITION":

            if movement in DIRECTIONS:

                self.position_control(
                    movement
                )

        # ----------------------------------------------------
        # ORIENTATION MODE
        # ----------------------------------------------------

        elif mode == "ORIENTATION":

            self.orientation_control(
                angle
            )


# ============================================================
# MAIN
# ============================================================

def main(args=None):

    rclpy.init(args=args)

    node = CartesianController()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == "__main__":

    main()