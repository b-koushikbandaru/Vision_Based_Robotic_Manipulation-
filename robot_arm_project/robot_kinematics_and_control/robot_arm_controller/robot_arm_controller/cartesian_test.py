import json
import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .arm_kinematics import ArmIK, ARM_JOINTS


ALL_JOINTS = ARM_JOINTS + ["left_gear_joint"]


class CartesianTest(Node):
    def __init__(self):
        super().__init__("cartesian_test")

        self.ik = ArmIK()
        self.positions = {}

        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self.joint_callback, 10
        )

        self.target_sub = self.create_subscription(
            String, "/cartesian_test", self.target_callback, 10
        )

        self.publisher = self.create_publisher(
            JointTrajectory,
            "/joint_trajectory_controller/joint_trajectory",
            10,
        )

        self.get_logger().info("Cartesian test node ready.")
        self.get_logger().info(
            "Waiting for a one-shot XYZ displacement command."
        )

    def joint_callback(self, msg):
        for name, value in zip(msg.name, msg.position):
            self.positions[name] = value

    def target_callback(self, msg):
        try:
            data = json.loads(msg.data)
            delta = np.array([
                float(data["dx"]),
                float(data["dy"]),
                float(data["dz"]),
            ])
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            self.get_logger().error(
                'Expected JSON: {"dx":0.005,"dy":0.0,"dz":0.0}'
            )
            return

        if np.linalg.norm(delta) > 0.005:
            self.get_logger().error(
                "Safety limit: each test displacement must be 5 mm or less."
            )
            return

        if not all(name in self.positions for name in ALL_JOINTS):
            self.get_logger().error("Waiting for all six joint positions.")
            return

        q = np.array([self.positions[name] for name in ARM_JOINTS])
        gripper = self.positions["left_gear_joint"]

        current_tcp = self.ik.forward(q)
        target_tcp = current_tcp + delta

        success, solution, error, iterations = self.ik.inverse_position(
            target_tcp, seed=q
        )

        if not success or error > 0.001:
            self.get_logger().error(
                f"IK rejected target. Position error: {error:.6f} m"
            )
            return

        trajectory = JointTrajectory()
        trajectory.joint_names = ALL_JOINTS

        point = JointTrajectoryPoint()
        point.positions = [float(x) for x in solution] + [float(gripper)]
        point.time_from_start.sec = 2
        trajectory.points.append(point)

        self.publisher.publish(trajectory)

        self.get_logger().info(
            f"Current TCP: {np.round(current_tcp, 5).tolist()}"
        )
        self.get_logger().info(
            f"Target TCP:  {np.round(target_tcp, 5).tolist()}"
        )
        self.get_logger().info(
            f"Trajectory sent. IK error: {error:.6f} m; "
            f"iterations: {iterations}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = CartesianTest()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
