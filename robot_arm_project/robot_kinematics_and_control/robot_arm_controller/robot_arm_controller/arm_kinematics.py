import os
import xml.etree.ElementTree as ET

import numpy as np
import PyKDL

from PyKDL import (
    Chain,
    ChainJntToJacSolver,
    ChainFkSolverPos_recursive,
    Frame,
    Joint,
    Rotation,
    Segment,
    Vector,
)


URDF_PATH = os.path.expanduser(
    "~/ros2_ws/src/robot_arm_gazebo/urdf/robot_arm.urdf"
)

ROOT_LINK = "world"
TIP_LINK = "tcp"

ARM_JOINTS = [
    "rotating_base_joint",
    "shoulder_joint",
    "arm2_joint",
    "wrist_joint",
    "gripper_base_joint",
]

BASE_JOINT_INDEX = 0

# Below this horizontal radius (metres) the TCP is too close to the
# base axis for a base rotation to produce useful sideways motion.
MIN_LATERAL_RADIUS = 0.03


def vector_from_xml(text, default=(0.0, 0.0, 0.0)):
    if text is None:
        return np.array(default, dtype=float)

    return np.array(
        [float(value) for value in text.split()],
        dtype=float
    )


def rotation_from_rpy(rpy):
    return Rotation.RPY(
        float(rpy[0]),
        float(rpy[1]),
        float(rpy[2])
    )


def axis_rotation_matrix(axis, angle):
    """Rodrigues rotation matrix about a world-frame axis."""

    axis = np.asarray(axis, dtype=float)
    length = np.linalg.norm(axis)

    if length < 1e-12:
        return np.eye(3)

    axis = axis / length

    skew = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])

    return (
        np.eye(3)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )


def damped_pinv(matrix, damping):
    """Damped least-squares pseudo-inverse (wide matrices)."""

    rows = matrix.shape[0]

    return matrix.T @ np.linalg.inv(
        matrix @ matrix.T
        + damping ** 2 * np.eye(rows)
    )


def build_chain(urdf_path, root_link, tip_link):

    tree = ET.parse(urdf_path)
    robot = tree.getroot()

    joints = {}

    for joint_element in robot.findall("joint"):

        parent = joint_element.find("parent").get("link")
        child = joint_element.find("child").get("link")

        joints[child] = {
            "element": joint_element,
            "parent": parent,
            "child": child,
        }

    # Build the path from root to tip.
    path = []
    current_link = tip_link

    while current_link != root_link:

        if current_link not in joints:
            raise RuntimeError(
                f"Cannot find a joint connecting {current_link} "
                f"to {root_link}"
            )

        joint_data = joints[current_link]
        path.append(joint_data)

        current_link = joint_data["parent"]

    path.reverse()

    chain = Chain()
    limits = {}
    movable_names = []

    for joint_data in path:

        element = joint_data["element"]

        name = element.get("name")
        joint_type = element.get("type")

        # Read URDF joint origin.
        origin = element.find("origin")

        if origin is not None:
            xyz = vector_from_xml(origin.get("xyz"))
            rpy = vector_from_xml(origin.get("rpy"))
        else:
            xyz = np.zeros(3)
            rpy = np.zeros(3)

        origin_rotation = rotation_from_rpy(rpy)

        joint_origin = Vector(
            float(xyz[0]),
            float(xyz[1]),
            float(xyz[2])
        )

        # Read joint axis in the joint frame.
        axis_element = element.find("axis")

        if axis_element is not None:
            axis_local = vector_from_xml(
                axis_element.get("xyz"),
                (1.0, 0.0, 0.0)
            )
        else:
            axis_local = np.array([1.0, 0.0, 0.0])

        axis_length = np.linalg.norm(axis_local)

        if axis_length < 1e-12:
            raise RuntimeError(
                f"Joint {name} has an invalid zero-length axis"
            )

        axis_local = axis_local / axis_length

        # Convert the axis from joint coordinates
        # into the parent-link coordinates.
        axis_parent = origin_rotation * Vector(
            float(axis_local[0]),
            float(axis_local[1]),
            float(axis_local[2])
        )

        child_link = joint_data["child"]

        if joint_type in ("revolute", "continuous"):

            joint = Joint(
                name,
                joint_origin,
                axis_parent,
                Joint.RotAxis
            )

            tip_frame = Frame(
                origin_rotation,
                joint_origin
            )

            movable_names.append(name)

        elif joint_type == "prismatic":

            joint = Joint(
                name,
                joint_origin,
                axis_parent,
                Joint.TransAxis
            )

            tip_frame = Frame(
                origin_rotation,
                joint_origin
            )

            movable_names.append(name)

        elif joint_type == "fixed":

            joint = Joint(name, Joint.Fixed)

            tip_frame = Frame(
                origin_rotation,
                joint_origin
            )

        else:
            raise RuntimeError(
                f"Unsupported joint type: {joint_type}"
            )

        chain.addSegment(
            Segment(child_link, joint, tip_frame)
        )

        # Read joint limits.
        if joint_type in ("revolute", "prismatic"):

            limit_element = element.find("limit")

            if limit_element is not None:

                lower = float(
                    limit_element.get(
                        "lower",
                        "-3.141592653589793"
                    )
                )

                upper = float(
                    limit_element.get(
                        "upper",
                        "3.141592653589793"
                    )
                )

            else:
                lower = -np.pi
                upper = np.pi

            limits[name] = (lower, upper)

        elif joint_type == "continuous":

            limits[name] = (-np.pi, np.pi)

    return chain, limits, movable_names


class ArmIK:

    def __init__(self):

        if not os.path.exists(URDF_PATH):
            raise FileNotFoundError(
                f"URDF file not found: {URDF_PATH}"
            )

        self.chain, self.limits, self.chain_joint_names = build_chain(
            URDF_PATH,
            ROOT_LINK,
            TIP_LINK
        )

        self.fk_solver = ChainFkSolverPos_recursive(
            self.chain
        )

        self.jac_solver = ChainJntToJacSolver(
            self.chain
        )

        self.joint_count = self.chain.getNrOfJoints()

        if self.joint_count != len(ARM_JOINTS):
            raise RuntimeError(
                f"Expected {len(ARM_JOINTS)} arm joints, "
                f"but URDF chain contains {self.joint_count}"
            )

        if set(self.chain_joint_names) != set(ARM_JOINTS):
            raise RuntimeError(
                "URDF chain joints do not match ARM_JOINTS: "
                f"{self.chain_joint_names}"
            )

        # Map the KDL chain order onto the ARM_JOINTS order, so that
        # q, the Jacobian columns and the joint limits always use the
        # same joint ordering as the controller.
        self.chain_to_arm = [
            ARM_JOINTS.index(name)
            for name in self.chain_joint_names
        ]

        self.lower = np.array([
            self.limits[name][0]
            for name in ARM_JOINTS
        ])

        self.upper = np.array([
            self.limits[name][1]
            for name in ARM_JOINTS
        ])

        # +1.0 / -1.0: sign of base rotation that moves the TCP to
        # the operator's RIGHT. Determined once from the geometry.
        self._right_sign = None

    def _joint_array(self, q):

        q = np.asarray(q, dtype=float)

        if q.shape != (self.joint_count,):
            raise ValueError(
                f"Expected {self.joint_count} joint values"
            )

        result = PyKDL.JntArray(self.joint_count)

        for chain_index in range(self.joint_count):
            result[chain_index] = float(
                q[self.chain_to_arm[chain_index]]
            )

        return result

    def _frame(self, q):

        frame = Frame()

        result = self.fk_solver.JntToCart(
            self._joint_array(q),
            frame
        )

        if result < 0:
            raise RuntimeError(
                "Forward kinematics failed"
            )

        return frame

    def forward_pose(self, q):

        frame = self._frame(q)

        position = np.array([
            frame.p.x(),
            frame.p.y(),
            frame.p.z()
        ])

        rotation = np.array([
            [
                frame.M[0, 0],
                frame.M[0, 1],
                frame.M[0, 2]
            ],
            [
                frame.M[1, 0],
                frame.M[1, 1],
                frame.M[1, 2]
            ],
            [
                frame.M[2, 0],
                frame.M[2, 1],
                frame.M[2, 2]
            ]
        ])

        return position, rotation

    def forward(self, q):

        position, _ = self.forward_pose(q)

        return position

    def _jacobian_matrix(self, q):

        jacobian = PyKDL.Jacobian(
            self.joint_count
        )

        result = self.jac_solver.JntToJac(
            self._joint_array(q),
            jacobian
        )

        if result < 0:
            raise RuntimeError(
                "Jacobian calculation failed"
            )

        # Columns are placed in ARM_JOINTS order.
        matrix = np.zeros(
            (6, self.joint_count)
        )

        for row in range(6):
            for chain_index in range(self.joint_count):
                matrix[row, self.chain_to_arm[chain_index]] = (
                    jacobian[row, chain_index]
                )

        return matrix

    def _orientation_error(
        self,
        target_rotation,
        current_rotation
    ):

        error_matrix = (
            target_rotation @ current_rotation.T
        )

        rotation = Rotation(
            error_matrix[0, 0],
            error_matrix[0, 1],
            error_matrix[0, 2],
            error_matrix[1, 0],
            error_matrix[1, 1],
            error_matrix[1, 2],
            error_matrix[2, 0],
            error_matrix[2, 1],
            error_matrix[2, 2]
        )

        angle, axis = rotation.GetRotAngle()

        return np.array([
            axis.x() * angle,
            axis.y() * angle,
            axis.z() * angle
        ])

    # ========================================================
    # LATERAL (RIGHT / LEFT) SUPPORT
    # ========================================================

    def _determine_right_sign(self, q):
        """
        Decide which direction of base rotation moves the TCP to the
        operator's RIGHT (world +X when the arm points along +Y).
        Uses the real base-joint Jacobian column, so the result does
        not depend on guessing the URDF axis direction.
        """

        jacobian = self._jacobian_matrix(q)

        tangent = jacobian[:3, BASE_JOINT_INDEX]
        axis = jacobian[3:, BASE_JOINT_INDEX]

        radius = np.linalg.norm(tangent)

        if radius < 1e-6:
            return None

        # Normal case: the TCP sweeps mostly along world X.
        if abs(tangent[0]) >= 0.3 * radius:
            return 1.0 if tangent[0] > 0.0 else -1.0

        # Arm is not pointing along world Y: use arm-relative right.
        radial = np.cross(tangent, axis)
        radial_length = np.linalg.norm(radial)

        if radial_length < 1e-6:
            return None

        radial = radial / radial_length

        right = np.cross(
            radial,
            np.array([0.0, 0.0, 1.0])
        )

        return 1.0 if np.dot(tangent, right) > 0.0 else -1.0

    def lateral_step(self, q, distance, side):
        """
        Sideways Cartesian step performed as an arc about the base
        axis (base joint primary mover).

        side: +1.0 for RIGHT, -1.0 for LEFT.

        Returns (status, target_position, seed_q):
            "OK"        - target and IK seed are valid
            "AT_LIMIT"  - base joint cannot rotate further that way
            "NEAR_AXIS" - TCP too close to base axis; use the generic
                          Cartesian step instead
        """

        q = np.asarray(q, dtype=float)

        tangent = self._jacobian_matrix(q)[:3, BASE_JOINT_INDEX]
        radius = np.linalg.norm(tangent)

        if radius < MIN_LATERAL_RADIUS:
            return "NEAR_AXIS", None, None

        if self._right_sign is None:

            self._right_sign = self._determine_right_sign(q)

            if self._right_sign is None:
                return "NEAR_AXIS", None, None

        delta = side * self._right_sign * distance / radius

        q_seed = np.array(q, dtype=float)

        q_seed[BASE_JOINT_INDEX] = np.clip(
            q_seed[BASE_JOINT_INDEX] + delta,
            self.lower[BASE_JOINT_INDEX],
            self.upper[BASE_JOINT_INDEX]
        )

        if abs(q_seed[BASE_JOINT_INDEX] - q[BASE_JOINT_INDEX]) < 1e-6:
            return "AT_LIMIT", None, None

        return "OK", self.forward(q_seed), q_seed

    # ========================================================
    # INVERSE KINEMATICS
    # ========================================================

    def inverse_position(
        self,
        target_position,
        seed,
        max_iterations=300,
        tolerance=0.001
    ):

        target_position = np.asarray(
            target_position,
            dtype=float
        )

        q = np.clip(
            np.asarray(seed, dtype=float),
            self.lower,
            self.upper
        )

        damping = 0.03

        for iteration in range(max_iterations):

            current_position = self.forward(q)

            error = (
                target_position - current_position
            )

            distance = np.linalg.norm(error)

            if distance < tolerance:
                return True, q, distance, iteration

            jacobian = self._jacobian_matrix(q)[:3, :]

            dq = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T
                + damping ** 2 * np.eye(3),
                error
            )

            dq = np.clip(
                dq,
                -0.04,
                0.04
            )

            q = np.clip(
                q + dq,
                self.lower,
                self.upper
            )

        final_error = np.linalg.norm(
            target_position - self.forward(q)
        )

        return (
            final_error < tolerance,
            q,
            final_error,
            max_iterations
        )

    def inverse_pose(
        self,
        target_position,
        target_rotation,
        seed,
        max_iterations=300,
        position_tolerance=0.001,
        orientation_weight=0.5,
        reference_base_angle=None
    ):
        """
        Position-priority IK with a secondary orientation task.

        If reference_base_angle is given, target_rotation is the tool
        orientation at that base angle, and the orientation target is
        rotated about the base axis together with the base joint. A
        base rotation (needed for sideways motion) therefore never
        conflicts with the orientation task.
        """

        target_position = np.asarray(
            target_position,
            dtype=float
        )

        target_rotation = np.asarray(
            target_rotation,
            dtype=float
        )

        q = np.clip(
            np.asarray(seed, dtype=float),
            self.lower,
            self.upper
        )

        position_damping = 0.02
        orientation_damping = 0.05
        orientation_gain = 0.2
        orientation_tolerance = np.radians(1.0)

        best_orientation = np.inf
        stagnant_count = 0

        for iteration in range(max_iterations):

            current_position, current_rotation = (
                self.forward_pose(q)
            )

            jacobian = self._jacobian_matrix(q)

            if reference_base_angle is None:

                desired_rotation = target_rotation

            else:

                base_axis = jacobian[3:, BASE_JOINT_INDEX]

                desired_rotation = (
                    axis_rotation_matrix(
                        base_axis,
                        q[BASE_JOINT_INDEX] - reference_base_angle
                    )
                    @ target_rotation
                )

            position_error = (
                target_position - current_position
            )

            orientation_error = self._orientation_error(
                desired_rotation,
                current_rotation
            )

            position_distance = np.linalg.norm(
                position_error
            )

            orientation_distance = np.linalg.norm(
                orientation_error
            )

            # Stop when both tasks meet their tolerances.
            if (
                position_distance < position_tolerance
                and orientation_distance < orientation_tolerance
            ):
                return (
                    True,
                    q,
                    position_distance,
                    orientation_distance,
                    iteration
                )

            # Position reached but orientation cannot improve
            # any further: accept the position solution.
            if position_distance < position_tolerance:

                if orientation_distance < best_orientation - 1e-4:
                    best_orientation = orientation_distance
                    stagnant_count = 0
                else:
                    stagnant_count += 1

                if stagnant_count >= 5:
                    return (
                        True,
                        q,
                        position_distance,
                        orientation_distance,
                        iteration
                    )

            else:

                stagnant_count = 0

            jp = jacobian[:3, :]
            jr = jacobian[3:, :]

            # Primary task: reach the requested position.
            jp_pinv = damped_pinv(jp, position_damping)

            dq_position = (
                jp_pinv @ position_error
            )

            # Project secondary motion into the
            # position task's null space.
            null_space = (
                np.eye(self.joint_count)
                - jp_pinv @ jp
            )

            # Secondary task: improve orientation
            # without intentionally disturbing position.
            projected_jr = jr @ null_space

            projected_jr_pinv = damped_pinv(
                projected_jr,
                orientation_damping
            )

            dq_orientation = (
                null_space
                @ projected_jr_pinv
                @ orientation_error
            )

            dq = (
                dq_position
                + orientation_gain
                * orientation_weight
                * dq_orientation
            )

            dq = np.clip(
                dq,
                -0.04,
                0.04
            )

            q = np.clip(
                q + dq,
                self.lower,
                self.upper
            )

        # Calculate final errors after the iteration limit.
        current_position, current_rotation = (
            self.forward_pose(q)
        )

        if reference_base_angle is None:

            desired_rotation = target_rotation

        else:

            base_axis = self._jacobian_matrix(q)[
                3:, BASE_JOINT_INDEX
            ]

            desired_rotation = (
                axis_rotation_matrix(
                    base_axis,
                    q[BASE_JOINT_INDEX] - reference_base_angle
                )
                @ target_rotation
            )

        final_position_error = np.linalg.norm(
            target_position - current_position
        )

        final_orientation_error = np.linalg.norm(
            self._orientation_error(
                desired_rotation,
                current_rotation
            )
        )

        return (
            final_position_error < position_tolerance,
            q,
            final_position_error,
            final_orientation_error,
            max_iterations
        )