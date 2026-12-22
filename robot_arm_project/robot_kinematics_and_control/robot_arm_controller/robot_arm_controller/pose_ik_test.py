import numpy as np
from arm_kinematics import ArmIK


def main():
    ik = ArmIK()

    # Original joint configuration used to generate the target pose
    q_original = np.array([
        -0.14988640130888545,
        -0.7754807173392969,
        1.1010359868426787,
        0.39643959503824117,
        0.47651378881119866
    ])

    # Generate target position and orientation using forward kinematics
    target_position, target_rotation = ik.forward_pose(q_original)

    # Start IK from a configuration farther from the target
    seed = q_original + np.array([
        0.20, -0.20, 0.20, -0.20, 0.20
    ])

    success, solution, position_error, orientation_error, iterations = (
        ik.inverse_pose(
            target_position,
            target_rotation,
            seed=seed
        )
    )

    achieved_position, achieved_rotation = ik.forward_pose(solution)

    print("\n========== POSE IK TEST ==========")
    print("Success:", success)
    print("Joint solution:", solution)
    print("Position error:", position_error, "m")
    print("Orientation error:", orientation_error, "rad")
    print("Orientation error:", np.degrees(orientation_error), "degrees")
    print("Iterations:", iterations)

    print("\nTarget position:")
    print(target_position)

    print("\nAchieved position:")
    print(achieved_position)

    print("\nTarget rotation:")
    print(target_rotation)

    print("\nAchieved rotation:")
    print(achieved_rotation)


if __name__ == "__main__":
    main()
