import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    TimerAction,
    SetEnvironmentVariable
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    package_name = 'robot_arm_gazebo'

    package_share = get_package_share_directory(package_name)
    # Make the installed robot meshes discoverable by Gazebo
    gazebo_resource_path = os.path.dirname(package_share)

    existing_resource_path = os.environ.get(
        'GZ_SIM_RESOURCE_PATH', ''
    )

    if existing_resource_path:
        gazebo_resource_path += ':' + existing_resource_path

    set_gazebo_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=gazebo_resource_path
    )
    urdf_path = os.path.join(
        package_share,
        'urdf',
        'robot_arm.urdf'
    )

    controllers_path = os.path.join(
        package_share,
        'config',
        'ros2_controllers.yaml'
    )

    world_path = os.path.join(
        package_share,
        'worlds',
        'robot_arm_world.sdf'
    )

    # Read URDF
    with open(urdf_path, 'r') as file:
        robot_description = file.read()

    # Resolve package path in Gazebo plugin configuration
    robot_description = robot_description.replace(
        '$(find robot_arm_gazebo)',
        package_share
    )

    # Start Gazebo
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('ros_gz_sim'),
                'launch',
                'gz_sim.launch.py'
            ])
        ),
        launch_arguments={
            'gz_args': f'-r -v 3 {world_path}'
        }.items()
    )

    # Publish robot description and TF
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True
        }],
        output='screen'
    )

    # Spawn robot in Gazebo
    spawn_robot = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='ros_gz_sim',
                executable='create',
                arguments=[
                    '-topic', 'robot_description',
                    '-name', 'robotarm',
                    '-z', '-0.004308'
                ],
                output='screen'
            )
        ]
    )

    return LaunchDescription([
        set_gazebo_resource_path,
        gazebo,
        robot_state_publisher,
        spawn_robot
    ])
