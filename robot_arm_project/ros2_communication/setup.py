from setuptools import find_packages, setup

package_name = 'hand_gesture_robot'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bandaru',
    maintainer_email='bandaru@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': ['gesture_publisher = hand_gesture_robot.gesture_publisher:main',
        'gesture_subscriber = hand_gesture_robot.gesture_subscriber:main',
        'webcam_gesture_node = hand_gesture_robot.webcam_gesture_node:main',
        ],
    },
)
