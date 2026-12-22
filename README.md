# Bridging Human Intent and Robotic Motion
### A Vision-Based Robotic Manipulation System

A vision-based robotic manipulation system that enables intuitive control of a simulated robotic arm through real-time hand gestures captured using a laptop webcam.

By integrating **Computer Vision, ROS 2 and Gazebo Sim**, this project explores a natural human–robot interaction approach without relying on conventional physical controllers.

---

## Project Overview

The system captures hand movements through a webcam and processes them using OpenCV and MediaPipe.

Hand landmarks and finger configurations are analysed to recognise gestures and translate them into robotic movement commands. These commands are communicated through ROS 2 and used to control a simulated five-joint robotic arm equipped with a two-finger gripper in Gazebo.

The project brings together mechanical design, computer vision, robotic communication and simulation into one integrated system.

## System Architecture

The project is organised into three major functional components:

### 1. Computer Vision
- Captures real-time video through a webcam.
- Uses MediaPipe for hand landmark detection.
- Processes hand movements and finger configurations.
- Recognises movement, wrist rotation and gripper commands.
- Applies gesture stability and command filtering.

### 2. ROS 2 Communication
- Connects the computer vision system with the robotic control system.
- Publishes recognised gesture commands through ROS 2 topics.
- Processes and communicates movement instructions.

### 3. Robot Kinematics and Control
- Contains the robotic arm description and simulation components.
- Represents the five-joint robotic arm and gripper.
- Integrates the robot with Gazebo Sim.
- Provides the simulated environment for robotic manipulation.

## Technologies Used

| Technology | Application |
|---|---|
| Python | Main programming language |
| OpenCV | Image and video processing |
| MediaPipe | Hand landmark detection |
| ROS 2 Jazzy | Robot communication and integration |
| Gazebo Sim 8 | Robotic simulation |
| SolidWorks | Mechanical design |
| Ubuntu 24.04 | Development environment |

## Robotic Control Capabilities

The system is designed to interpret hand gestures for:

- Upward movement
- Downward movement
- Left movement
- Right movement
- Forward movement
- Backward movement
- Wrist rotation
- Gripper opening and closing

## Project Structure

```text
Vision_Based_Robotic_Manipulation/
│
├── arm_design/
│   ├── assembly.SLDASM
│   ├── robotic_gripper.SLDASM
│   └── Mechanical component files
│
├── robot_arm_project/
│   │
│   ├── computer_vision/
│   │   ├── Hand tracking
│   │   ├── Finger detection
│   │   ├── Gesture stability
│   │   └── Visual command processing
│   │
│   ├── ros2_communication/
│   │   └── ROS 2 communication nodes
│   │
│   ├── robot_kinematics_and_control/
│   │   └── Robot description and simulation
│   │
│   ├── project_documentation/
│   │   ├── System_Architecture.pdf
│   │   └── Implementation_and_Integration.pdf
│   │
│   └── video_demonstration/
│
└── README.md
```

## Documentation

Detailed project documentation is available in the `robot_arm_project/project_documentation/` directory.

- **System Architecture:** Explains the overall architecture, functional components and system workflow.
- **Implementation and Integration:** Describes the software implementation, file organisation, integration process and execution procedure.

## Development Environment

The project was developed using:

- Ubuntu 24.04 LTS
- ROS 2 Jazzy
- Gazebo Sim 8
- Python virtual environment
- OpenCV and MediaPipe

Refer to the Implementation and Integration document for the project setup and execution instructions.

## Project Objective

The objective is to explore a more intuitive approach to robotic manipulation by bridging human hand movements and robotic motion.

This approach has potential applications in human–robot collaboration, intuitive robotic interfaces, industrial manipulation research and assistive robotic systems.

## Future Scope

- Integration with a physical robotic arm.
- Improved gesture recognition and robustness.
- Feedback-based motion control.
- Advanced trajectory planning.
- Expansion towards real-world robotic manipulation applications.

---

**Project Focus:** Mechanical Design | Computer Vision | ROS 2 | Robotic Simulation | Human–Robot Interaction
