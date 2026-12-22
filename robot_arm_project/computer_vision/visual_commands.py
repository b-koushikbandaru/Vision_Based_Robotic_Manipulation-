import time
import math
import json
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import rclpy
from std_msgs.msg import String


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_PATH = Path.home() / "robot_arm_project" / "hand_landmarker.task"
CAMERA_DEVICE = "/dev/video0"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CENTER_ZONE_WIDTH = 160
CENTER_ZONE_HEIGHT = 120

# Position detection
POSITION_THRESHOLD = 12       # Minimum movement in pixels
DEPTH_THRESHOLD = 0.10        # 10% hand-size change
MEASUREMENT_WINDOW = 0.18     # Compare measurements across this time

# Tracking stability
SMOOTHING_ALPHA = 0.30        # Lower = smoother, but slower response
STOP_DELAY_SECONDS = 0.80     # Stillness required before HOLD POSITION

# Orientation detection
ANGLE_THRESHOLD = 6.0         # Minimum angle change in degrees

# One-finger mode switch
GESTURE_HISTORY_SIZE = 7
GESTURE_MIN_MATCHES = 5
MODE_HOLD_SECONDS = 0.70

# Gripper thresholds
GRIPPER_CLOSE_THRESHOLD = 0.35
GRIPPER_OPEN_THRESHOLD = 0.65


# =========================================================
# CHECK MODEL
# =========================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"MediaPipe model not found: {MODEL_PATH}")


# =========================================================
# MEDIAPIPE
# =========================================================

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1
)

detector = mp.tasks.vision.HandLandmarker.create_from_options(options)


# =========================================================
# CAMERA
# =========================================================

camera = cv2.VideoCapture(CAMERA_DEVICE, cv2.CAP_V4L2)

camera.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not camera.isOpened():
    detector.close()
    raise RuntimeError(f"Could not open camera: {CAMERA_DEVICE}")


# =========================================================
# HAND CONNECTIONS
# =========================================================

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def pixel_point(landmark, width, height):
    x = int(landmark.x * width)
    y = int(landmark.y * height)

    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))

    return x, y


def distance(point_a, point_b):
    return math.dist(point_a, point_b)


def angle_difference(current, previous):
    """Shortest signed angle difference, including the 0/360 boundary."""
    return (current - previous + 180) % 360 - 180


def display_text(frame, text, position, scale=0.7,
                 color=(255, 255, 255)):
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA
    )


def classify_one_finger(landmarks):
    """
    Recognize ONE_FINGER when the index finger is raised
    and the middle, ring and little fingers are down.

    Thumb position is ignored.
    """
    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y
    ring_up = landmarks[16].y < landmarks[14].y
    little_up = landmarks[20].y < landmarks[18].y

    return (
        index_up
        and not middle_up
        and not ring_up
        and not little_up
    )


# =========================================================
# STATE
# =========================================================

control_mode = "POSITION"

# Filtered tracking values
smoothed_palm = None
smoothed_hand_size = None

# Time-window measurements
measurement_history = deque()

# Movement/stop detection
last_motion_time = time.monotonic()
movement_command = "WAITING FOR HAND"

# Orientation reference
previous_angle = None

# Stable one-finger recognition
gesture_history = deque(maxlen=GESTURE_HISTORY_SIZE)
one_finger_start = None
one_finger_latched = False

# Gripper state
gripper_command = "UNKNOWN"

# Timestamp for MediaPipe VIDEO mode
previous_timestamp = 0
current_angle = None

# ROS 2 publisher
rclpy.init()
ros_node = rclpy.create_node("visual_hand_command_publisher")
ros_publisher = ros_node.create_publisher(
    String,
    "/robot_commands",
    10
)


# =========================================================
# MAIN LOOP
# =========================================================

try:
    while True:

        success, frame = camera.read()

        if not success:
            movement_command = "CAMERA ERROR"
            print("Could not read camera frame.")
            break

        # Mirror image for natural hand movement.
        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]
        now = time.monotonic()

        # Screen center
        screen_center = (width // 2, height // 2)

        cv2.drawMarker(
            frame,
            screen_center,
            (255, 255, 0),
            cv2.MARKER_CROSS,
            20,
            2
        )

        # Center zone
        zx1 = (width - CENTER_ZONE_WIDTH) // 2
        zy1 = (height - CENTER_ZONE_HEIGHT) // 2
        zx2 = zx1 + CENTER_ZONE_WIDTH
        zy2 = zy1 + CENTER_ZONE_HEIGHT

        cv2.rectangle(
            frame,
            (zx1, zy1),
            (zx2, zy2),
            (255, 150, 0),
            2
        )

        # Prepare MediaPipe image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = time.monotonic_ns() // 1_000_000

        if timestamp <= previous_timestamp:
            timestamp = previous_timestamp + 1

        previous_timestamp = timestamp

        result = detector.detect_for_video(mp_image, timestamp)

        # -------------------------------------------------
        # HAND DETECTED
        # -------------------------------------------------

        if result.hand_landmarks:

            landmarks = result.hand_landmarks[0]

            points = [
                pixel_point(lm, width, height)
                for lm in landmarks
            ]

            # Draw hand skeleton
            for start, end in CONNECTIONS:
                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (0, 200, 0),
                    2
                )

            for point in points:
                cv2.circle(frame, point, 4, (0, 255, 0), -1)

            # Bounding box
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]

            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 255),
                2
            )

            raw_hand_size = max(x2 - x1, 1)

            # Palm center
            palm_ids = [0, 5, 9, 13, 17]

            raw_palm_x = sum(points[i][0] for i in palm_ids) / 5
            raw_palm_y = sum(points[i][1] for i in palm_ids) / 5

            # Smooth position and size using an exponential filter.
            if smoothed_palm is None:
                smoothed_palm = [raw_palm_x, raw_palm_y]
                smoothed_hand_size = float(raw_hand_size)

            else:
                alpha = SMOOTHING_ALPHA

                smoothed_palm[0] = (
                    alpha * raw_palm_x
                    + (1 - alpha) * smoothed_palm[0]
                )

                smoothed_palm[1] = (
                    alpha * raw_palm_y
                    + (1 - alpha) * smoothed_palm[1]
                )

                smoothed_hand_size = (
                    alpha * raw_hand_size
                    + (1 - alpha) * smoothed_hand_size
                )

            palm_x = int(smoothed_palm[0])
            palm_y = int(smoothed_palm[1])
            palm = (palm_x, palm_y)

            cv2.circle(frame, palm, 8, (255, 0, 255), -1)

            # Hand direction pointer
            wrist = points[0]
            middle_base = points[9]

            cv2.arrowedLine(
                frame,
                wrist,
                middle_base,
                (255, 0, 255),
                3,
                tipLength=0.2
            )

            current_angle = math.degrees(
                math.atan2(
                    -(middle_base[1] - wrist[1]),
                    middle_base[0] - wrist[0]
                )
            ) % 360

            # Normalized thumb-index distance for gripper estimate
            fingertip_distance = distance(points[4], points[8])
            palm_width = max(distance(points[5], points[17]), 1)
            normalized_distance = fingertip_distance / palm_width

            if normalized_distance < GRIPPER_CLOSE_THRESHOLD:
                gripper_command = "CLOSE"

            elif normalized_distance > GRIPPER_OPEN_THRESHOLD:
                gripper_command = "OPEN"


            # -------------------------------------------------
            # ONE-FINGER MODE SWITCH
            # -------------------------------------------------

            one_finger_now = classify_one_finger(landmarks)
            gesture_history.append(one_finger_now)

            stable_one_finger = (
                one_finger_now
                and sum(gesture_history) >= GESTURE_MIN_MATCHES
            )

            if stable_one_finger:

                if one_finger_start is None:
                    one_finger_start = now

                elif (
                    not one_finger_latched
                    and now - one_finger_start >= MODE_HOLD_SECONDS
                ):
                    if control_mode == "POSITION":
                        # Switch to orientation mode and establish
                        # the starting angle from the current hand pose.
                        control_mode = "ORIENTATION"
                        movement_command = "POSITION LOCKED"
                        previous_angle = current_angle

                    else:
                        # Switch back to position mode.
                        control_mode = "POSITION"
                        movement_command = "POSITION MODE ACTIVE"

                        # Rebase position tracking to avoid a sudden jump.
                        measurement_history.clear()
                        measurement_history.append(
                            (
                                now,
                                palm_x,
                                palm_y,
                                smoothed_hand_size
                            )
                        )
                        previous_angle = None

                    one_finger_latched = True
                    last_motion_time = now

            else:
                one_finger_start = None

                # Require the gesture to be released/stable history cleared
                # before allowing another mode switch.
                if sum(gesture_history) < GESTURE_MIN_MATCHES:
                    one_finger_latched = False

            # -------------------------------------------------
            # POSITION MODE
            # -------------------------------------------------

            current_sample = (
                now,
                palm_x,
                palm_y,
                smoothed_hand_size
            )

            movement_detected = False

            if control_mode == "POSITION":

                measurement_history.append(current_sample)

                # Keep enough history for the measurement window.
                while (
                    measurement_history
                    and now - measurement_history[0][0]
                    > MEASUREMENT_WINDOW + 0.10
                ):
                    measurement_history.popleft()

                # Compare current filtered measurement with an older one.
                old_sample = None

                for sample in measurement_history:
                    if now - sample[0] >= MEASUREMENT_WINDOW:
                        old_sample = sample
                        break

                # Don't interpret the mode-switch gesture as movement.
                if stable_one_finger:
                    movement_command = "MODE SWITCH GESTURE"

                elif old_sample is not None:

                    old_time, old_x, old_y, old_size = old_sample

                    dx = palm_x - old_x
                    dy = palm_y - old_y

                    size_change = (
                        smoothed_hand_size - old_size
                    ) / max(old_size, 1)

                    # Normalize the movement measurements against
                    # their thresholds, so unlike units are comparable.
                    candidates = []

                    if abs(dx) >= POSITION_THRESHOLD:
                        candidates.append(
                            (
                                abs(dx) / POSITION_THRESHOLD,
                                "RIGHT" if dx > 0 else "LEFT"
                            )
                        )

                    if abs(dy) >= POSITION_THRESHOLD:
                        candidates.append(
                            (
                                abs(dy) / POSITION_THRESHOLD,
                                "DOWN" if dy > 0 else "UP"
                            )
                        )

                    if size_change >= DEPTH_THRESHOLD:
                        candidates.append(
                            (
                                abs(size_change) / DEPTH_THRESHOLD,
                                "FORWARD"
                            )
                        )

                    elif size_change <= -DEPTH_THRESHOLD:
                        candidates.append(
                            (
                                abs(size_change) / DEPTH_THRESHOLD,
                                "BACKWARD"
                            )
                        )

                    if candidates:
                        candidates.sort(reverse=True)
                        direction = candidates[0][1]

                        movement_command = f"MOVING {direction}"
                        last_motion_time = now
                        movement_detected = True

                # Only declare HOLD POSITION after a period without
                # a significant detected movement.
                if (
                    not movement_detected
                    and not stable_one_finger
                    and now - last_motion_time >= STOP_DELAY_SECONDS
                ):
                    movement_command = "HOLD POSITION"

            # -------------------------------------------------
            # ORIENTATION MODE
            # -------------------------------------------------

            else:

                if previous_angle is None:
                    previous_angle = current_angle

                angle_change = angle_difference(
                    current_angle,
                    previous_angle
                )

                # Ignore small angle fluctuations.
                if abs(angle_change) >= ANGLE_THRESHOLD:
                    if angle_change < 0:
                        movement_command = "ROTATING CLOCKWISE"
                    else:
                        movement_command = "ROTATING COUNTERCLOCKWISE"

                    last_motion_time = now

                elif now - last_motion_time >= STOP_DELAY_SECONDS:
                    movement_command = "HOLD ORIENTATION"

                previous_angle = current_angle

            # -------------------------------------------------
            # DISPLAY COMMANDS ONLY
            # -------------------------------------------------

            display_text(
                frame,
                "HAND CONTROL",
                (15, 30),
                0.8
            )

            display_text(
                frame,
                movement_command,
                (15, 75),
                0.75,
                (0, 255, 255)
            )

            display_text(
                frame,
                f"MODE: {control_mode}",
                (15, 115),
                0.65
            )

            display_text(
                frame,
                f"GRIPPER: {gripper_command}",
                (15, 155),
                0.65
            )

            # Display the current 2D hand orientation angle.
            display_text(
                frame,
                f"ANGLE: {current_angle:.1f} deg",
                (width - 230, 115),
                0.65,
                (0, 255, 255)
            )

            # Show mode-switch progress without numerical measurements.
            if stable_one_finger and not one_finger_latched:
                display_text(
                    frame,
                    "HOLD ONE FINGER TO SWITCH MODE",
                    (15, 195),
                    0.55,
                    (255, 180, 0)
                )

            in_center = (
                zx1 <= palm_x <= zx2
                and zy1 <= palm_y <= zy2
            )

            if in_center:
                display_text(
                    frame,
                    "CENTER ZONE",
                    (15, 230),
                    0.55,
                    (255, 180, 0)
                )

        # -------------------------------------------------
        # NO HAND DETECTED
        # -------------------------------------------------

        else:

            movement_command = "NO HAND DETECTED"
            gripper_command = "UNKNOWN"
            current_angle = None

            # Reset measurements so the next hand detection doesn't
            # create a false movement command from stale coordinates.
            smoothed_palm = None
            smoothed_hand_size = None
            measurement_history.clear()

            gesture_history.clear()
            one_finger_start = None
            one_finger_latched = False

            previous_angle = None

            display_text(
                frame,
                movement_command,
                (15, 45),
                0.8
            )

            display_text(
                frame,
                "Show one hand to the camera",
                (15, 85),
                0.6
            )

        # Publish the current controller state to ROS 2.
        command_data = {
            "movement": movement_command,
            "mode": control_mode,
            "angle_deg": (
                round(current_angle, 1)
                if current_angle is not None
                else None
            ),
            "gripper": gripper_command
        }

        message = String()
        message.data = json.dumps(command_data)
        ros_publisher.publish(message)
        rclpy.spin_once(ros_node, timeout_sec=0.0)

        display_text(
            frame,
            "Q: QUIT",
            (width - 120, height - 15),
            0.5
        )

        cv2.imshow("Robot Arm - Hand Commands", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    detector.close()
    cv2.destroyAllWindows()
    ros_node.destroy_node()
    rclpy.shutdown()
    print("Hand command display stopped.")
