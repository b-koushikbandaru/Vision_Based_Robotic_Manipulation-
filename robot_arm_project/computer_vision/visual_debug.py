import time
import math

import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path


# ---------------- CONFIGURATION ----------------

CAMERA_DEVICE = "/dev/video0"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Center box used for future position/orientation mode switching
CENTER_ZONE_WIDTH = 160
CENTER_ZONE_HEIGHT = 120

MODEL_PATH = Path.home() / "robot_arm_project" / "hand_landmarker.task"


# ---------------- CHECK MODEL ----------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")


# ---------------- MEDIAPIPE SETUP ----------------

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1
)

detector = mp.tasks.vision.HandLandmarker.create_from_options(options)


# ---------------- CAMERA SETUP ----------------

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


# ---------------- HAND CONNECTIONS ----------------

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def pixel_point(landmark, width, height):
    """Convert normalized MediaPipe coordinates into image pixels."""
    x = int(landmark.x * width)
    y = int(landmark.y * height)

    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))

    return x, y


def draw_text(image, text, position, scale=0.55):
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )


# ---------------- MAIN LOOP ----------------

previous_timestamp = 0

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read camera frame.")
            break

        # Mirror the image so movement feels natural.
        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]
        frame_center = (width // 2, height // 2)

        # Draw screen center.
        cv2.drawMarker(
            frame,
            frame_center,
            (255, 255, 0),
            cv2.MARKER_CROSS,
            20,
            2
        )

        # Draw center zone.
        zone_x1 = (width - CENTER_ZONE_WIDTH) // 2
        zone_y1 = (height - CENTER_ZONE_HEIGHT) // 2
        zone_x2 = zone_x1 + CENTER_ZONE_WIDTH
        zone_y2 = zone_y1 + CENTER_ZONE_HEIGHT

        cv2.rectangle(
            frame,
            (zone_x1, zone_y1),
            (zone_x2, zone_y2),
            (255, 150, 0),
            2
        )

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = time.monotonic_ns() // 1_000_000

        # VIDEO mode requires increasing timestamps.
        if timestamp <= previous_timestamp:
            timestamp = previous_timestamp + 1

        previous_timestamp = timestamp

        result = detector.detect_for_video(mp_image, timestamp)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]

            points = [
                pixel_point(lm, width, height)
                for lm in landmarks
            ]

            # Draw the hand skeleton and landmark points.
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

            # Bounding box around all hand landmarks.
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]

            box_x1 = min(xs)
            box_y1 = min(ys)
            box_x2 = max(xs)
            box_y2 = max(ys)

            cv2.rectangle(
                frame,
                (box_x1, box_y1),
                (box_x2, box_y2),
                (0, 255, 255),
                2
            )

            box_width = box_x2 - box_x1
            box_height = box_y2 - box_y1

            # Approximate palm center using wrist and palm-base landmarks.
            palm_ids = [0, 5, 9, 13, 17]

            palm_x = int(
                sum(points[i][0] for i in palm_ids) / len(palm_ids)
            )
            palm_y = int(
                sum(points[i][1] for i in palm_ids) / len(palm_ids)
            )

            palm_center = (palm_x, palm_y)

            cv2.circle(
                frame,
                palm_center,
                8,
                (255, 0, 255),
                -1
            )

            # Draw a pointer from wrist to middle-finger base.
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

            # Image-plane angle: 0° right, 90° up,
            # 180° left, 270° down.
            dx_pointer = middle_base[0] - wrist[0]
            dy_pointer = middle_base[1] - wrist[1]

            angle = math.degrees(
                math.atan2(-dy_pointer, dx_pointer)
            ) % 360

            # Palm position relative to the center of the screen.
            dx = palm_x - frame_center[0]
            dy = frame_center[1] - palm_y

            center_distance = math.sqrt(dx * dx + dy * dy)

            # Thumb-tip to index-tip distance.
            thumb_tip = points[4]
            index_tip = points[8]

            fingertip_distance = math.dist(thumb_tip, index_tip)

            # Normalize distance using palm width to reduce
            # sensitivity to hand size.
            palm_width = max(math.dist(points[5], points[17]), 1.0)
            normalized_distance = fingertip_distance / palm_width

            if normalized_distance < 0.35:
                gripper_status = "CLOSE"
            elif normalized_distance > 0.65:
                gripper_status = "OPEN"
            else:
                gripper_status = "MID"

            # Is palm center inside the center zone?
            in_center_zone = (
                zone_x1 <= palm_x <= zone_x2
                and zone_y1 <= palm_y <= zone_y2
            )

            zone_status = "INSIDE" if in_center_zone else "OUTSIDE"

            # Measurement display.
            draw_text(frame, "HAND TRACKING DEBUG", (15, 25), 0.65)
            draw_text(frame, f"Palm X: {palm_x}px", (15, 55))
            draw_text(frame, f"Palm Y: {palm_y}px", (15, 80))
            draw_text(frame, f"Delta X: {dx:+d}px", (15, 105))
            draw_text(frame, f"Delta Y: {dy:+d}px", (15, 130))
            draw_text(
                frame,
                f"Center distance: {center_distance:.1f}px",
                (15, 155)
            )
            draw_text(
                frame,
                f"Hand box: {box_width} x {box_height}px",
                (15, 180)
            )
            draw_text(frame, f"Angle: {angle:.1f} deg", (15, 205))
            draw_text(
                frame,
                f"Thumb-index distance: {fingertip_distance:.1f}px",
                (15, 230)
            )
            draw_text(
                frame,
                f"Normalized distance: {normalized_distance:.2f}",
                (15, 255)
            )
            draw_text(
                frame,
                f"Gripper estimate: {gripper_status}",
                (15, 280)
            )
            draw_text(
                frame,
                f"Center zone: {zone_status}",
                (15, 305)
            )

        else:
            draw_text(frame, "NO HAND DETECTED", (15, 35), 0.7)
            draw_text(frame, "Show one hand to the camera", (15, 65))

        draw_text(
            frame,
            "Press Q to quit",
            (width - 175, height - 15),
            0.5
        )

        cv2.imshow("Robot Arm - Visual Debug", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Visual debugging program stopped.")
