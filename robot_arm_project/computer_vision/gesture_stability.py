import cv2
import mediapipe as mp
import time
from collections import deque, Counter

# MediaPipe configuration
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

# Open the webcam
cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    raise SystemExit

# Fingertip and reference-joint landmark IDs
fingers = {
    "Index": (8, 6),
    "Middle": (12, 10),
    "Ring": (16, 14),
    "Little": (20, 18)
}

y_positions = {
    "Index": 30,
    "Middle": 60,
    "Ring": 90,
    "Little": 120
}

# Known gesture patterns
gestures = {
    (False, False, False, False): "FIST",
    (True, True, True, True): "OPEN_HAND",
    (True, False, False, False): "ONE_FINGER",
    (True, True, False, False): "TWO_FINGERS"
}

# Keep the last seven recognised gestures
gesture_history = deque(maxlen=7)

# Require at least five matching results
MIN_MATCHES = 5

try:
    with HandLandmarker.create_from_options(options) as detector:

        while True:
            success, frame = cap.read()

            if not success:
                print("ERROR: Could not read camera frame.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000

            result = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                finger_states = {}

                # Detect whether each finger is raised
                for finger_name, points in fingers.items():
                    tip_id, joint_id = points

                    tip_y = landmarks[tip_id].y
                    joint_y = landmarks[joint_id].y

                    is_up = tip_y < joint_y
                    finger_states[finger_name] = is_up

                    status = "UP" if is_up else "DOWN"

                    cv2.putText(
                        frame,
                        f"{finger_name}: {status}",
                        (20, y_positions[finger_name]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                # Combine four finger states into one pattern
                pattern = (
                    finger_states["Index"],
                    finger_states["Middle"],
                    finger_states["Ring"],
                    finger_states["Little"]
                )

                current_gesture = gestures.get(pattern, "UNKNOWN")

                if current_gesture == "UNKNOWN":
                    # Do not accept an unrecognised pattern
                    gesture_history.clear()
                    stable_gesture = "UNKNOWN"

                else:
                    # Store the current recognised gesture
                    gesture_history.append(current_gesture)

                    # Count the gestures in recent frames
                    counts = Counter(gesture_history)

                    most_common_gesture, match_count = (
                        counts.most_common(1)[0]
                    )

                    if match_count >= MIN_MATCHES:
                        stable_gesture = most_common_gesture
                    else:
                        stable_gesture = "CHECKING..."

                # Display the stable result
                cv2.putText(
                    frame,
                    f"Gesture: {stable_gesture}",
                    (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )

                # Draw the hand landmarks
                for landmark in landmarks:
                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

            else:
                # No hand: clear history and accept no gesture
                gesture_history.clear()

                cv2.putText(
                    frame,
                    "NO HAND - NO GESTURE",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Session 4 - Stable Gesture Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
PY
