import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load the trained hand-detection model
model_path = "hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(options)

# Open webcam using Linux's V4L2 camera interface
cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)

# Request MJPEG format
cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Cannot open camera")
    detector.close()
    raise SystemExit

print("Hand tracking started. Press Q to quit.")

start_time = time.monotonic()
frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame unavailable")
        break

    # OpenCV uses BGR; MediaPipe expects RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Package the image for MediaPipe
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # VIDEO mode requires increasing timestamps in milliseconds
    timestamp_ms = int(time.monotonic() * 1000)

    # Detect hand landmarks
    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            # Draw landmark points
            for landmark in hand_landmarks:
                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            # Display the number of detected landmarks
            cv2.putText(
                frame,
                "Hand detected: 21 landmarks",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
    else:
        cv2.putText(
            frame,
            "No hand detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    cv2.imshow("Robot Arm - Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()

