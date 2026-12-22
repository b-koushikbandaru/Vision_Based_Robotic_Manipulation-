import time
from collections import deque, Counter
from pathlib import Path

import cv2
import mediapipe as mp
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class WebcamGestureNode(Node):

    def __init__(self):
        super().__init__('webcam_gesture_node')

        self.publisher_ = self.create_publisher(
            String,
            '/hand_gesture',
            10
        )

        self.fingers = {
            'Index': (8, 6),
            'Middle': (12, 10),
            'Ring': (16, 14),
            'Little': (20, 18)
        }

        self.gestures = {
            (False, False, False, False): 'FIST',
            (True, True, True, True): 'OPEN_HAND',
            (True, False, False, False): 'ONE_FINGER',
            (True, True, False, False): 'TWO_FINGERS'
        }

        self.gesture_history = deque(maxlen=7)
        self.min_matches = 5
        self.last_published = None

        model_path = (
            Path.home()
            / 'robot_arm_project'
            / 'hand_landmarker.task'
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f'MediaPipe model not found: {model_path}'
            )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker
            .create_from_options(options)
        )

        self.cap = cv2.VideoCapture(
            '/dev/video0',
            cv2.CAP_V4L2
        )

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*'MJPG')
        )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            self.detector.close()
            raise RuntimeError(
                'Could not open camera /dev/video0'
            )

        self.timer = self.create_timer(
            0.03,
            self.process_frame
        )

        self.get_logger().info(
            'Webcam gesture node started'
        )
        self.get_logger().info(
            'Publishing stable gestures on /hand_gesture'
        )

    def publish_gesture(self, gesture):
        if gesture == self.last_published:
            return

        msg = String()
        msg.data = gesture
        self.publisher_.publish(msg)

        self.last_published = gesture

        self.get_logger().info(
            f'Published gesture: {gesture}'
        )

    def process_frame(self):
        success, frame = self.cap.read()

        if not success:
            self.get_logger().warning(
                'Could not read webcam frame'
            )
            return

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = time.monotonic_ns() // 1_000_000

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]

            pattern = tuple(
                landmarks[tip].y < landmarks[joint].y
                for tip, joint in self.fingers.values()
            )

            current_gesture = self.gestures.get(
                pattern,
                'UNKNOWN'
            )

            if current_gesture == 'UNKNOWN':
                self.gesture_history.clear()
                stable_gesture = 'UNKNOWN'
            else:
                self.gesture_history.append(current_gesture)

                counts = Counter(self.gesture_history)
                most_common, match_count = (
                    counts.most_common(1)[0]
                )

                if match_count >= self.min_matches:
                    stable_gesture = most_common
                else:
                    stable_gesture = 'CHECKING...'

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
            self.gesture_history.clear()
            stable_gesture = 'NO_HAND'

        cv2.putText(
            frame,
            f'Gesture: {stable_gesture}',
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.imshow('ROS 2 Webcam Gesture Node', frame)

        if stable_gesture not in ('CHECKING...',):
            self.publish_gesture(stable_gesture)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.get_logger().info(
                'Q pressed; shutting down webcam node'
            )
            rclpy.shutdown()

    def destroy_node(self):
        if hasattr(self, 'cap') and self.cap is not None:
            self.cap.release()

        if hasattr(self, 'detector') and self.detector is not None:
            self.detector.close()

        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None

    try:
        node = WebcamGestureNode()
        rclpy.spin(node)

    except (KeyboardInterrupt, RuntimeError, FileNotFoundError) as exc:
        print(f'Webcam gesture node stopped: {exc}')

    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
