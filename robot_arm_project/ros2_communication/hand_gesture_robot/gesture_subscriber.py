import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class GestureSubscriber(Node):

    def __init__(self):
        super().__init__('gesture_subscriber')

        self.subscription = self.create_subscription(
            String,
            '/hand_gesture',
            self.gesture_callback,
            10
        )

        self.get_logger().info('Gesture subscriber started')

    def gesture_callback(self, msg):
        self.get_logger().info(
            f'Received gesture: {msg.data}'
        )


def main(args=None):
    rclpy.init(args=args)

    node = GestureSubscriber()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
