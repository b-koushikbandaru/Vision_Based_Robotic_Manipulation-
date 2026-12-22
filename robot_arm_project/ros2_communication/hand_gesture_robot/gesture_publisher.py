import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class GesturePublisher(Node):

    def __init__(self):
        super().__init__('gesture_publisher')

        self.publisher_ = self.create_publisher(
            String,
            '/hand_gesture',
            10
        )

        self.timer = self.create_timer(1.0, self.publish_gesture)

        self.get_logger().info('Gesture publisher started')

    def publish_gesture(self):
        msg = String()
        msg.data = 'UP'

        self.publisher_.publish(msg)

        self.get_logger().info(f'Published gesture: {msg.data}')


def main(args=None):
    rclpy.init(args=args)

    node = GesturePublisher()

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
