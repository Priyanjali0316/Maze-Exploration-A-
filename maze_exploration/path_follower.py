import math
import rclpy

from rclpy.node import Node
from nav_msgs.msg import Path
from geometry_msgs.msg import Twist
from tf2_ros import Buffer, TransformListener, TransformException


class PathFollower(Node):

    def __init__(self):
        super().__init__('path_follower')

        self.path = []
        self.goal_reached = False

        self.lookahead_distance = 0.15
        self.goal_tolerance = 0.12
        self.linear_speed = 0.05
        self.max_angular_speed = 0.5

        self.path_sub = self.create_subscription(
            Path, '/planned_path', self.path_callback, 10
        )

        self.cmd_pub = self.create_publisher(
            Twist, '/cmd_vel', 10
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.timer = self.create_timer(0.1, self.follow_path)

        self.get_logger().info(
            'Path follower ready. Waiting for planned path...'
        )

    def path_callback(self, msg):
        if not msg.poses:
            return

        self.path = [
            (p.pose.position.x, p.pose.position.y)
            for p in msg.poses
        ]

        self.goal_reached = False

        self.get_logger().info(
            f'Received {len(self.path)} waypoints.'
        )

    def stop_robot(self):
        self.cmd_pub.publish(Twist())

    def follow_path(self):

        if not self.path or self.goal_reached:
            self.stop_robot()
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                'map',
                'base_footprint',
                rclpy.time.Time()
            )
        except TransformException:
            self.stop_robot()
            return

        pos = transform.transform.translation
        q = transform.transform.rotation

        x, y = pos.x, pos.y

        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

        # Check distance to the actual final goal
        gx, gy = self.path[-1]
        final_distance = math.hypot(gx - x, gy - y)

        if final_distance < self.goal_tolerance:
            self.stop_robot()
            self.goal_reached = True
            self.get_logger().info(
                'Final frontier reached! Robot stopped.'
            )
            return

        # Find the closest point on the remaining path
        distances = [
            math.hypot(px - x, py - y)
            for px, py in self.path
        ]

        nearest_index = distances.index(min(distances))

        # Select a point ahead along the path
        target_index = nearest_index
        travelled = 0.0

        while target_index < len(self.path) - 1:
            px, py = self.path[target_index]
            nx, ny = self.path[target_index + 1]

            travelled += math.hypot(nx - px, ny - py)
            target_index += 1

            if travelled >= self.lookahead_distance:
                break

        tx, ty = self.path[target_index]

        target_angle = math.atan2(ty - y, tx - x)

        angle_error = math.atan2(
            math.sin(target_angle - yaw),
            math.cos(target_angle - yaw)
        )

        command = Twist()

        # Turn gently if the target is far from the current heading
        if abs(angle_error) > 0.7:
            command.angular.z = 0.3 if angle_error > 0 else -0.3
        else:
            command.linear.x = self.linear_speed
            command.angular.z = max(
                -self.max_angular_speed,
                min(self.max_angular_speed, 1.2 * angle_error)
            )

        self.cmd_pub.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = PathFollower()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
