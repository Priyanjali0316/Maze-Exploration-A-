import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from collections import deque


class FrontierDetector(Node):

    def __init__(self):
        super().__init__('frontier_detector')

        self.subscription = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, 10
        )

        self.frontier_pub = self.create_publisher(
            Marker, '/frontier_points', 10
        )

        self.cluster_pub = self.create_publisher(
            Marker, '/frontier_clusters', 10
        )

        self.get_logger().info(
            'Frontier detector with BFS clustering started!'
        )

    def map_callback(self, msg):

        width = msg.info.width
        height = msg.info.height
        resolution = msg.info.resolution

        origin_x = msg.info.origin.position.x
        origin_y = msg.info.origin.position.y

        data = list(msg.data)

        grid = [
            data[y * width:(y + 1) * width]
            for y in range(height)
        ]

        frontier_grid = [
            [False for _ in range(width)]
            for _ in range(height)
        ]

        # Step 1: Detect frontier cells
        for y in range(1, height - 1):
            for x in range(1, width - 1):

                # Skip unknown or occupied cells
                if grid[y][x] < 0 or grid[y][x] >= 50:
                    continue

                neighbours = [
                    grid[y - 1][x],
                    grid[y + 1][x],
                    grid[y][x - 1],
                    grid[y][x + 1],
                    grid[y - 1][x - 1],
                    grid[y - 1][x + 1],
                    grid[y + 1][x - 1],
                    grid[y + 1][x + 1]
                ]

                # A free cell with at least one unknown neighbour
                if -1 in neighbours:
                    frontier_grid[y][x] = True

        # Step 2: BFS clustering of frontier cells
        visited = [
            [False for _ in range(width)]
            for _ in range(height)
        ]

        clusters = []

        directions = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1)
        ]

        for y in range(height):
            for x in range(width):

                if frontier_grid[y][x] and not visited[y][x]:

                    queue = deque()
                    queue.append((y, x))
                    visited[y][x] = True

                    cluster = []

                    while queue:

                        cy, cx = queue.popleft()
                        cluster.append((cy, cx))

                        for dy, dx in directions:

                            ny = cy + dy
                            nx = cx + dx

                            if (
                                0 <= ny < height
                                and 0 <= nx < width
                                and frontier_grid[ny][nx]
                                and not visited[ny][nx]
                            ):
                                visited[ny][nx] = True
                                queue.append((ny, nx))

                    # Ignore clusters smaller than 3 cells
                    if len(cluster) >= 3:
                        clusters.append(cluster)

        # Step 3: Publish frontier points
        frontier_marker = Marker()

        frontier_marker.header.frame_id = 'map'
        frontier_marker.header.stamp = self.get_clock().now().to_msg()
        frontier_marker.ns = 'frontiers'
        frontier_marker.id = 0
        frontier_marker.type = Marker.POINTS
        frontier_marker.action = Marker.ADD

        frontier_marker.scale.x = 0.06
        frontier_marker.scale.y = 0.06

        frontier_marker.color.r = 0.0
        frontier_marker.color.g = 1.0
        frontier_marker.color.b = 0.0
        frontier_marker.color.a = 1.0

        for cluster in clusters:
            for cy, cx in cluster:

                point = Point()

                point.x = origin_x + (cx + 0.5) * resolution
                point.y = origin_y + (cy + 0.5) * resolution
                point.z = 0.0

                frontier_marker.points.append(point)

        self.frontier_pub.publish(frontier_marker)

        # Step 4: Calculate and publish cluster representatives
        cluster_marker = Marker()

        cluster_marker.header.frame_id = 'map'
        cluster_marker.header.stamp = self.get_clock().now().to_msg()
        cluster_marker.ns = 'frontier_clusters'
        cluster_marker.id = 0
        cluster_marker.type = Marker.SPHERE_LIST
        cluster_marker.action = Marker.ADD

        cluster_marker.scale.x = 0.15
        cluster_marker.scale.y = 0.15
        cluster_marker.scale.z = 0.15

        cluster_marker.color.r = 1.0
        cluster_marker.color.g = 0.0
        cluster_marker.color.b = 0.0
        cluster_marker.color.a = 1.0

        for cluster in clusters:

            # Calculate cluster centroid
            avg_y = sum(cell[0] for cell in cluster) / len(cluster)
            avg_x = sum(cell[1] for cell in cluster) / len(cluster)

            # Find actual frontier cell closest to centroid
            representative = min(
                cluster,
                key=lambda cell: (
                    (cell[0] - avg_y) ** 2
                    + (cell[1] - avg_x) ** 2
                )
            )

            cy, cx = representative

            point = Point()

            point.x = origin_x + (cx + 0.5) * resolution
            point.y = origin_y + (cy + 0.5) * resolution
            point.z = 0.0

            cluster_marker.points.append(point)

        self.cluster_pub.publish(cluster_marker)

        self.get_logger().info(
            f'Frontier cells: {sum(len(c) for c in clusters)} | '
            f'Clusters: {len(clusters)}'
        )


def main(args=None):

    rclpy.init(args=args)

    node = FrontierDetector()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
