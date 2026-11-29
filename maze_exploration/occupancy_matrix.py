
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped
from tf2_ros import Buffer, TransformListener, TransformException
import numpy as np
import heapq
from collections import deque


class OccupancyMatrix(Node):

    def world_to_grid(self, x, y):
        """
        Convert Gazebo world coordinates (x, y)
        into occupancy matrix indices (row, column).
        """
        col = int((x - self.origin_x) / self.resolution)
        row = int((y - self.origin_y) / self.resolution)
        return row, col

    def grid_to_world(self, row, col):
        """
        Convert matrix indices (row, column)
        into Gazebo world coordinates (x, y).
        """
        x = self.origin_x + (col + 0.5) * self.resolution
        y = self.origin_y + (row + 0.5) * self.resolution
        return x, y

    def get_four_neighbors(self, row, col):
        """Return the four adjacent cells."""
        directions = [
            (-1, 0),  # Up
            (1, 0),   # Down
            (0, -1),  # Left
            (0, 1)    # Right
        ]

        neighbors = []

        for dr, dc in directions:
            nr = row + dr
            nc = col + dc

            if 0 <= nr < self.height and 0 <= nc < self.width:
                neighbors.append((nr, nc))

        return neighbors

    def get_eight_neighbors(self, row, col):
        """Return all eight surrounding cells."""
        neighbors = []

        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue

                nr = row + dr
                nc = col + dc

                if 0 <= nr < self.height and 0 <= nc < self.width:
                    neighbors.append((nr, nc))

        return neighbors

    def create_frontier_matrix(self, occupancy_matrix):
        """
        Identify frontier cells.

        A frontier cell is a known free cell
        having at least one unknown neighbour.
        """
        height, width = occupancy_matrix.shape
        frontier_matrix = np.zeros((height, width), dtype=np.uint8)

        for row in range(height):
            for col in range(width):

                # Check whether current cell is free
                if 0 <= occupancy_matrix[row, col] < 50:
                    neighbors = self.get_eight_neighbors(row, col)

                    for nr, nc in neighbors:

                        # Check whether any neighbour is unknown
                        if occupancy_matrix[nr, nc] == -1:
                            frontier_matrix[row, col] = 1
                            break

        return frontier_matrix

    def cluster_frontiers(self, frontier_matrix):
        """Group connected frontier cells using BFS."""
        height, width = frontier_matrix.shape

        # Matrix to track already visited cells
        visited = np.zeros((height, width), dtype=bool)
        clusters = []

        for row in range(height):
            for col in range(width):

                # Start BFS if this is an unvisited frontier cell
                if frontier_matrix[row, col] == 1 and not visited[row, col]:

                    queue = deque()
                    queue.append((row, col))
                    visited[row, col] = True
                    cluster = []

                    while queue:
                        current_row, current_col = queue.popleft()
                        cluster.append((current_row, current_col))

                        # Explore all 8 neighbouring cells
                        neighbors = self.get_eight_neighbors(
                            current_row, current_col
                        )

                        for nr, nc in neighbors:
                            if (frontier_matrix[nr, nc] == 1
                                    and not visited[nr, nc]):
                                visited[nr, nc] = True
                                queue.append((nr, nc))

                    # Ignore very small clusters
                    if len(cluster) >= 3:
                        clusters.append(cluster)

        return clusters

    def astar(self, start, goal):
        """Find a path between two grid cells using A*."""
        open_list = []
        heapq.heappush(open_list, (0, start))

        came_from = {}
        g_score = {start: 0}

        def heuristic(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        while open_list:
            _, current = heapq.heappop(open_list)

            if current == goal:
                path = [current]

                while current in came_from:
                    current = came_from[current]
                    path.append(current)

                return path[::-1]

            for neighbor in self.get_four_neighbors(*current):
                row, col = neighbor

                # Only move through known free cells
                if not (0 <= self.occupancy_matrix[row, col] < 50):
                    continue

                tentative_g = g_score[current] + 1

                if tentative_g < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_list, (f_score, neighbor))

        return None

    def publish_path(self, grid_path):
        """Convert grid cells into a ROS Path message and publish it."""
        msg = Path()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()

        for row, col in grid_path:
            x, y = self.grid_to_world(row, col)

            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.w = 1.0

            msg.poses.append(pose)

        self.path_publisher.publish(msg)

        self.get_logger().info(
            f'Published planned path with {len(msg.poses)} poses on /planned_path'
        )

    def get_robot_position(self):

        if not self.received_map or self.robot_position_logged:
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                'map',
                'base_footprint',
                rclpy.time.Time()
            )

            robot_x = transform.transform.translation.x
            robot_y = transform.transform.translation.y

            robot_row, robot_col = self.world_to_grid(robot_x, robot_y)

            self.get_logger().info('========== ROBOT POSITION ==========')
            self.get_logger().info(
                f'Robot world position: ({robot_x:.3f}, {robot_y:.3f})'
            )
            self.get_logger().info(
                f'Robot matrix position: ({robot_row}, {robot_col})'
            )
            self.get_logger().info(
                '===================================='
            )

            # Select the nearest frontier
            if self.frontier_representatives:
                nearest_frontier = min(
                    self.frontier_representatives,
                    key=lambda cell: (
                        (cell[0] - robot_row) ** 2 +
                        (cell[1] - robot_col) ** 2
                    )
                )

                self.selected_frontier = nearest_frontier

                # Calculate a path to the selected frontier
                path = self.astar(
                    (robot_row, robot_col),
                    nearest_frontier
                )

                if path:
                    self.planned_path = path
                    self.publish_path(path)

                    self.get_logger().info(
                        f'A* path found! Total path cells: {len(path)}'
                    )
                    self.get_logger().info(
                        f'Path start: {path[0]}, Path goal: {path[-1]}'
                    )
                else:
                    self.planned_path = []
                    self.get_logger().warning(
                        'A* could not find a path to this frontier.'
                    )

                distance = (
                    (nearest_frontier[0] - robot_row) ** 2 +
                    (nearest_frontier[1] - robot_col) ** 2
                ) ** 0.5

                goal_x, goal_y = self.grid_to_world(
                    nearest_frontier[0],
                    nearest_frontier[1]
                )

                self.get_logger().info(
                    '========== FRONTIER SELECTION =========='
                )
                self.get_logger().info(
                    f'Nearest frontier cell: {nearest_frontier}'
                )
                self.get_logger().info(
                    f'Distance: {distance:.2f} grid cells'
                )
                self.get_logger().info(
                    f'Frontier world goal: ({goal_x:.3f}, {goal_y:.3f})'
                )
                self.get_logger().info(
                    '========================================='
                )

            else:
                self.get_logger().warning(
                    'No frontier candidates available.'
                )

            self.robot_position_logged = True

        except TransformException as ex:
            self.get_logger().warning(
                f'Could not get robot position: {ex}'
            )

    def __init__(self):
        super().__init__('occupancy_matrix')

        self.subscription = self.create_subscription(
            OccupancyGrid,
            '/map',
            self.map_callback,
            10
        )

        self.path_publisher = self.create_publisher(
            Path, '/planned_path', 10
        )

        self.received_map = False

        # TF listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.robot_position_logged = False

        # Check robot position every second
        self.tf_timer = self.create_timer(
            1.0,
            self.get_robot_position
        )

        self.get_logger().info(
            'Occupancy Matrix Node started. Waiting for map...'
        )

    def map_callback(self, msg):

        if self.received_map:
            return

        # Extract map information
        width = msg.info.width
        height = msg.info.height
        resolution = msg.info.resolution

        origin_x = msg.info.origin.position.x
        origin_y = msg.info.origin.position.y

        self.width = width
        self.height = height
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y

        # Convert the 1D occupancy data into a 2D NumPy matrix
        occupancy_matrix = np.array(
            msg.data,
            dtype=np.int8
        ).reshape((height, width))

        self.occupancy_matrix = occupancy_matrix

        # Create frontier matrix
        frontier_matrix = self.create_frontier_matrix(occupancy_matrix)
        frontier_cells = np.count_nonzero(frontier_matrix)

        # Perform BFS clustering
        clusters = self.cluster_frontiers(frontier_matrix)

        self.get_logger().info(
            f'Total frontier clusters: {len(clusters)}'
        )

        # Store representative cells for frontier selection
        representatives = []

        # Display the size of each cluster
        for index, cluster in enumerate(clusters):
            self.get_logger().info(
                f'Cluster {index + 1}: {len(cluster)} cells'
            )

            # Calculate cluster representative using its centroid
            avg_row = sum(cell[0] for cell in cluster) / len(cluster)
            avg_col = sum(cell[1] for cell in cluster) / len(cluster)

            representative = min(
                cluster,
                key=lambda cell: (
                    (cell[0] - avg_row) ** 2 +
                    (cell[1] - avg_col) ** 2
                )
            )

            representatives.append(representative)

            self.get_logger().info(
                f'Cluster {index + 1} representative: {representative}'
            )

        self.frontier_clusters = clusters
        self.frontier_representatives = representatives

        self.get_logger().info(
            f'Frontier cells identified: {frontier_cells}'
        )

        self.get_logger().info(
            f'Frontier matrix (first 10 rows and 10 columns):\n'
            f'{frontier_matrix[:10, :10]}'
        )

        # Count different types of cells
        unknown_cells = np.count_nonzero(occupancy_matrix == -1)

        free_cells = np.count_nonzero(
            (occupancy_matrix >= 0) & (occupancy_matrix < 50)
        )

        occupied_cells = np.count_nonzero(occupancy_matrix >= 50)

        # Display map information
        self.get_logger().info(
            '========== OCCUPANCY MATRIX =========='
        )

        self.get_logger().info(
            f'Matrix shape: {occupancy_matrix.shape}'
        )
        self.get_logger().info(f'Rows: {height}')
        self.get_logger().info(f'Columns: {width}')
        self.get_logger().info(
            f'Resolution: {resolution:.3f} metres'
        )

        self.get_logger().info(
            f'Map origin: ({origin_x:.3f}, {origin_y:.3f})'
        )

        self.get_logger().info(f'Unknown cells: {unknown_cells}')
        self.get_logger().info(f'Free cells: {free_cells}')
        self.get_logger().info(f'Occupied cells: {occupied_cells}')

        # Display a small portion of the matrix
        self.get_logger().info(
            f'First 10 rows and 10 columns:\n'
            f'{occupancy_matrix[:10, :10]}'
        )

        self.get_logger().info(
            '======================================'
        )

        # Test coordinate conversion
        test_row = height // 2
        test_col = width // 2

        world_x, world_y = self.grid_to_world(test_row, test_col)
        back_row, back_col = self.world_to_grid(world_x, world_y)

        self.get_logger().info(
            f'Test grid cell: ({test_row}, {test_col})'
        )
        self.get_logger().info(
            f'World coordinates: ({world_x:.3f}, {world_y:.3f})'
        )
        self.get_logger().info(
            f'Converted back to grid: ({back_row}, {back_col})'
        )
        self.get_logger().info(
            f'4-neighbours: {self.get_four_neighbors(test_row, test_col)}'
        )
        self.get_logger().info(
            f'8-neighbours: {self.get_eight_neighbors(test_row, test_col)}'
        )

        self.received_map = True


def main(args=None):
    rclpy.init(args=args)
    node = OccupancyMatrix()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
