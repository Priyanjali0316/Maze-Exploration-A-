
from setuptools import find_packages, setup

package_name = 'maze_exploration'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='priyanjali',
    maintainer_email='0316anjali.05@gmail.com',
    description='Frontier-based maze exploration using BFS clustering and A* path planning in ROS 2.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'frontier_detector = maze_exploration.frontier_detector:main',
            'occupancy_matrix = maze_exploration.occupancy_matrix:main',
            'path_follower = maze_exploration.path_follower:main',
        ],
    },
)
