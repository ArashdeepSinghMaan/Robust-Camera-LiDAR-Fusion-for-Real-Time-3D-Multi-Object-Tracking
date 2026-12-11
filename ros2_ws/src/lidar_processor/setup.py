from setuptools import setup

package_name = "lidar_processor"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "cltrack"],
    zip_safe=True,
    maintainer="maintainer",
    maintainer_email="you@example.com",
    description="LiDAR ROI filtering, ground removal, clustering and 3D object extraction",
    license="MIT",
    entry_points={
        "console_scripts": [
            "lidar_processor_node = lidar_processor.lidar_processor_node:main"
        ],
    },
)
