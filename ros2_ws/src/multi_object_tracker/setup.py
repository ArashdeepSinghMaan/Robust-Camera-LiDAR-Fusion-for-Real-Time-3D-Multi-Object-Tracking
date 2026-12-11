from setuptools import setup

package_name = "multi_object_tracker"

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
    description="Kalman-filter 3D multi-object tracker with ego-motion compensation",
    license="MIT",
    entry_points={
        "console_scripts": [
            "tracker_node = multi_object_tracker.tracker_node:main",
            "visualization_node = multi_object_tracker.visualization_node:main"
        ],
    },
)
