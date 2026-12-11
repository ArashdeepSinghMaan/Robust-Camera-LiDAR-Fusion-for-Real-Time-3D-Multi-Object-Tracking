from setuptools import setup

package_name = "camera_detector"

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
    description="YOLO 2D object detection node (Ultralytics / TensorRT engine)",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera_detector_node = camera_detector.camera_detector_node:main"
        ],
    },
)
