from setuptools import setup

package_name = "dynamic_obstacle_mapper"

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
    description="Converts tracks into predicted dynamic obstacles for Nav2",
    license="MIT",
    entry_points={
        "console_scripts": [
            "dynamic_map_node = dynamic_obstacle_mapper.dynamic_map_node:main"
        ],
    },
)
