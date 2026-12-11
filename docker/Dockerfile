# x86_64 development image. For Jetson Orin use dustynv/ros:humble-pytorch-l4t-r36.x as base instead.
FROM ros:humble-perception

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip ros-humble-vision-msgs ros-humble-cv-bridge ros-humble-sensor-msgs-py \
        ros-humble-tf2-ros ros-humble-message-filters ros-humble-rviz2 ros-humble-nav2-costmap-2d \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
COPY perception_core /ws/perception_core
RUN pip3 install --no-cache-dir -e /ws/perception_core[eval] ultralytics

COPY ros2_ws/src /ws/src
COPY config /ws/config
COPY launch /ws/launch
RUN . /opt/ros/humble/setup.sh && colcon build --symlink-install --base-paths /ws/src

CMD ["bash", "-c", ". /ws/install/setup.bash && ros2 launch /ws/launch/perception.launch.py"]
