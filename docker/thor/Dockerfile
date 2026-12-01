# ROS 2 Humble (jammy, arm64) image for driving the FR3 arms from the Jetson Thor.
# The repo is bind-mounted at the same path as on the host (see compose.yaml); no source is copied in.
# The user inside matches the host user's UID/GID so build outputs stay editable on the host.
FROM ros:humble-ros-base-jammy

ARG USERNAME=armos
ARG HOST_UID=1000
ARG HOST_GID=1000
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git sudo python3-pip python3-colcon-common-extensions python3-vcstool \
        python3-rosdep libpoco-dev libeigen3-dev libfmt-dev rt-tests iproute2 iputils-ping \
        ros-humble-pinocchio ros-humble-ros2-control ros-humble-ros2-controllers ros-humble-xacro \
        ros-humble-robot-state-publisher ros-humble-joint-state-publisher ros-humble-rviz2 \
    && rm -rf /var/lib/apt/lists/*

# Extra deps found by `rosdep install --from-paths armos_ros2 --ignore-src` on this workspace.
# Baked in so a fresh container needs no rosdep run.
COPY docker/thor/rosdep-apt.txt /tmp/rosdep-apt.txt
RUN apt-get update && xargs -a /tmp/rosdep-apt.txt apt-get install -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# franka_example_controllers find_package()s moveit_core/moveit_msgs but does not declare them in
# package.xml, so rosdep misses them. Needed: the control UI's MOVE HOME uses its MoveToStart controller.
RUN apt-get update && apt-get install -y --no-install-recommends ros-humble-moveit-core ros-humble-moveit-msgs \
    && rm -rf /var/lib/apt/lists/*

# Cyclone DDS instead of Humble's default Fast DDS: Fast DDS here keeps losing service replies when
# ~30 nodes start at once ("failed to send response ... client will not receive response"), which
# stalls spawners, set_collision_behavior and controller switches. Selected in compose.yaml.
RUN apt-get update && apt-get install -y --no-install-recommends ros-humble-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

# Python pins (numpy 1.26.4 etc.) into the system python. --no-deps: a resolve would pull numpy 2.
COPY requirements-ros-venv.txt constraints.txt /tmp/
RUN pip3 install --no-cache-dir --no-deps -r /tmp/requirements-ros-venv.txt -c /tmp/constraints.txt

RUN groupadd -g ${HOST_GID} ${USERNAME} \
    && useradd -m -u ${HOST_UID} -g ${HOST_GID} -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME}

COPY docker/thor/entrypoint.sh /entrypoint.sh
# Every shell (login, interactive, `compose exec`) gets ROS + the workspace overlay.
COPY docker/thor/ros_env.sh /etc/profile.d/ros_env.sh
RUN echo 'source /etc/profile.d/ros_env.sh' >> /etc/bash.bashrc
USER ${USERNAME}
ENTRYPOINT ["/entrypoint.sh"]
CMD ["sleep", "infinity"]
