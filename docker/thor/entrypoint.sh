#!/bin/bash
# No `set -e`: ROS setup scripts return non-zero on harmless checks.
source /etc/profile.d/ros_env.sh
exec "$@"
