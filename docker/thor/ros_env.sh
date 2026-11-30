# Sourced by /etc/profile and /etc/bash.bashrc in the armos container.
source /opt/ros/humble/setup.bash
if [ -n "$ARMOS_WS" ] && [ -f "$ARMOS_WS/install/setup.bash" ]; then
    source "$ARMOS_WS/install/setup.bash"
fi
