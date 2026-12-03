#!/usr/bin/env bash
# Add a goal (map frame, metres) to a running run_office_nav.sh dry / pose session.
#   common/nav/office_goal.sh <x> <y>
set -euo pipefail
if [ $# -ne 2 ]; then
    echo "usage: common/nav/office_goal.sh <x> <y>" >&2
    exit 1
fi
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=${OFFICE_ROS_DOMAIN_ID:-78}
export ROS_LOCALHOST_ONLY=1
ros2 topic pub -t 3 -r 5 -w 1 /goal_pose geometry_msgs/msg/PoseStamped \
    "{header: {frame_id: map}, pose: {position: {x: $1, y: $2}, orientation: {w: 1.0}}}"
