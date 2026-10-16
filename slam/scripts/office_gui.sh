#!/usr/bin/env bash
# Click-to-set-goal window for a running run_office_nav.sh session (ros/office_goal_gui.py).
#   [MAP=<map dir>/rtabmap.db] scripts/office_gui.sh
set -euo pipefail
REPO=$(dirname "$(dirname "$(realpath "$0")")")
MAP=${MAP:-$REPO/data/real/map03/rebuilt/rtabmap.db}
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=${OFFICE_ROS_DOMAIN_ID:-78}
export ROS_LOCALHOST_ONLY=1
export QT_IM_MODULE=${QT_IM_MODULE:-xim}
exec python3 "$REPO/ros/office_goal_gui.py" "$(dirname "$MAP")"
