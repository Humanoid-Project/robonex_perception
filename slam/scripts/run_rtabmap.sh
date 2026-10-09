#!/usr/bin/env bash
# Run RTAB-Map on a sim dataset's bag and evaluate it against the ground truth.
#   scripts/run_rtabmap.sh <dataset_dir> <rgbd|stereo> <true|false (imu)> [tag] [extra rtabmap args...]
set -euo pipefail

DATASET=$(realpath "$1")
MODE=$2
IMU=$3
TAG=${4:-${MODE}_imu${IMU}}
shift $(( $# >= 4 ? 4 : $# ))
EXTRA="$*"
REPO=$(dirname "$(dirname "$(realpath "$0")")")
OUT="$DATASET/slam/$TAG"

if [ -e "$OUT" ]; then
    echo "$OUT exists; choose another tag" >&2
    exit 1
fi
mkdir -p "$OUT"
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77}
export ROS_LOCALHOST_ONLY=1

[ -d "$DATASET/bag" ] || python3 "$REPO/sim/to_rosbag.py" "$DATASET"

ros2 launch "$REPO/ros/slam_bag.launch.py" mode:="$MODE" imu:="$IMU" database:="$OUT/rtabmap.db" \
    args:="$EXTRA" > "$OUT/launch.log" 2>&1 &
LAUNCH_PID=$!
echo "$LAUNCH_PID" > "$OUT/launch.pid"
sleep 5
ros2 bag play "$DATASET/bag" --clock > "$OUT/play.log" 2>&1
sleep 5
kill -INT "$LAUNCH_PID"
wait "$LAUNCH_PID" || true
rm -f "$OUT/launch.pid"

rtabmap-export --poses --poses_format 10 --output_dir "$OUT" --output slam "$OUT/rtabmap.db" > "$OUT/export.log" 2>&1
rtabmap-export --poses --poses_format 10 --opt 3 --output_dir "$OUT" --output odom "$OUT/rtabmap.db" >> "$OUT/export.log" 2>&1
ls "$OUT"
for kind in slam odom; do
    est=$(ls "$OUT"/${kind}*poses*.txt 2>/dev/null | head -1 || true)
    if [ -n "$est" ]; then
        echo "== $kind ($est)"
        python3 "$REPO/scripts/eval_traj.py" "$DATASET/groundtruth_cam_tum.txt" "$est" --out "$OUT/eval_$kind"
    else
        echo "== $kind: no poses exported (see $OUT/export.log)"
    fi
done
grep -c "Odom: quality=0\|Odometry lost" "$OUT/launch.log" | sed 's/^/odometry-lost lines: /' || true
