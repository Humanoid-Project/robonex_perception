#!/usr/bin/env bash
# Run RTAB-Map on a sim dataset's bag and evaluate it against the ground truth.
#   [RATE=0.2] rtabmap/run_rtabmap.sh <dataset_dir> <rgbd|stereo> <true|false (imu)> [tag] [extra rtabmap args...]
# STEREO_NS=/camera/rect uses the rectified pair that sim/to_rosbag.py writes for sim datasets.
# RATE slows the bag so odometry processes every frame (it drops frames at 1.0 on this laptop).
# BAG plays another bag (e.g. a nav run's live_bag) and PLAY_TOPICS limits the topics played from it.
# Output in data/runs/sim/rtabmap/<dataset name>_<tag> (the dataset folder is left unchanged).
set -euo pipefail

DATASET=$(realpath "$1")
MODE=$2
IMU=$3
TAG=${4:-${MODE}_imu${IMU}}
shift $(( $# >= 4 ? 4 : $# ))
EXTRA="$*"
REPO=$(dirname "$(dirname "$(realpath "$0")")")
OUT="$REPO/data/runs/sim/rtabmap/$(basename "$DATASET")_$TAG"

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
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-$REPO/common/camera/fastdds_large_shm.xml}

BAG=${BAG:-$DATASET/bag}
[ -d "$BAG" ] || python3 "$REPO/sim/to_rosbag.py" "$DATASET"

LAUNCH_ARGS=(mode:="$MODE" imu:="$IMU" database:="$OUT/rtabmap.db")
[ -n "$EXTRA" ] && LAUNCH_ARGS+=(args:="$EXTRA")
[ -n "${STEREO_NS:-}" ] && LAUNCH_ARGS+=(stereo_ns:="$STEREO_NS")
setsid ros2 launch "$REPO/rtabmap/slam_bag.launch.py" "${LAUNCH_ARGS[@]}" > "$OUT/launch.log" 2>&1 &
LAUNCH_PID=$!
echo "$LAUNCH_PID" > "$OUT/launch.pid"
sleep 5
ros2 bag play "$BAG" ${PLAY_TOPICS:+--topics $PLAY_TOPICS} $([ -z "${PLAY_TOPICS:-}" ] && echo --clock) --qos-profile-overrides-path "$REPO/common/camera/bag_qos.yaml" --rate "${RATE:-1.0}" > "$OUT/play.log" 2>&1
sleep 5
kill -TERM -- "-$LAUNCH_PID"
wait "$LAUNCH_PID" || true
sleep 3
kill -KILL -- "-$LAUNCH_PID" 2>/dev/null || true
rm -f "$OUT/launch.pid"

rtabmap-export --poses --poses_format 10 --output_dir "$OUT" --output slam "$OUT/rtabmap.db" > "$OUT/export.log" 2>&1
rtabmap-export --poses --poses_format 10 --opt 3 --output_dir "$OUT" --output odom "$OUT/rtabmap.db" >> "$OUT/export.log" 2>&1
ls "$OUT"
for kind in slam odom; do
    est=$(compgen -G "$OUT/${kind}*poses*.txt" | head -1 || true)
    if [ -n "$est" ]; then
        echo "== $kind ($est)"
        python3 "$REPO/common/eval/eval_traj.py" "$DATASET/groundtruth_cam_tum.txt" "$est" --out "$OUT/eval_$kind"
    else
        echo "== $kind: no poses exported (see $OUT/export.log)"
    fi
done
grep -c "Odom: quality=0\|Odometry lost" "$OUT/launch.log" | sed 's/^/odometry-lost lines: /' || true
