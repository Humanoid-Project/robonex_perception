#!/usr/bin/env bash
# Closed-loop SLAM navigation: RTAB-Map (stereo + IMU) + sim/sim_bridge.py + a client.
#   sim/run_nav.sh <out_dir> "<goals x,y;x,y>" isaac [extra nav_walk.py args...]
#   sim/run_nav.sh <out_dir> "<goals>" replay <dataset_dir>      (bridge test without Isaac; commands are ignored)
# VIZ=true opens rtabmap_viz. RECORD=true records the live stream to <out>/live_bag. BRIDGE_ARGS passes controller
# options to the bridge.
set -euo pipefail

OUT=$(realpath -m "$1")
GOALS=$2
CLIENT=$3
shift 3
REPO=$(dirname "$(dirname "$(realpath "$0")")")
PORT=${PORT:-47800}

if [ -e "$OUT" ]; then
    echo "$OUT exists" >&2
    exit 1
fi
mkdir -p "$OUT"
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77}
export ROS_LOCALHOST_ONLY=1
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-$REPO/common/camera/fastdds_large_shm.xml}

setsid ros2 launch "$REPO/rtabmap/slam_bag.launch.py" mode:=stereo imu:=true stereo_ns:=/camera/rect sigterm_timeout:=60 \
    database:="$OUT/rtabmap.db" viz:="${VIZ:-false}" > "$OUT/launch.log" 2>&1 &
LAUNCH_PID=$!
python3 "$REPO/sim/sim_bridge.py" --out "$OUT" --goals "$GOALS" --port "$PORT" ${BRIDGE_ARGS:-} > "$OUT/bridge.log" 2>&1 &
BRIDGE_PID=$!
RECORD_PID=
if [ "${RECORD:-false}" = true ]; then
    setsid ros2 bag record -o "$OUT/live_bag" /clock /camera/imu /imu/data /camera/rect/left/image_rect \
        /camera/rect/left/camera_info /camera/rect/right/image_rect /camera/rect/right/camera_info /groundtruth/pose \
        /odom /tf /tf_static > "$OUT/record.log" 2>&1 &
    RECORD_PID=$!
fi
echo "$LAUNCH_PID $BRIDGE_PID $RECORD_PID" > "$OUT/pids"
sleep 5

cleanup() {
    kill -KILL "$BRIDGE_PID" 2>/dev/null || true
    [ -n "$RECORD_PID" ] && kill -INT -- "-$RECORD_PID" 2>/dev/null || true
    kill -TERM -- "-$LAUNCH_PID" 2>/dev/null || true
    sleep 3
    kill -KILL -- "-$LAUNCH_PID" 2>/dev/null || true
    rm -f "$OUT/pids"
}
trap cleanup EXIT

if [ "$CLIENT" = isaac ]; then
    systemd-inhibit --what=idle:sleep:handle-lid-switch --mode=block --why="slam nav sim" timeout 3600 \
        ~/miniconda3/envs/isaacsim/bin/python "$REPO/sim/nav_walk.py" --headless --out "$OUT" --port "$PORT" "$@" \
        > "$OUT/isaac.log" 2>&1 || true
else
    python3 "$REPO/sim/replay_client.py" "$1" --port "$PORT" > "$OUT/replay.log" 2>&1 || true
fi
# rclpy swallows SIGTERM; give the bridge 60 s to write nav_meta.json after the client ends, then kill it
for _ in $(seq 60); do kill -0 "$BRIDGE_PID" 2>/dev/null || break; sleep 1; done
kill -KILL "$BRIDGE_PID" 2>/dev/null || true

if [ -s "$OUT/slam_cam_tum.txt" ]; then
    python3 "$REPO/common/eval/eval_traj.py" "$OUT/groundtruth_cam_tum.txt" "$OUT/slam_cam_tum.txt" --out "$OUT/eval" || true
fi
if [ -d "$OUT/video_frames" ]; then
    python3 "$REPO/sim/make_nav_video.py" "$OUT" && \
        ffmpeg -loglevel error -y -i "$OUT/nav_video.mp4" -c:v libx264 -pix_fmt yuv420p -crf 23 "$OUT/nav_video_h264.mp4" && \
        mv "$OUT/nav_video_h264.mp4" "$OUT/nav_video.mp4" || true
fi
[ -s "$OUT/slam_cam_tum.txt" ] && python3 "$REPO/sim/plot_nav.py" "$OUT" || true
tail -3 "$OUT/bridge.log"
