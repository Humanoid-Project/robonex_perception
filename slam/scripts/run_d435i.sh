#!/usr/bin/env bash
# Live RTAB-Map mapping with a D435i on this machine: camera driver + IMU filter + RTAB-Map + rtabmap_viz, and a bag
# of the camera topics for offline replays. Ctrl-C stops everything and exports the poses and the point cloud.
#   scripts/run_d435i.sh <out_dir> <color|stereo> [extra RTAB-Map args...]
# color:  color + depth aligned to color, IR projector on (RGB-D odometry)
# stereo: infra1 + infra2 (rectified on the device), IR projector off (stereo odometry, as in the sim)
# RECORD=false skips the bag; VIZ=false skips rtabmap_viz.
set -euo pipefail

OUT=$(realpath -m "$1")
MODE=$2
shift 2
EXTRA="$*"
REPO=$(dirname "$(dirname "$(realpath "$0")")")
if [ "$MODE" != color ] && [ "$MODE" != stereo ]; then
    echo "mode must be color or stereo" >&2
    exit 1
fi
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
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-$REPO/ros/fastdds_large_shm.xml}

CAMERA_ARGS=(camera_namespace:=/ camera_name:=camera enable_sync:=true
    enable_gyro:=true enable_accel:=true gyro_fps:=200 accel_fps:=250 unite_imu_method:=2)
if [ "$MODE" = color ]; then
    CAMERA_ARGS+=(enable_color:=true enable_depth:=true align_depth.enable:=true
        rgb_camera.color_profile:=848,480,30 depth_module.depth_profile:=848,480,30)
    TOPICS=(/camera/color/image_raw /camera/color/camera_info
        /camera/aligned_depth_to_color/image_raw /camera/aligned_depth_to_color/camera_info)
else
    CAMERA_ARGS+=(enable_color:=false enable_depth:=false enable_infra1:=true enable_infra2:=true
        depth_module.infra_profile:=848,480,30 config_file:="$REPO/ros/d435i_emitter_off.yaml")
    TOPICS=(/camera/infra1/image_rect_raw /camera/infra1/camera_info
        /camera/infra2/image_rect_raw /camera/infra2/camera_info)
fi
TOPICS+=(/camera/imu /tf_static)

setsid ros2 launch realsense2_camera rs_launch.py "${CAMERA_ARGS[@]}" > "$OUT/camera.log" 2>&1 &
CAMERA_PID=$!
RECORD_PID=
if [ "${RECORD:-true}" = true ]; then
    setsid ros2 bag record -o "$OUT/bag" "${TOPICS[@]}" /imu/data /odom /tf > "$OUT/record.log" 2>&1 &
    RECORD_PID=$!
fi
sleep 5
LAUNCH_ARGS=(mode:="$MODE" imu:=true sim_time:=false database:="$OUT/rtabmap.db" viz:="${VIZ:-true}")
[ -n "$EXTRA" ] && LAUNCH_ARGS+=(args:="$EXTRA")
setsid ros2 launch "$REPO/ros/slam_bag.launch.py" "${LAUNCH_ARGS[@]}" > "$OUT/slam.log" 2>&1 &
SLAM_PID=$!
echo "$CAMERA_PID $RECORD_PID $SLAM_PID" > "$OUT/pids"

stop() {
    trap - INT TERM
    echo "stopping..."
    [ -n "$RECORD_PID" ] && kill -INT -- "-$RECORD_PID" 2>/dev/null || true
    kill -INT -- "-$SLAM_PID" 2>/dev/null || true
    sleep 5
    kill -INT -- "-$CAMERA_PID" 2>/dev/null || true
    sleep 3
    for pid in $SLAM_PID $CAMERA_PID $RECORD_PID; do
        kill -KILL -- "-$pid" 2>/dev/null || true
    done
    rm -f "$OUT/pids"
    rtabmap-export --poses --poses_format 10 --output_dir "$OUT" --output slam "$OUT/rtabmap.db" > "$OUT/export.log" 2>&1 || true
    rtabmap-export --cloud --max_range 6 --voxel 0.02 --output_dir "$OUT" --output map "$OUT/rtabmap.db" >> "$OUT/export.log" 2>&1 || true
    ls "$OUT"
    exit 0
}
trap stop INT TERM
echo "mapping in $OUT ($MODE). Walk slowly, turn slowly, come back to the start. Ctrl-C to stop."
wait "$SLAM_PID" || true
stop
