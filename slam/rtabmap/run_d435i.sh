#!/usr/bin/env bash
# Live RTAB-Map mapping with a D435i on this machine: camera driver + IMU filter + RTAB-Map + rtabmap_viz, and a bag
# of the camera topics for offline replays. Ctrl-C stops everything and exports the poses and the point cloud.
#   rtabmap/run_d435i.sh <out_dir> <color|stereo> [extra RTAB-Map args...]
# color:  color + depth aligned to color, IR projector on (RGB-D odometry)
# stereo: infra1 + infra2 (rectified on the device), IR projector off (stereo odometry, as in the sim)
# RECORD=false skips the bag; VIZ=false skips rtabmap_viz. FULL_RECORD=true (color mode, needs RECORD) records the
# algorithm-neutral sensor set — color + aligned depth + infra1/2 + raw depth + camera_info + IMU, IR projector OFF (so
# the color RGB-D odometry of this run gets poorer depth) — to <out>/bag, and the SLAM outputs to <out>/bag_algo.
# The script stops when the camera or SLAM exits, and when the camera is not up within 15 s. Stop the script itself
# with TERM (a background job of a non-interactive shell ignores SIGINT); it stops its child groups with INT, because a
# TERM to the group kills rtabmap without saving the database (2026-10-18 test: INT saved, TERM did not).
# LOCALIZE_DB=<map>/rtabmap.db copies that map to <out_dir>/rtabmap.db and localizes in the copy (the map is not changed).
# EXTEND_DB=<map>/rtabmap.db copies that map to <out_dir>/rtabmap.db and maps a new session into the copy.
# ROS_DOMAIN_ID is REAL_ROS_DOMAIN_ID (78), not the shell's (the `humble` alias exports 0, a sim shell 77).
# ROBOT=true: camera on the robot head, base_link TF published and RTAB-Map tracks base_link; CAMERA_PITCH_DEG (0).
# Odometry resets itself one frame after a loss (--Odom/ResetCountdown 1, unless the extra args set it): without it a
# lost odometry never recovers. common/nav/loc_state.py revokes localization on that reset, so the two go together.
set -euo pipefail

OUT=$(realpath -m "$1")
MODE=$2
shift 2
EXTRA="$*"
case " $EXTRA " in *" --Odom/ResetCountdown "*) ;; *) EXTRA="--Odom/ResetCountdown 1${EXTRA:+ $EXTRA}" ;; esac
REPO=$(dirname "$(dirname "$(realpath "$0")")")
if [ "$MODE" != color ] && [ "$MODE" != stereo ]; then
    echo "mode must be color or stereo" >&2
    exit 1
fi
LOCALIZE_DB=${LOCALIZE_DB:-}
if [ -n "$LOCALIZE_DB" ] && [ ! -f "$LOCALIZE_DB" ]; then
    echo "$LOCALIZE_DB not found" >&2
    exit 1
fi
EXTEND_DB=${EXTEND_DB:-}
if [ -n "$EXTEND_DB" ] && [ ! -f "$EXTEND_DB" ]; then
    echo "$EXTEND_DB not found" >&2
    exit 1
fi
if [ -n "$LOCALIZE_DB" ] && [ -n "$EXTEND_DB" ]; then
    echo "LOCALIZE_DB and EXTEND_DB are exclusive" >&2
    exit 1
fi
if [ -e "$OUT" ]; then
    echo "$OUT exists" >&2
    exit 1
fi
mkdir -p "$OUT"
if [ -n "$LOCALIZE_DB" ]; then
    cp "$LOCALIZE_DB" "$OUT/rtabmap.db"
    realpath "$LOCALIZE_DB" > "$OUT/localize_db"
fi
if [ -n "$EXTEND_DB" ]; then
    cp "$EXTEND_DB" "$OUT/rtabmap.db"
    realpath "$EXTEND_DB" > "$OUT/extend_db"
fi
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=${REAL_ROS_DOMAIN_ID:-78}
export ROS_LOCALHOST_ONLY=1
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-$REPO/common/camera/fastdds_large_shm.xml}

CAMERA_ARGS=(camera_namespace:=/ camera_name:=camera enable_sync:=true
    enable_gyro:=true enable_accel:=true gyro_fps:=200 accel_fps:=100 unite_imu_method:=2)
if [ "$MODE" = color ]; then
    CAMERA_ARGS+=(enable_color:=true enable_depth:=true align_depth.enable:=true
        rgb_camera.color_profile:=848,480,30 depth_module.depth_profile:=848,480,30)
    TOPICS=(/camera/color/image_raw /camera/color/camera_info
        /camera/aligned_depth_to_color/image_raw /camera/aligned_depth_to_color/camera_info)
else
    CAMERA_ARGS+=(enable_color:=false enable_depth:=false enable_infra1:=true enable_infra2:=true
        depth_module.infra_profile:=848,480,30 config_file:="$REPO/common/camera/d435i_emitter_off.yaml")
    TOPICS=(/camera/infra1/image_rect_raw /camera/infra1/camera_info
        /camera/infra2/image_rect_raw /camera/infra2/camera_info)
fi
TOPICS+=(/camera/imu /tf_static /camera/color/metadata /camera/depth/metadata /diagnostics)
ALGO_TOPICS=(/tf /localization_pose /imu/data /odom /odom_info /info)
FULL=false
if [ "${FULL_RECORD:-false}" = true ]; then
    if [ "$MODE" != color ]; then
        echo "FULL_RECORD needs color mode" >&2
        exit 1
    fi
    FULL=true
    CAMERA_ARGS+=(enable_infra1:=true enable_infra2:=true depth_module.infra_profile:=848,480,30
        config_file:="$REPO/common/camera/d435i_emitter_off.yaml")
    TOPICS+=(/camera/infra1/image_rect_raw /camera/infra1/camera_info /camera/infra2/image_rect_raw
        /camera/infra2/camera_info /camera/depth/image_rect_raw /camera/depth/camera_info)
fi

setsid ros2 launch realsense2_camera rs_launch.py "${CAMERA_ARGS[@]}" > "$OUT/camera.log" 2>&1 &
CAMERA_PID=$!
RECORD_PID=
ALGO_RECORD_PID=
if [ "${RECORD:-true}" = true ]; then
    if [ "$FULL" = true ]; then
        setsid ros2 bag record -o "$OUT/bag" "${TOPICS[@]}" > "$OUT/record.log" 2>&1 &
        RECORD_PID=$!
        setsid ros2 bag record -o "$OUT/bag_algo" "${ALGO_TOPICS[@]}" > "$OUT/record_algo.log" 2>&1 &
        ALGO_RECORD_PID=$!
    else
        setsid ros2 bag record -o "$OUT/bag" "${TOPICS[@]}" "${ALGO_TOPICS[@]}" > "$OUT/record.log" 2>&1 &
        RECORD_PID=$!
    fi
fi
SLAM_PID=
group_alive() {
    kill -0 -- "-$1" 2>/dev/null
}

stop() {
    trap - INT TERM HUP
    set +e
    echo "stopping..." 2>/dev/null
    for pid in $RECORD_PID $ALGO_RECORD_PID $SLAM_PID; do
        kill -INT -- "-$pid" 2>/dev/null
    done
    for _ in $(seq 120); do
        group_alive "$SLAM_PID" || break
        sleep 0.5
    done
    kill -INT -- "-$CAMERA_PID" 2>/dev/null
    sleep 3
    for pid in $SLAM_PID $CAMERA_PID $RECORD_PID $ALGO_RECORD_PID; do
        kill -KILL -- "-$pid" 2>/dev/null
    done
    rm -f "$OUT/pids"
    if grep -q "Saving database/long-term memory...done" "$OUT/slam.log" 2>/dev/null; then
        rtabmap-export --poses --poses_format 10 --output_dir "$OUT" --output slam "$OUT/rtabmap.db" > "$OUT/export.log" 2>&1
        rtabmap-export --cloud --max_range 6 --voxel 0.02 --output_dir "$OUT" --output map "$OUT/rtabmap.db" >> "$OUT/export.log" 2>&1
    else
        echo "rtabmap did not log a finished database save; export skipped ($OUT/rtabmap.db may be incomplete)" | tee "$OUT/export.log"
    fi
    ls "$OUT" 2>/dev/null
    exit 0
}
trap stop INT TERM HUP
for _ in $(seq 30); do
    grep -q "RealSense Node Is Up" "$OUT/camera.log" 2>/dev/null && break
    sleep 0.5
done
if ! grep -q "RealSense Node Is Up" "$OUT/camera.log" 2>/dev/null; then
    trap - INT TERM HUP
    echo "camera not up within 15 s (see $OUT/camera.log); stopping" >&2
    for pid in $CAMERA_PID $RECORD_PID $ALGO_RECORD_PID; do
        kill -INT -- "-$pid" 2>/dev/null || true
    done
    sleep 3
    for pid in $CAMERA_PID $RECORD_PID $ALGO_RECORD_PID; do
        kill -KILL -- "-$pid" 2>/dev/null || true
    done
    exit 1
fi
LAUNCH_ARGS=(mode:="$MODE" imu:=true sim_time:=false database:="$OUT/rtabmap.db" viz:="${VIZ:-true}" sigterm_timeout:=60)
[ -n "$LOCALIZE_DB" ] && LAUNCH_ARGS+=(localization:=true)
[ -n "$EXTEND_DB" ] && LAUNCH_ARGS+=(extend:=true)
[ "${ROBOT:-false}" = true ] && LAUNCH_ARGS+=(robot_frame:=true frame_id:=base_link camera_pitch_deg:="${CAMERA_PITCH_DEG:-0}")
[ -n "$EXTRA" ] && LAUNCH_ARGS+=(args:="$EXTRA")
setsid ros2 launch "$REPO/rtabmap/slam_bag.launch.py" "${LAUNCH_ARGS[@]}" > "$OUT/slam.log" 2>&1 &
SLAM_PID=$!
echo "$CAMERA_PID $RECORD_PID $SLAM_PID $ALGO_RECORD_PID" > "$OUT/pids"

if [ -n "$LOCALIZE_DB" ]; then
    echo "localizing in $OUT/rtabmap.db (copy of $LOCALIZE_DB, $MODE). Ctrl-C to stop."
else
    echo "mapping in $OUT ($MODE). Walk slowly, turn slowly, come back to the start. Ctrl-C to stop."
fi
while kill -0 "$SLAM_PID" 2>/dev/null && kill -0 "$CAMERA_PID" 2>/dev/null; do
    wait -n "$SLAM_PID" "$CAMERA_PID" 2>/dev/null || true
done
kill -0 "$CAMERA_PID" 2>/dev/null || echo "camera driver exited (see $OUT/camera.log)" >&2
stop
