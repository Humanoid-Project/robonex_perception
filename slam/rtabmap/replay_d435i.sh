#!/usr/bin/env bash
# Rebuild a map from a run_d435i.sh bag: plays only the camera topics, the raw IMU and /tf_static with --clock, so
# odometry, the IMU filter and RTAB-Map run again (the recorded /odom, /imu/data and /tf are not played).
# EXTEND_DB=<map>/rtabmap.db copies that map to <out_dir>/rtabmap.db and adds the bag as a new session.
# LOCALIZE_DB=<map>/rtabmap.db copies that map and only localizes the bag in the copy; ROBOT=true and CAMERA_PITCH_DEG
# as in run_d435i.sh. LOG_TOPICS=true writes /localization_pose and /info to <out_dir>/localization.csv.
#   [RATE=0.5] [VIZ=false] [EXTEND_DB=...|LOCALIZE_DB=...] rtabmap/replay_d435i.sh <bag_dir> <out_dir> <color|stereo> [extra RTAB-Map args...]
set -euo pipefail

BAG=$(realpath "$1")
OUT=$(realpath -m "$2")
MODE=$3
shift 3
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
EXTEND_DB=${EXTEND_DB:-}
LOCALIZE_DB=${LOCALIZE_DB:-}
for db in "$EXTEND_DB" "$LOCALIZE_DB"; do
    if [ -n "$db" ] && [ ! -f "$db" ]; then
        echo "$db not found" >&2
        exit 1
    fi
done
if [ -n "$EXTEND_DB" ] && [ -n "$LOCALIZE_DB" ]; then
    echo "EXTEND_DB and LOCALIZE_DB are exclusive" >&2
    exit 1
fi
mkdir -p "$OUT"
if [ -n "$EXTEND_DB" ]; then
    cp "$EXTEND_DB" "$OUT/rtabmap.db"
    realpath "$EXTEND_DB" > "$OUT/extend_db"
fi
if [ -n "$LOCALIZE_DB" ]; then
    cp "$LOCALIZE_DB" "$OUT/rtabmap.db"
    realpath "$LOCALIZE_DB" > "$OUT/localize_db"
fi
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=${REPLAY_ROS_DOMAIN_ID:-79}
if [ "$ROS_DOMAIN_ID" = "${REAL_ROS_DOMAIN_ID:-78}" ]; then
    echo "REPLAY_ROS_DOMAIN_ID must differ from the live domain ${REAL_ROS_DOMAIN_ID:-78}" >&2
    exit 1
fi
export ROS_LOCALHOST_ONLY=1
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-$REPO/common/camera/fastdds_large_shm.xml}

if [ "$MODE" = color ]; then
    TOPICS=(/camera/color/image_raw /camera/color/camera_info
        /camera/aligned_depth_to_color/image_raw /camera/aligned_depth_to_color/camera_info)
else
    TOPICS=(/camera/infra1/image_rect_raw /camera/infra1/camera_info
        /camera/infra2/image_rect_raw /camera/infra2/camera_info)
fi
TOPICS+=(/camera/imu /tf_static)

LAUNCH_ARGS=(mode:="$MODE" imu:=true sim_time:=true database:="$OUT/rtabmap.db" viz:="${VIZ:-false}" sigterm_timeout:=60)
[ -n "$EXTEND_DB" ] && LAUNCH_ARGS+=(extend:=true)
[ -n "$LOCALIZE_DB" ] && LAUNCH_ARGS+=(localization:=true)
[ "${ROBOT:-false}" = true ] && LAUNCH_ARGS+=(robot_frame:=true frame_id:=base_link camera_pitch_deg:="${CAMERA_PITCH_DEG:-0}")
[ -n "$EXTRA" ] && LAUNCH_ARGS+=(args:="$EXTRA")
setsid ros2 launch "$REPO/rtabmap/slam_bag.launch.py" "${LAUNCH_ARGS[@]}" > "$OUT/slam.log" 2>&1 &
SLAM_PID=$!
PLAY_PID=
LOG_PID=
if [ "${LOG_TOPICS:-false}" = true ]; then
    BASE=camera_link
    [ "${ROBOT:-false}" = true ] && BASE=base_link
    setsid python3 "$REPO/rtabmap/log_localization.py" "$OUT/localization.csv" "$BASE" > "$OUT/log_topics.log" 2>&1 &
    LOG_PID=$!
fi
stop() {
    trap - INT TERM HUP
    set +e
    [ -n "$PLAY_PID" ] && kill -INT -- "-$PLAY_PID" 2>/dev/null
    [ -n "$LOG_PID" ] && kill -INT -- "-$LOG_PID" 2>/dev/null
    kill -INT -- "-$SLAM_PID" 2>/dev/null
    for _ in $(seq 120); do
        kill -0 -- "-$SLAM_PID" 2>/dev/null || break
        sleep 0.5
    done
    for pid in $SLAM_PID $PLAY_PID $LOG_PID; do
        kill -KILL -- "-$pid" 2>/dev/null
    done
    if ! grep -q "Saving database/long-term memory...done" "$OUT/slam.log" 2>/dev/null; then
        echo "rtabmap did not log a finished database save; export skipped ($OUT/rtabmap.db may be incomplete)" | tee "$OUT/export.log"
    elif [ -z "$LOCALIZE_DB" ]; then
        rtabmap-export --poses --poses_format 10 --output_dir "$OUT" --output slam "$OUT/rtabmap.db" > "$OUT/export.log" 2>&1
        rtabmap-export --cloud --max_range 6 --voxel 0.02 --output_dir "$OUT" --output map "$OUT/rtabmap.db" >> "$OUT/export.log" 2>&1
    fi
    ls "$OUT" 2>/dev/null
    exit 0
}
trap stop INT TERM HUP
sleep 5
setsid ros2 bag play "$BAG" --topics "${TOPICS[@]}" --clock --qos-profile-overrides-path "$REPO/common/camera/bag_qos.yaml" \
    --rate "${RATE:-0.5}" > "$OUT/play.log" 2>&1 &
PLAY_PID=$!
wait "$PLAY_PID" || true
PLAY_PID=
sleep 5
stop
