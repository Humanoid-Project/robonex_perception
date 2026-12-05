#!/usr/bin/env bash
# Goal navigation on the real robot from this laptop: the D435i localizes in a copy of a saved RTAB-Map database
# (rtabmap/run_d435i.sh with LOCALIZE_DB, ROBOT=true) and common/nav/real_nav.py sends velocity commands to real/policy_nav.py
# over UDP. Prints the policy command to run by hand; never starts it. Ctrl-C stops the nav node first (stop burst), then
# the camera and RTAB-Map.
#   rtabmap/run_real_nav.sh <out_dir> <map.db> "<goals x,y;x,y>" [--host <orin ip>] [extra real_nav.py args...]
# Goals are in the map frame of <map.db>. MODE=color|stereo (default color, as the map was made); VIZ, RECORD (default
# false here: no camera bag; RECORD=true keeps one in <out_dir>/slam/bag) and
# CAMERA_PITCH_DEG go to run_d435i.sh; PRINT_POLICY=false skips the policy command, PRINT_ONLY=true prints it and exits;
# REAL_ROS_DOMAIN_ID (78) is the ROS domain, whatever the shell exports. NAV_MAX=vx,vy,wz adds --nav-max to the printed policy command. --host defaults to 127.0.0.1 (policy on this laptop).
# POLICY=<export folder name> under robonex_rl_lab/deploy/policies (the same name on the laptop and the Orin) is required
# for the printed policy command.
set -euo pipefail

OUT=$(realpath -m "$1")
DB=$2
GOALS=$3
shift 3
REPO=$(dirname "$(dirname "$(realpath "$0")")")
HOST=127.0.0.1
PORT=15800
NAV_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST=$2; shift 2 ;;
        --host=*) HOST=${1#--host=}; shift ;;
        --port) PORT=$2; shift 2 ;;
        --port=*) PORT=${1#--port=}; shift ;;
        *) NAV_ARGS+=("$1"); shift ;;
    esac
done
if [ ! -f "$DB" ]; then
    echo "$DB not found" >&2
    exit 1
fi
DB=$(realpath "$DB")
if [ -e "$OUT" ]; then
    echo "$OUT exists" >&2
    exit 1
fi
mkdir -p "$OUT"
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=${REAL_ROS_DOMAIN_ID:-78}
export ROS_LOCALHOST_ONLY=1
export FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE:-$REPO/common/camera/fastdds_large_shm.xml}

if [ "${PRINT_POLICY:-true}" = true ] && [ -z "${POLICY:-}" ]; then
    rmdir "$OUT" 2>/dev/null
    echo "POLICY=<export folder name under robonex_rl_lab/deploy/policies> is required (or PRINT_POLICY=false)" >&2
    exit 1
fi
print_policy() {
    echo "================ policy command (run it yourself; this script never starts it) ================"
    if [ "$HOST" = 127.0.0.1 ] || [ "$HOST" = localhost ]; then
        echo "On this laptop, in a second terminal:"
        echo "  cd $(dirname "$(dirname "$REPO")")/robonex_rl_lab/deploy && .venv/bin/python $REPO/real/policy_nav.py \\"
        echo "    --policy policies/$POLICY/policy.onnx --nav-port $PORT${NAV_MAX:+ --nav-max $NAV_MAX} --telemetry --log"
    else
        LAPTOP_IP=$(ip -4 route get "$HOST" 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p')
        echo "Copy real/ to the Orin once (or pull robonex_perception there):"
        echo "  ssh js@$HOST mkdir -p ~/humanoid_project/robonex_perception/slam/real && rsync -av $REPO/real/nav_udp.py \\"
        echo "    $REPO/real/policy_nav.py js@$HOST:~/humanoid_project/robonex_perception/slam/real/"
        echo "On the Orin, inside tmux:"
        echo "  cd ~/humanoid_project/robonex_rl_lab/deploy && .venv/bin/python ~/humanoid_project/robonex_perception/slam/real/policy_nav.py \\"
        echo "    --policy policies/$POLICY/policy.onnx --nav-bind 0.0.0.0 --nav-peer ${LAPTOP_IP:-<laptop ip>} \\"
        echo "    --nav-port $PORT${NAV_MAX:+ --nav-max $NAV_MAX} --telemetry --log"
    fi
    echo "Nav starts disarmed there: press n once the robot walks in place stably and the nav status here shows 'run';"
    echo "SPACE or any drive key takes over."
    echo "==============================================================================================="
}
[ "${PRINT_POLICY:-true}" = true ] && print_policy
if [ "${PRINT_ONLY:-false}" = true ]; then
    rmdir "$OUT" 2>/dev/null
    exit 0
fi

RECORD=${RECORD:-false} LOCALIZE_DB="$DB" ROBOT=true setsid "$REPO/rtabmap/run_d435i.sh" "$OUT/slam" "${MODE:-color}" > "$OUT/d435i.log" 2>&1 &
SLAM_PID=$!
setsid python3 "$REPO/common/nav/real_nav.py" --out "$OUT/nav" --goals="$GOALS" --host "$HOST" --port "$PORT" \
    "${NAV_ARGS[@]}" > "$OUT/nav.log" 2>&1 &
NAV_PID=$!
echo "$SLAM_PID $NAV_PID" > "$OUT/pids"
tail -n +1 -f --pid="$NAV_PID" "$OUT/nav.log" &

alive() {
    local state
    state=$(ps -o stat= -p "$1" 2>/dev/null) && [ "${state:0:1}" != Z ]
}

stop() {
    trap - INT TERM HUP
    set +e
    kill -TERM "$NAV_PID" 2>/dev/null
    echo "stopping the nav node..." 2>/dev/null
    for _ in $(seq 50); do alive "$NAV_PID" || break; sleep 0.2; done
    alive "$NAV_PID" && kill -KILL "$NAV_PID" 2>/dev/null
    kill -TERM "$SLAM_PID" 2>/dev/null
    echo "stopping camera and RTAB-Map..." 2>/dev/null
    for _ in $(seq 120); do alive "$SLAM_PID" || break; sleep 1; done
    rm -f "$OUT/pids"
    tail -2 "$OUT/nav.log" 2>/dev/null
    exit 0
}
trap stop INT TERM HUP
echo "localizing in a copy of $DB; nav log in $OUT/nav. Ctrl-C to stop."
while alive "$NAV_PID" && alive "$SLAM_PID"; do
    wait -n "$NAV_PID" "$SLAM_PID" 2>/dev/null || true
done
alive "$SLAM_PID" || echo "camera / RTAB-Map stopped (see $OUT/d435i.log); stopping nav" >&2
stop
