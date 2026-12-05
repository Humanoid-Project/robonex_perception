#!/usr/bin/env bash
# Office goal navigation, policy on this laptop: rtabmap/run_real_nav.sh with the office map and the first-test limits
# filled in; go needs POLICY=<export folder name under robonex_rl_lab/deploy/policies> for the printed policy command.
#   CAMERA_PITCH_DEG=<deg> rtabmap/run_office_nav.sh pose
#       localize only and print the pose at 2 Hz (to read waypoints); commands go to an unused port (15999)
#   CAMERA_PITCH_DEG=<deg> rtabmap/run_office_nav.sh dry ["<x,y;x,y>"]
#       dry run: localize and compute the commands for the goals (common/nav/office_goal.sh x y replaces the goal) but send them to
#       the unused port 15999, so no policy can receive them; FENCE optional
#   CAMERA_PITCH_DEG=<deg> FENCE=xmin,xmax,ymin,ymax rtabmap/run_office_nav.sh go "<x,y;x,y>" [extra real_nav.py args]
# MAP (default data/maps/rtabmap/office/rtabmap.db); SPEED=first (default: 0.15 m/s, 0.15 rad/s) or normal (nav
# defaults 0.25 m/s, limits 0.30/0.10/0.20); SPEED=first also prints --nav-max 0.15,0.10,0.15 in the policy command so
# the robot side enforces the same limits. Output in data/runs/real/<time>_rtabmap_<pose|go>. Never starts the policy.
# ROS_DOMAIN_ID is OFFICE_ROS_DOMAIN_ID (78), not the shell's, so office_gui.sh and office_goal.sh always find it.
set -euo pipefail

REPO=$(dirname "$(dirname "$(realpath "$0")")")
CMD=${1:-}
MAP=${MAP:-$REPO/data/maps/rtabmap/office/rtabmap.db}
if [ -z "${CAMERA_PITCH_DEG:-}" ]; then
    echo "set CAMERA_PITCH_DEG (measured D435i pitch on the head, nose down, degrees)" >&2
    exit 1
fi
export CAMERA_PITCH_DEG
export REAL_ROS_DOMAIN_ID=${OFFICE_ROS_DOMAIN_ID:-78}
export ROS_DOMAIN_ID=$REAL_ROS_DOMAIN_ID
STAMP=$(date '+%Y-%m-%d_%H-%M-%S')

case "$CMD" in
    pose)
        PRINT_POLICY=false exec "$REPO/rtabmap/run_real_nav.sh" "$REPO/data/runs/real/${STAMP}_rtabmap_pose" "$MAP" "" --port 15999 \
            --goal_topic /goal_pose --goal_replace
        ;;
    dry)
        GOALS=${2:-}
        case "${SPEED:-first}" in
            first) LIMITS=(--max_cmd 0.15,0.10,0.15 --v_max 0.15 --v_min 0.08 --w_max 0.15) ;;
            normal) LIMITS=() ;;
            *) echo "SPEED is first or normal" >&2; exit 1 ;;
        esac
        FENCE_ARGS=()
        [ -n "${FENCE:-}" ] && FENCE_ARGS=(--fence="$FENCE")
        PRINT_POLICY=false exec "$REPO/rtabmap/run_real_nav.sh" "$REPO/data/runs/real/${STAMP}_rtabmap_dry" "$MAP" "$GOALS" \
            --port 15999 --goal_topic /goal_pose --goal_replace "${FENCE_ARGS[@]}" "${LIMITS[@]}"
        ;;
    go)
        GOALS=${2:-}
        if [ -z "$GOALS" ]; then
            echo "give goals: rtabmap/run_office_nav.sh go \"x,y;x,y\"" >&2
            exit 1
        fi
        if [ -z "${FENCE:-}" ]; then
            echo "set FENCE=xmin,xmax,ymin,ymax (map frame, metres) around the walk" >&2
            exit 1
        fi
        if [ -z "${POLICY:-}" ]; then
            echo "set POLICY=<export folder name under robonex_rl_lab/deploy/policies>" >&2
            exit 1
        fi
        shift 2
        case "${SPEED:-first}" in
            first) LIMITS=(--max_cmd 0.15,0.10,0.15 --v_max 0.15 --v_min 0.08 --w_max 0.15)
                   export NAV_MAX=0.15,0.10,0.15 ;;
            normal) LIMITS=() ;;
            *) echo "SPEED is first or normal" >&2; exit 1 ;;
        esac
        exec "$REPO/rtabmap/run_real_nav.sh" "$REPO/data/runs/real/${STAMP}_rtabmap_go" "$MAP" "$GOALS" \
            --fence="$FENCE" "${LIMITS[@]}" "$@"
        ;;
    *)
        sed -n 2,13p "$0" >&2
        exit 1
        ;;
esac
