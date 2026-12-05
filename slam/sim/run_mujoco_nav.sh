#!/usr/bin/env bash
# MuJoCo closed-loop goal navigation with a deploy export (CPU, nice 19, one run at a time): ideal pose, SLAM-like pose,
# watchdog (sender stops mid-run), relocalization jump. Each run writes trajectory.csv, summary.json, top_view.png.
#   sim/run_mujoco_nav.sh <out_root> ["<goals>"] [extra sim/mujoco_nav.py args...]
# POLICY=<export>/policy.onnx is required (any schema-5 export; checked against its manifest). DEPLOY=<robonex_rl_lab>/deploy
# (default next to this repo; its .venv runs the sim). RUNS="ideal_d0 slam_d0 ..." picks runs.
set -euo pipefail

OUT=$(realpath -m "$1")
GOALS=${2:-"4,0;4,-2;0,0"}
shift $(( $# >= 2 ? 2 : 1 ))
REPO=$(dirname "$(dirname "$(realpath "$0")")")
ROOT=$(dirname "$(dirname "$REPO")")
DEPLOY=$(realpath -m "${DEPLOY:-$ROOT/robonex_rl_lab/deploy}")
PY=$DEPLOY/.venv/bin/python
if [ -z "${POLICY:-}" ]; then
    echo "POLICY=<export>/policy.onnx is required" >&2
    exit 2
fi
POLICY=$(realpath "$POLICY")
export CUDA_VISIBLE_DEVICES=
SLAM="--pose_rate 10 --pose_delay 0.1 --pose_noise 0.02 --pose_noise_deg 1"
declare -A ARGS=(
    [ideal_d0]="--pose_rate 0 --obs_delay 0"
    [ideal_d1]="--pose_rate 0 --obs_delay 1"
    [slam_d0]="$SLAM --obs_delay 0 --seed 1"
    [slam_d1]="$SLAM --obs_delay 1 --seed 1"
    [slam_d0_s2]="$SLAM --obs_delay 0 --seed 2"
    [slam_d0_s3]="$SLAM --obs_delay 0 --seed 3"
    [watchdog_d0]="--pose_rate 0 --obs_delay 0 --drop 12,22"
    [sender_dead_d0]="--pose_rate 0 --obs_delay 0 --drop 12,1000 --duration 40"
    [jump_d0]="$SLAM --obs_delay 0 --seed 1 --jump 30,0.5,0,0"
)
RUNS=${RUNS:-"ideal_d0 ideal_d1 slam_d0 slam_d1 slam_d0_s2 slam_d0_s3 watchdog_d0 sender_dead_d0 jump_d0"}
mkdir -p "$OUT"
INTERRUPTED=false
CHILD=
interrupt() {
    INTERRUPTED=true
    if [ -n "$CHILD" ]; then
        kill -TERM "$CHILD" 2>/dev/null || true
    fi
}
trap interrupt INT TERM
WORST=0
for run in $RUNS; do
    echo "== $run"
    nice -n 19 timeout 900 "$PY" "$REPO/sim/mujoco_nav.py" --out "$OUT/$run" --policy "$POLICY" --deploy "$DEPLOY" --goals "$GOALS" \
        ${ARGS[$run]} "$@" > "$OUT/$run.log" 2>&1 &
    CHILD=$!
    while :; do
        STATUS=0
        wait "$CHILD" || STATUS=$?
        kill -0 "$CHILD" 2>/dev/null || break
    done
    CHILD=
    tail -n 4 "$OUT/$run.log"
    if $INTERRUPTED; then
        echo "interrupted during $run; skipping the remaining runs"
        WORST=130
        break
    fi
    if [ "$STATUS" -ne 0 ]; then
        echo "run exit status $STATUS: $run"
        if [ "$STATUS" -gt "$WORST" ]; then
            WORST=$STATUS
        fi
    fi
    if ! python3 "$REPO/sim/mujoco_nav.py" --plot "$OUT/$run" > /dev/null; then
        echo "plot failed: $run"
        if [ "$WORST" -eq 0 ]; then
            WORST=1
        fi
    fi
done
exit "$WORST"
