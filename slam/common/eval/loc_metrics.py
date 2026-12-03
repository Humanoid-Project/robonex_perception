"""Localization robustness of runs without ground truth (OpenLORIS-Scene style): time to first localization, the share
of the run with a usable pose, the share lost after the first fix, and pose jumps larger than 0.3 m / 20 deg beyond
what --max_speed / --max_yaw_rate allow between two samples (the first jump within --fix_window s of the first fix is
reported as the first-fix step, not as a jump). Times count from the first row of the file (nav_log: real_nav start;
log_localization: the first message, not the bag start). Inputs:
  real_nav nav_log.csv (up to the first shutdown tick): usable = localized, odometry not lost, a pose no older than
  --max_pose_age s (wall-clock age: replays below rate 1 need a larger value);
  rtabmap/log_localization.py CSV: usable for --delta s (OpenLORIS delta; 1.5 s by default, since RTAB-Map publishes
  at 1 Hz) after each /localization_pose with cov_xx < 9999; it cannot see an odometry loss that leaves
  /localization_pose frozen with a small covariance.

    python3 common/eval/loc_metrics.py <csv> [<csv> ...] [--json <out.json>]
"""

import argparse
import csv
import json
import math
import pathlib

import numpy as np

LOST_COV = 9999.0


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def read_nav_log(rows, max_pose_age):
    end = next((i for i, r in enumerate(rows) if r.get("gate") == "shutdown"), len(rows) - 1)
    rows = rows[:end + 1]
    t = np.array([float(r["t_ros"]) for r in rows])
    has_pose = np.array([r["x"] != "" for r in rows])
    age = np.array([float(r["pose_age"]) if r["pose_age"] != "" else math.inf for r in rows])
    usable = (np.array([r["localized"] == "1" for r in rows]) & np.array([r["odom_lost"] == "0" for r in rows])
              & has_pose & (age <= max_pose_age))
    loc = np.array([r["localized"] == "1" for r in rows])
    t_fix = float(t[np.argmax(loc)]) if loc.any() else None
    poses, last = [], None
    for r in rows:
        if r["x"] != "" and r["pose_stamp"] != last:
            poses.append((float(r["pose_stamp"]), float(r["x"]), float(r["y"]), float(r["yaw_deg"])))
            last = r["pose_stamp"]
    intervals = [(t[i], t[i + 1]) for i in range(len(t) - 1) if usable[i]]
    gate_jumps = max(int(r["jumps"]) for r in rows) if "jumps" in rows[0] else None
    return t[0], t[-1], t_fix, intervals, np.array(poses).reshape(-1, 4), gate_jumps


def read_loc_csv(rows, delta):
    t_all = [float(r["t"]) for r in rows]
    t_min, t_end = min(t_all), max(t_all)
    pose_rows = [r for r in rows if r["kind"] == "pose"]
    poses = np.array([(float(r["t"]), float(r["x"]), float(r["y"]), float(r["yaw_deg"])) for r in pose_rows])
    good = np.array([float(r["cov_xx"]) < LOST_COV for r in pose_rows], dtype=bool)
    t_good = poses[good, 0] if len(poses) else np.zeros(0)
    t_fix = float(t_good[0]) if len(t_good) else None
    intervals = [(g, min(g + delta, t_end)) for g in t_good]
    keep = good.copy()
    if good.any() and np.argmax(good) > 0:
        keep[np.argmax(good) - 1] = True
    return t_min, t_end, t_fix, intervals, poses[keep].reshape(-1, 4) if len(poses) else poses.reshape(-1, 4), None


def covered(intervals, lo, hi):
    total, end = 0.0, lo
    for a, b in sorted(intervals):
        a, b = max(a, end), min(b, hi)
        if b > a:
            total += b - a
            end = b
    return total


def lost_episodes(intervals, lo, hi, min_gap=0.01):
    gaps, end = [], lo
    for a, b in sorted(intervals):
        if a > end + min_gap and a <= hi:
            gaps.append(a - end)
        end = max(end, b)
    if hi > end + min_gap:
        gaps.append(hi - end)
    return gaps


def jumps(poses, max_jump, max_jump_deg, max_speed, max_yaw_rate):
    out = []
    for prev, cur in zip(poses[:-1], poses[1:]):
        dt = cur[0] - prev[0]
        if dt <= 0:
            continue
        d = math.hypot(cur[1] - prev[1], cur[2] - prev[2])
        dyaw = abs(wrap_deg(cur[3] - prev[3]))
        if d > max_jump + max_speed * dt or dyaw > max_jump_deg + max_yaw_rate * dt:
            out.append((float(cur[0]), d, dyaw))
    return out


def metrics(path, args):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    if "localized" in rows[0]:
        kind, data = "nav_log", read_nav_log(rows, args.max_pose_age)
    elif "kind" in rows[0]:
        kind, data = "log_localization", read_loc_csv(rows, args.delta)
    else:
        raise SystemExit(f"{path}: neither a nav_log.csv nor a log_localization.py CSV")
    t_min, t_end, t_fix, intervals, poses, gate_jumps = data
    duration = t_end - t_min
    all_jumps = jumps(poses, args.max_jump, args.max_jump_deg, args.max_speed, args.max_yaw_rate)
    result = {"file": str(path), "format": kind, "duration_s": round(duration, 3),
              "time_to_first_loc_s": None, "reloc_score": 0.0,
              "localized_frac": round(covered(intervals, t_min, t_end) / duration, 4) if duration > 0 else 0.0,
              "lost_frac_after_fix": None, "lost_episodes": None, "longest_lost_s": None,
              "first_fix_step_m": None, "first_fix_step_deg": None, "jumps": None, "jumps_before_fix": None,
              "gate_jumps": gate_jumps}
    if t_fix is not None:
        after = t_end - t_fix
        gaps = lost_episodes(intervals, t_fix, t_end)
        fix = [j for j in all_jumps if t_fix <= j[0] <= t_fix + args.fix_window][:1]
        later = [j for j in all_jumps if j[0] >= t_fix and j not in fix]
        result.update({
            "time_to_first_loc_s": round(t_fix - t_min, 3),
            "reloc_score": round(math.exp(-(t_fix - t_min) / 60.0), 4),
            "lost_frac_after_fix": round(1.0 - covered(intervals, t_fix, t_end) / after, 4) if after > 0 else 0.0,
            "lost_episodes": len(gaps),
            "longest_lost_s": round(max(gaps), 3) if gaps else 0.0,
            "first_fix_step_m": round(fix[0][1], 3) if fix else None,
            "first_fix_step_deg": round(fix[0][2], 1) if fix else None,
            "jumps": len(later),
            "jumps_before_fix": sum(j[0] < t_fix for j in all_jumps),
            "jump_list": [{"t_s": round(j[0] - t_min, 3), "m": round(j[1], 3), "deg": round(j[2], 1)} for j in later],
        })
    return result


COLUMNS = ["format", "duration_s", "time_to_first_loc_s", "localized_frac", "lost_frac_after_fix", "lost_episodes",
           "longest_lost_s", "first_fix_step_m", "first_fix_step_deg", "jumps", "gate_jumps"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=pathlib.Path, nargs="+")
    ap.add_argument("--json", type=pathlib.Path, default=None)
    ap.add_argument("--max_pose_age", type=float, default=0.3, help="nav_log: older poses count as lost [s]")
    ap.add_argument("--delta", type=float, default=1.5,
                    help="log_localization: a good pose counts for this long [s] (> the 1 Hz map update period)")
    ap.add_argument("--max_jump", type=float, default=0.3)
    ap.add_argument("--max_jump_deg", type=float, default=20.0)
    ap.add_argument("--max_speed", type=float, default=0.5, help="motion allowed between two pose samples [m/s]")
    ap.add_argument("--max_yaw_rate", type=float, default=30.0, help="rotation allowed between two samples [deg/s]")
    ap.add_argument("--fix_window", type=float, default=5.0, help="first-fix step search window after the fix [s]")
    args = ap.parse_args(argv)
    results = [metrics(p, args) for p in args.csv]
    print("| run | " + " | ".join(COLUMNS) + " |")
    print("|---" * (len(COLUMNS) + 1) + "|")
    for r in results:
        parent = pathlib.Path(r["file"]).parent
        name = parent.parent.name if parent.name == "nav" else parent.name
        print(f"| {name} | " + " | ".join("—" if r[c] is None else str(r[c]) for c in COLUMNS) + " |")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
