"""Marked-floor check without ground truth (skeleton): taped floor marks, visits to them, and per-visit errors.
marks.csv: mark,x,y (taped positions in metres, any frame). visits.csv: mark,x,y (estimated map positions) or
mark,t_start,t_end (standing on the mark; the position is the median of --traj TUM poses in that window).
The mean visit position of each mark is fitted to the taped marks with a 2D rigid transform (>= 2 marks), then:
per visit, the error to its taped mark; per mark, repeatability l_mean + 3 * S_l of the visits' distances to their mean
(ISO 9283 form, >= 2 visits); per mark pair, estimated vs taped distance (scale error).

    python3 common/eval/marks.py <marks.csv> <visits.csv> [--traj <tum.txt>] [--out <dir>]
"""

import argparse
import csv
import itertools
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_traj import load_tum, umeyama  # noqa: E402


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def visit_positions(visits, traj=None):
    out = []
    for v in visits:
        if v.get("x", "") != "":
            out.append((v["mark"], float(v["x"]), float(v["y"])))
            continue
        if traj is None:
            raise ValueError(f"visit of mark {v['mark']} has no x, y and no --traj was given")
        t, pos, _ = traj
        sel = (t >= float(v["t_start"])) & (t <= float(v["t_end"]))
        if not sel.any():
            raise ValueError(f"no trajectory pose in the visit window of mark {v['mark']}")
        out.append((v["mark"], *np.median(pos[sel, :2], axis=0)))
    return out


def evaluate(marks, visits):
    taped = {m["mark"]: np.array([float(m["x"]), float(m["y"])]) for m in marks}
    names = [n for n in taped if any(v[0] == n for v in visits)]
    if len(names) < 2:
        raise ValueError("visits to at least 2 taped marks are needed for the alignment")
    est = {n: np.array([v[1:] for v in visits if v[0] == n]) for n in names}
    mean = {n: est[n].mean(0) for n in names}
    rot, trans = umeyama(np.array([mean[n] for n in names]), np.array([taped[n] for n in names]))
    table = []
    for i, (name, x, y) in enumerate(visits):
        if name not in taped:
            continue
        aligned = rot @ np.array([x, y]) + trans
        table.append({"visit": i, "mark": name, "x": x, "y": y, "aligned_x": float(aligned[0]),
                      "aligned_y": float(aligned[1]), "error_m": float(np.linalg.norm(aligned - taped[name]))})
    per_mark = []
    for n in names:
        dist = np.linalg.norm(est[n] - mean[n], axis=1)
        errs = [r["error_m"] for r in table if r["mark"] == n]
        per_mark.append({"mark": n, "visits": int(len(dist)), "mean_error_m": float(np.mean(errs)),
                         "repeatability_m": float(dist.mean() + 3 * dist.std(ddof=1)) if len(dist) > 1 else None})
    pairs = []
    for a, b in itertools.combinations(names, 2):
        d_tape = float(np.linalg.norm(taped[a] - taped[b]))
        d_est = float(np.linalg.norm(mean[a] - mean[b]))
        pairs.append({"a": a, "b": b, "taped_m": d_tape, "estimated_m": d_est,
                      "scale_error_pct": 100 * (d_est - d_tape) / d_tape if d_tape > 0 else None})
    return {"visits": table, "marks": per_mark, "pairs": pairs}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("marks", type=pathlib.Path)
    ap.add_argument("visits", type=pathlib.Path)
    ap.add_argument("--traj", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    traj = load_tum(args.traj) if args.traj else None
    result = evaluate(read_csv(args.marks), visit_positions(read_csv(args.visits), traj))
    print("| visit | mark | aligned x | aligned y | error [m] |\n|---|---|---|---|---|")
    for r in result["visits"]:
        print(f"| {r['visit']} | {r['mark']} | {r['aligned_x']:.3f} | {r['aligned_y']:.3f} | {r['error_m']:.3f} |")
    for m in result["marks"]:
        rp = "—" if m["repeatability_m"] is None else f"{m['repeatability_m']:.3f}"
        print(f"mark {m['mark']}: {m['visits']} visits, mean error {m['mean_error_m']:.3f} m, repeatability {rp} m")
    for p in result["pairs"]:
        print(f"{p['a']}-{p['b']}: taped {p['taped_m']:.3f} m, estimated {p['estimated_m']:.3f} m, "
              f"scale error {p['scale_error_pct']:+.2f} %")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "marks.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
