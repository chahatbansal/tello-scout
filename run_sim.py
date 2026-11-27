"""Run the Tello Scout mission in Cyberwave's MuJoCo simulation and score it.

Run:  python run_sim.py            (one run)
      python run_sim.py --runs 3   (several runs, then a summary)
Needs .env with CYBERWAVE_API_KEY, CYBERWAVE_ENVIRONMENT_ID, TELLO_TWIN_ID,
and the scene from setup_scene.py.
"""
import argparse
import json
import math
import os
import time

import cv2
from dotenv import load_dotenv

from scout.mission import Config, Mission
from scout.sim_drone import SimTello

PAD_TOLERANCE_M = 0.20  # count a landing as "on the pad" if the drone is within 20 cm of its centre


def score(result, truth, cfg, plan_ids=None):
    """Compare what the drone logged with where Cyberwave says things really are."""
    markers = {}
    wanted = cfg.targets if plan_ids is None else plan_ids
    for mid in wanted:
        s = result.found.get(mid)
        if s is None:
            markers[mid] = {"found": False}
            continue
        tx, ty = truth[mid]
        markers[mid] = {"found": True, "position_error_m": round(math.dist(s.est_xy, (tx, ty)), 3)}
    px, py = truth[cfg.pad_id]
    fx, fy, fz = result.final_pose[:3]
    pad_err = math.dist((fx, fy), (px, py))
    # Near the pad is not enough: it must be on the ground (not below it) and have stopped moving.
    touched_down = -0.05 < fz < 0.15 and result.settled
    return {
        "markers_found": sum(m["found"] for m in markers.values()),
        "markers_total": len(wanted),
        "markers": markers,
        "landing_error_m": round(pad_err, 3),
        "final_height_m": round(fz, 3),
        "settled": result.settled,
        "landed_on_pad": pad_err <= PAD_TOLERANCE_M and touched_down,
        "ground_truth": {str(k): v for k, v in truth.items()},  # scene as it was for this run
        "duration_s": round(result.duration_s, 1),
    }


def run_once(drone, run_dir, cfg, plan=None, banner=""):
    os.makedirs(run_dir, exist_ok=True)
    frames = []

    def on_frame(img):
        frames.append(img)
        cv2.imwrite(os.path.join(run_dir, f"frame_{len(frames):04d}.jpg"), img)

    mission = Mission(drone, cfg, on_frame=on_frame)
    mission.banner = banner
    result = mission.run(plan)
    plan_ids = None if plan is None else [s["marker_id"] for s in plan["steps"] if s["action"] == "centre_on"]
    report = score(result, drone.ground_truth(), cfg, plan_ids)
    report["log"] = result.log
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--keep-sim", action="store_true", help="do not stop the simulation at the end")
    args = ap.parse_args()

    load_dotenv(".env")
    cfg = Config()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    reports = []
    for i in range(args.runs):
        drone = SimTello(start_sim=True)  # fresh sim each run: the drone starts back at the origin
        try:
            r = run_once(drone, f"out/runs/{stamp}/run{i + 1}", cfg)
        finally:
            drone.close(stop_sim=not args.keep_sim or i < args.runs - 1)
        reports.append(r)
        print(f"run {i + 1}: found {r['markers_found']}/{r['markers_total']} markers, "
              f"landing error {r['landing_error_m']} m ({'on pad' if r['landed_on_pad'] else 'missed pad'}), "
              f"{r['duration_s']} s")

    if args.runs > 1:
        found = sum(r["markers_found"] for r in reports)
        total = sum(r["markers_total"] for r in reports)
        pads = sum(r["landed_on_pad"] for r in reports)
        print(f"\nSUMMARY over {args.runs} runs: markers {found}/{total}, landed on pad {pads}/{args.runs}")
        with open(f"out/runs/{stamp}/summary.json", "w") as f:
            json.dump({"runs": reports, "markers": f"{found}/{total}", "pad": f"{pads}/{args.runs}"}, f, indent=2)


if __name__ == "__main__":
    main()
