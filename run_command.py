"""Give the simulated Tello a plain-English command.

Run:  python run_command.py "find marker 3, then marker 1, then land on the pad"
Needs ANTHROPIC_API_KEY (for the plan) plus the Cyberwave settings in .env.
If the plan cannot be made or fails validation, nothing flies unless you confirm the default mission.
"""
import json
import sys
import time

from dotenv import load_dotenv

from run_sim import run_once
from scout.mission import Config
from scout.nl_plan import mission_from_text
from scout.sim_drone import SimTello


def main():
    load_dotenv(".env")
    command = " ".join(sys.argv[1:]) or "find marker 3, then marker 1, then land on the pad"
    cfg = Config()
    plan, reason = mission_from_text(command, set(cfg.targets))
    print(f'command: "{command}"\n{reason}')
    if plan:
        print(json.dumps(plan, indent=1))
    else:
        # A rejected plan must never silently become a different flight.
        try:
            answer = input("No valid plan. Fly the default search mission instead? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer != "y":
            print("Not flying.")
            return

    drone = SimTello(start_sim=True)
    try:
        r = run_once(drone, f"out/runs/{time.strftime('%Y%m%d-%H%M%S')}-cmd", cfg,
                     plan=plan, banner=f'> "{command}"')
    finally:
        drone.close()
    print(f"found {r['markers_found']}/{r['markers_total']} markers, landing error {r['landing_error_m']} m "
          f"({'on pad' if r['landed_on_pad'] else 'missed pad'}), {r['duration_s']} s")


if __name__ == "__main__":
    main()
