"""Run Tello Scout on a real DJI Tello.

SAFETY: fly in an empty room, away from people, faces and anything fragile.
Keys (click the video window first):
    q  = stop the mission and LAND now
    e  = EMERGENCY: motors off immediately (the drone drops). Only if it is about to hit something.
Ctrl+C in the terminal also lands. The mission gives up after 3 minutes.

Run, after joining the Tello's Wi-Fi:
    python run_tello.py --calibrate      # no flight: measure the camera focal length
    python run_tello.py --single         # first flight: take off, find one marker, centre on it, land
    python run_tello.py                  # full mission
"""
import argparse
import math
import os
import time

import cv2

from scout import vision
from scout.mission import Config, Mission
from scout.tello_drone import RealTello


class StopMission(Exception):
    pass


def make_viewer(drone, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    count = [0]

    def on_frame(img):
        count[0] += 1
        cv2.imwrite(os.path.join(run_dir, f"frame_{count[0]:04d}.jpg"), img)
        cv2.imshow("Tello Scout (q = land, e = emergency)", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("e"):
            drone.emergency()
            raise StopMission("emergency stop")
        if key == ord("q"):
            raise StopMission("q pressed")

    return on_frame


def calibrate(drone, marker_size_m):
    """Hold a marker flat-on to the camera at a measured distance; prints the focal length."""
    distance = float(input("Distance from camera to marker in metres (measure it): "))
    while True:
        img = drone.frame()
        dets = vision.detect(img)
        cv2.imshow("calibrate (press c to capture, q to quit)", vision.annotate(img, dets, drone.camera))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            return
        if key == ord("c") and dets:
            f = dets[0].side_px * distance / marker_size_m
            print(f"focal length ~= {f:.0f} px   ->   python run_tello.py --focal {f:.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true", help="take off, centre on one marker, land")
    ap.add_argument("--calibrate", action="store_true", help="no flight: measure the camera focal length")
    ap.add_argument("--focal", type=float, help="camera focal length in pixels (from --calibrate)")
    ap.add_argument("--marker-size", type=float, default=0.15, help="printed marker side in metres")
    args = ap.parse_args()

    cfg = Config(
        marker_size_m=args.marker_size,
        standoff_m=1.0,
        min_step_m=0.20,      # Tello minimum move
        max_step_m=0.6,       # small steps indoors
        max_mission_s=180,
    )
    drone = RealTello(focal_px=args.focal)
    run_dir = f"out/tello/{time.strftime('%Y%m%d-%H%M%S')}"
    try:
        if args.calibrate:
            calibrate(drone, args.marker_size)
            return
        mission = Mission(drone, cfg, on_frame=make_viewer(drone, run_dir))
        if args.single:
            mission.log("takeoff")
            drone.takeoff()
            try:
                turned = 0.0
                while turned < 2 * math.pi and not mission.out_of_time():
                    dets = [d for d in mission.look("searching") if d.marker_id in cfg.targets]
                    if dets:
                        det = mission.centre_on(dets[0].marker_id)
                        if det is not None:
                            dist = vision.wall_distance_m(det, drone.camera, cfg.marker_size_m)
                            mission.log(f"centred on marker {det.marker_id}, about {dist:.2f} m away")
                            time.sleep(2)
                        break
                    mission.turn(cfg.scan_step_rad)
                    turned += cfg.scan_step_rad
            finally:
                mission.log("landing")
                drone.land()
        else:
            result = mission.run()
            print(f"found {sorted(result.found)}; flew to pad: {result.flew_to_pad}")
    except (StopMission, KeyboardInterrupt) as e:
        print(f"stopping: {e!r} -> landing")
        try:
            drone.land()
        except Exception:
            pass
    finally:
        cv2.destroyAllWindows()
        drone.close()


if __name__ == "__main__":
    main()
