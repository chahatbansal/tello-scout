"""Decision: the Tello Scout mission, written once and run on any drone backend.

A backend (sim or real) only has to provide:
    takeoff(), land(), turn(rad)  (+ = left/counter-clockwise),
    forward(m)  (- = backwards), frame() -> image, pose() -> (x, y, z, yaw) or None,
    camera: vision.Camera, hover_height_m: float

Mission:  take off -> scan by turning in place -> for each new marker:
          centre on it (P-controller on yaw) -> approach to a stand-off distance
          (P-controller on range) -> log its ID and estimated position -> fly back
          -> after a full turn, find the landing pad -> centre -> fly to it -> land.
"""
from dataclasses import dataclass, field
import math
import time

from . import vision


@dataclass
class Config:
    targets: tuple = (1, 2, 3, 4)  # marker IDs to find
    pad_id: int = 0                # landing-pad marker ID
    marker_size_m: float = 0.30    # printed side length of the wall markers
    scan_step_rad: float = math.radians(30)
    # Centring (P-controller on yaw)
    yaw_kp: float = 0.8   # < 1 so centring undershoots instead of overshooting
    yaw_tolerance_rad: float = math.radians(2.0)
    yaw_min_step_rad: float = math.radians(1.0)
    yaw_max_step_rad: float = math.radians(35)
    max_centre_iters: int = 6
    # Approach (P-controller on range)
    standoff_m: float = 1.2
    range_kp: float = 0.8
    range_tolerance_m: float = 0.15
    max_step_m: float = 1.0
    min_step_m: float = 0.0        # the real Tello cannot move less than 0.20 m
    max_approach_iters: int = 4
    max_mission_s: float = 600
    max_pad_range_m: float = 4.0   # near the horizon, tiny pixel errors mean huge distances: don't trust them


@dataclass
class Sighting:
    marker_id: int
    distance_m: float
    est_xy: tuple        # where we think the marker is, in the world frame
    drone_pose: tuple    # (x, y, z, yaw) when it was logged
    time_s: float


@dataclass
class Result:
    found: dict = field(default_factory=dict)  # marker_id -> Sighting
    flew_to_pad: bool = False
    pad_seen: bool = False
    final_pose: tuple = None
    settled: bool = False
    duration_s: float = 0.0
    log: list = field(default_factory=list)


class Mission:
    def __init__(self, drone, cfg=Config(), on_frame=None, log=print):
        self.d = drone
        self.cfg = cfg
        self.cam = drone.camera
        self.on_frame = on_frame or (lambda img: None)  # receives annotated frames (video)
        self._log = log
        self.result = Result()
        # Dead-reckoning odometry, used when the backend cannot report its pose.
        self.odom = [0.0, 0.0, 0.0]  # x, y, yaw
        self.t0 = time.time()
        self.banner = ""  # optional extra line on the video (e.g. the typed command)
        self.pad_heading = None  # world yaw at which the pad was last seen (remembered during the search)

    # ---------- small helpers ----------
    def log(self, msg):
        line = f"[{time.time() - self.t0:6.1f}s] {msg}"
        self.result.log.append(line)
        self._log(line)

    def pose(self):
        p = self.d.pose()
        if p is not None:
            return p
        x, y, yaw = self.odom
        return (x, y, self.d.hover_height_m, yaw)

    def turn(self, rad):
        self.d.turn(rad)
        self.odom[2] += rad

    def forward(self, m):
        self.d.forward(m)
        self.odom[0] += m * math.cos(self.odom[2])
        self.odom[1] += m * math.sin(self.odom[2])

    def look(self, status=""):
        """Grab a frame, detect markers, and send an annotated copy to the video."""
        img = self.d.frame()
        dets = vision.detect(img)
        for d in dets:
            if d.marker_id == self.cfg.pad_id:  # remember where the pad is, to go straight back to it later
                self.pad_heading = self.odom[2] + vision.bearing_rad(d, self.cam)
        found = sorted(self.result.found)
        lines = [f"TELLO SCOUT  {status}", f"found: {found if found else '-'}"]
        if self.banner:
            lines.insert(0, self.banner)
        self.on_frame(vision.annotate(img, dets, self.cam, lines))
        return dets

    def out_of_time(self):
        return time.time() - self.t0 > self.cfg.max_mission_s

    # ---------- behaviours ----------
    def centre_on(self, marker_id):
        """P-controller on yaw: turn by a fraction of the angle error until centred."""
        c = self.cfg
        for _ in range(c.max_centre_iters):
            det = next((d for d in self.look(f"centring on {marker_id}") if d.marker_id == marker_id), None)
            if det is None:
                self.log(f"lost marker {marker_id} while centring")
                return None
            err = vision.bearing_rad(det, self.cam)
            if abs(err) < c.yaw_tolerance_rad:
                return det
            step = max(-c.yaw_max_step_rad, min(c.yaw_max_step_rad, c.yaw_kp * err))
            if abs(step) < c.yaw_min_step_rad:
                step = math.copysign(c.yaw_min_step_rad, step)
            self.turn(step)
        self.log(f"marker {marker_id}: not centred after {c.max_centre_iters} tries, using last view")
        return det

    def visit(self, marker_id):
        """Centre on a marker, approach it, log it, and fly back to the scan point."""
        c = self.cfg
        travelled = 0.0
        det = None
        for _ in range(c.max_approach_iters):
            det = self.centre_on(marker_id)
            if det is None:
                break
            dist = vision.wall_distance_m(det, self.cam, c.marker_size_m)
            err = dist - c.standoff_m
            if abs(err) < c.range_tolerance_m:
                break
            step = max(-c.max_step_m, min(c.max_step_m, c.range_kp * err))
            if abs(step) < c.min_step_m:
                break
            self.forward(step)
            travelled += step

        if det is not None:
            dist = vision.wall_distance_m(det, self.cam, c.marker_size_m)
            x, y, z, yaw = self.pose()
            heading = yaw + vision.bearing_rad(det, self.cam)
            est = (x + dist * math.cos(heading), y + dist * math.sin(heading))
            self.result.found[marker_id] = Sighting(marker_id, dist, est, (x, y, z, yaw), time.time() - self.t0)
            self.log(f"FOUND marker {marker_id}: {dist:.2f} m away, estimated at ({est[0]:.2f}, {est[1]:.2f})")
            self.look(f"logged marker {marker_id}")

        if abs(travelled) > 1e-3:
            self.forward(-travelled)  # back to where the scan was, so the search pattern stays valid

    def search(self):
        """Turn in place in fixed steps; visit any target marker we have not logged yet."""
        c = self.cfg
        turned = 0.0
        while turned < 2 * math.pi + c.scan_step_rad / 2 and not self.out_of_time():
            todo = [m for m in c.targets if m not in self.result.found]
            if not todo:
                break
            dets = [d for d in self.look("searching") if d.marker_id in todo]
            if dets:
                # Visit the one closest to the centre of the image first.
                nearest = min(dets, key=lambda d: abs(vision.bearing_rad(d, self.cam)))
                yaw_before = self.odom[2]
                self.visit(nearest.marker_id)
                turned += self.odom[2] - yaw_before  # centring turns count towards the full circle
                continue
            self.turn(c.scan_step_rad)
            turned += c.scan_step_rad

    def land_on_pad(self):
        """Find the pad on the floor, face it, fly the floor distance, land."""
        c = self.cfg
        if self.pad_heading is not None:
            # Seen during the search: turn straight towards it (shortest way round).
            diff = (self.pad_heading - self.odom[2] + math.pi) % (2 * math.pi) - math.pi
            self.log(f"pad seen earlier: turning {math.degrees(diff):.0f} deg towards it")
            self.turn(diff)
        turned = 0.0
        while turned < 2 * math.pi and not self.out_of_time():
            pad = next((d for d in self.look("looking for pad") if d.marker_id == c.pad_id), None)
            if pad is not None:
                self.result.pad_seen = True
                break
            self.turn(c.scan_step_rad)
            turned += c.scan_step_rad
        else:
            self.log("pad not found: landing where I am")
            return False

        # Face the pad (same yaw P-controller as for wall markers).
        pad = self.centre_on(c.pad_id) or pad
        dist = vision.floor_distance_m(pad, self.cam, self.pose()[2])
        if dist is None or dist > self.cfg.max_pad_range_m:
            self.log(f"pad range {dist} is not trustworthy (none, or over {self.cfg.max_pad_range_m} m): landing where I am")
            return False
        self.log(f"pad is {dist:.2f} m ahead: flying over it")
        self.forward(dist)
        return True

    def find_and_visit(self, marker_id):
        """Turn in place until `marker_id` is in view (at most one full turn), then visit it."""
        turned = 0.0
        while turned < 2 * math.pi and not self.out_of_time():
            if any(d.marker_id == marker_id for d in self.look(f"looking for {marker_id}")):
                self.visit(marker_id)
                return marker_id in self.result.found
            self.turn(self.cfg.scan_step_rad)
            turned += self.cfg.scan_step_rad
        self.log(f"marker {marker_id} not found after a full turn")
        return False

    def run(self, plan=None):
        """Fly the default mission, or a validated plan from scout.nl_plan."""
        self.log("takeoff")
        self.d.takeoff()
        try:
            if plan is None:
                self.search()
                self.log(f"search done: found {sorted(self.result.found)} of {list(self.cfg.targets)}")
                self.result.flew_to_pad = self.land_on_pad()
            else:
                for step in plan["steps"][1:]:  # step 0 is the takeoff done above
                    a = step["action"]
                    self.log(f"plan step: {a} {step['deg'] or step['m'] or step['marker_id'] or ''}".rstrip())
                    if a == "turn":
                        self.turn(math.radians(step["deg"]))
                    elif a == "forward":
                        self.forward(step["m"])
                    elif a == "centre_on":
                        self.find_and_visit(step["marker_id"])
                    elif a == "land_on_pad":
                        self.result.flew_to_pad = self.land_on_pad()
                    if self.out_of_time():
                        self.log("out of time")
                        break
        finally:
            self.log("landing")
            self.d.land()
            first = self.pose()
            time.sleep(1.0)
            self.result.final_pose = self.pose()
            # Settled = two samples 1 s apart agree (a single sample could be mid-bounce or stale).
            self.result.settled = math.dist(first[:3], self.result.final_pose[:3]) < 0.02
            self.result.duration_s = time.time() - self.t0
        return self.result
