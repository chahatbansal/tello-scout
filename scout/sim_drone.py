"""Motion backend 1: the DJI Tello digital twin in a Cyberwave MuJoCo simulation."""
import math
import os
import time

from cyberwave import Cyberwave
from cyberwave.exceptions import CyberwaveMQTTError

from . import vision

TELLO_ASSET_ID = "45393ad1-3c4b-4005-813f-281d6d46a417"  # catalog asset "dji/tello"
# The Tello twin's camera, from the catalog: 640x480, 60 deg vertical field of view.
TELLO_SIM_CAMERA = vision.Camera.from_vertical_fov(640, 480, math.radians(60))


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


def turn_left_closed_loop(left_rad, read_yaw, turn_left, tolerance_rad=math.radians(1.5), max_steps=12):
    """Turn LEFT by `left_rad` (0..2pi) in steps, measuring progress as the sum of measured
    yaw changes (never by wrapping the target, which can't tell "345 deg to go" from
    "overshot by 15 deg"). Each step is 85% of what's left (max 90 deg), so it undershoots.
    Returns True if it ends within tolerance; an overshoot stops (no extra lap) and returns False."""
    if left_rad < tolerance_rad or left_rad > 2 * math.pi - tolerance_rad:
        return True  # nothing to do (a full circle counts as none)
    turned = 0.0
    last = read_yaw()
    for _ in range(max_steps):
        remaining = left_rad - turned
        if abs(remaining) <= tolerance_rad:
            return True
        if remaining < 0:
            return False  # overshot: stop rather than go round again
        turn_left(max(min(0.85 * remaining, math.pi / 2), math.radians(0.5)))
        now = read_yaw()
        turned += (now - last + math.pi) % (2 * math.pi) - math.pi  # this step's change, in -180..180
        last = now
    return abs(left_rad - turned) <= tolerance_rad


class SimTello:
    camera = TELLO_SIM_CAMERA

    def __init__(self, hover_height_m=1.0, start_sim=True, sim_minutes=20):
        self.env_id = os.environ["CYBERWAVE_ENVIRONMENT_ID"]
        self.hover_height_m = hover_height_m
        self.cw = Cyberwave(environment_id=self.env_id)
        if start_sim:
            self._fresh_simulation(sim_minutes)
        self.cw.affect("mujoco")  # commands and camera frames go to the MuJoCo sim
        self.twin = self.cw.twin(twin_id=os.environ["TELLO_TWIN_ID"])
        time.sleep(5)  # the first command after attaching can be dropped (SDK warns about this)

    def _fresh_simulation(self, minutes):
        """Stop any running sim and start a new one, so it loads the current scene.
        A MuJoCo sim is billed per minute (0.01 credits/min at the time of writing)."""
        sims = self.cw.environments.simulations
        for s in sims.list(self.env_id):
            if s.status in ("running", "loading"):
                sims.stop(self.env_id, s.simulation_id)
        time.sleep(5)
        sim = sims.start(self.env_id, backend="mujoco", duration=minutes * 60)
        for _ in range(60):
            status = next(s.status for s in sims.list(self.env_id) if s.simulation_id == sim.simulation_id)
            if status == "running":
                return
            time.sleep(4)
        raise RuntimeError("simulation did not start")

    # ----- mission interface -----
    def pose(self):
        for _ in range(20):
            view = self.twin.pose.get()
            if view is not None and view.pose is not None:
                p, q = view.pose.position, view.pose.orientation
                return (p.x, p.y, p.z, _yaw(q))
            time.sleep(0.25)
        return None

    def _settle(self, timeout_s=10):
        """Wait until the drone stops moving, then a little more so the next camera
        frame is taken from the new position."""
        last = self.pose()
        t_end = time.time() + timeout_s
        while time.time() < t_end:
            time.sleep(0.4)
            now = self.pose()
            if last and now and math.dist(last[:3], now[:3]) < 0.01 and abs(now[3] - last[3]) < 0.01:
                break
            last = now
        time.sleep(0.8)

    def _send(self, command, *args, **kwargs):
        """Send a command, retrying a few times if the MQTT client refuses it."""
        # numpy floats (from image maths) are not JSON-serialisable: send plain floats.
        args = [float(a) for a in args]
        kwargs = {k: float(v) for k, v in kwargs.items()}
        for attempt in range(4):
            try:
                return getattr(self.twin, command)(*args, **kwargs)
            except CyberwaveMQTTError as e:
                if attempt == 3:
                    raise
                print(f"  {command} refused by MQTT ({e.__class__.__name__}), retrying")
                time.sleep(1.5 * (attempt + 1))

    def takeoff(self):
        self._send("takeoff", altitude=self.hover_height_m)
        time.sleep(2)
        self._settle()
        if self.pose()[2] < self.hover_height_m / 2:  # first command lost: try once more
            self._send("takeoff", altitude=self.hover_height_m)
            self._settle()

    def land(self):
        self._send("land")
        self._settle()

    def turn(self, rad):
        """Turn by `rad` (+ = left), closed-loop on the simulator's measured heading.

        Measured in cyberwave 0.7.5 MuJoCo: turn_right (and a negative turn_left) still turn
        LEFT, and big turns can be ~10% off. So a right turn of x is done as a left turn of
        360 deg - x, in steps, re-reading the heading after each one (see turn_left_closed_loop)."""
        if self.pose() is None:  # no pose: fall back to one open-loop left turn
            self._send("turn_left", rad % (2 * math.pi))
            self._settle()
            return
        ok = turn_left_closed_loop(
            rad % (2 * math.pi),
            read_yaw=lambda: self.pose()[3],
            turn_left=lambda step: (self._send("turn_left", step), self._settle()),
        )
        if not ok:
            print(f"  turn of {math.degrees(rad):.0f} deg did not converge within tolerance")

    def forward(self, m):
        if m >= 0:
            self._send("move_forward", m)
        else:
            self._send("move_backward", -m)
        self._settle()

    def frame(self):
        for _ in range(10):
            img = self.twin.get_frame("numpy")
            if img is not None:
                return img
            time.sleep(0.5)
        raise RuntimeError("no camera frame from the simulation")

    def ground_truth(self):
        """Where Cyberwave says each marker really is (only possible in sim)."""
        markers = self.cw.assets.api.src_app_api_environments_list_environment_fiducial_markers(self.env_id)
        return {m.marker_id: (m.position["x"], m.position["y"]) for m in markers}

    def close(self, stop_sim=True):
        if stop_sim:
            sims = self.cw.environments.simulations
            for s in sims.list(self.env_id):
                if s.status in ("running", "loading"):
                    sims.stop(self.env_id, s.simulation_id)
        self.cw.disconnect()
