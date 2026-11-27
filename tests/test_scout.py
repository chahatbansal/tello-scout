"""Offline tests: no drone, no Cyberwave account needed.  Run:  python -m pytest -q"""
import math

import cv2
import numpy as np

from scout import vision
from scout.mission import Config, Mission

CAM = vision.Camera.from_vertical_fov(640, 480, math.radians(60))


def render(markers, size=480, width=640):
    """White image with ArUco markers drawn at given (id, centre_x, centre_y, side_px)."""
    img = np.full((size, width, 3), 255, np.uint8)
    for mid, cx, cy, side in markers:
        tag = cv2.aruco.generateImageMarker(vision.DICTIONARY, mid, side)
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        img[y0:y0 + side, x0:x0 + side] = tag[..., None]
    return img


def test_detects_ids():
    dets = vision.detect(render([(1, 200, 240, 80), (3, 480, 240, 80)]))
    assert sorted(d.marker_id for d in dets) == [1, 3]


def test_bearing_sign_left_is_positive():
    left = vision.detect(render([(2, 150, 240, 80)]))[0]
    right = vision.detect(render([(2, 490, 240, 80)]))[0]
    assert vision.bearing_rad(left, CAM) > 0 > vision.bearing_rad(right, CAM)


def test_wall_distance():
    # A 0.3 m marker that is f*0.3/2 px wide must be 2 m away.
    side = int(round(CAM.focal_px * 0.3 / 2.0))
    det = vision.detect(render([(1, 320, 240, side)]))[0]
    assert abs(vision.wall_distance_m(det, CAM, 0.3) - 2.0) < 0.1


def test_floor_distance():
    # Camera 1 m up; a floor point 100 px below centre is f/100 metres away.
    det = vision.detect(render([(0, 320, 340, 40)]))[0]
    assert abs(vision.floor_distance_m(det, CAM, 1.0) - CAM.focal_px / 100) < 0.15


class FakeDrone:
    """A drone in an empty world with one marker; frames are drawn from the true bearing."""
    camera = CAM
    hover_height_m = 1.0

    def __init__(self, marker_bearing_deg):
        self.yaw = 0.0
        self.marker = math.radians(marker_bearing_deg)

    def pose(self):
        return (0.0, 0.0, 1.0, self.yaw)

    def turn(self, rad):
        self.yaw += rad * 0.9  # turns 10% short, like a real drone; the P-loop must cope

    def forward(self, m):
        pass

    def takeoff(self):
        pass

    def land(self):
        pass

    def frame(self):
        rel = self.marker - self.yaw
        x = CAM.cx - CAM.focal_px * math.tan(rel)
        return render([(1, x, 240, 60)])


def test_centring_converges():
    drone = FakeDrone(marker_bearing_deg=20)
    det = Mission(drone, Config(), log=lambda *_: None).centre_on(1)
    assert det is not None
    assert abs(math.degrees(drone.marker - drone.yaw)) < 2.5


def test_geometry_returns_plain_floats():
    # Regression: a numpy float32 distance crashed the sim (MQTT payloads must be JSON).
    det = vision.detect(render([(0, 320, 340, 40)]))[0]
    for value in (vision.bearing_rad(det, CAM), vision.wall_distance_m(det, CAM, 0.3),
                  vision.floor_distance_m(det, CAM, 1.0)):
        assert type(value) is float


def _fake_turner(gain):
    """A drone that only turns left, by `gain` x what it is told (like the MuJoCo sim)."""
    state = {"yaw": 0.0, "steps": 0}

    def turn_left(step):
        state["yaw"] = (state["yaw"] + gain * step + math.pi) % (2 * math.pi) - math.pi
        state["steps"] += 1

    return state, (lambda: state["yaw"]), turn_left


def test_small_right_turn_is_not_skipped():
    # Regression: a -15 deg turn was treated as "already overshot" and did nothing.
    from scout.sim_drone import turn_left_closed_loop
    state, read, left = _fake_turner(gain=1.08)
    assert turn_left_closed_loop(math.radians(-15) % (2 * math.pi), read, left)
    assert abs(math.degrees(state["yaw"]) - (-15)) < 1.5 and state["steps"] > 0


def test_left_turn_converges_without_extra_lap():
    from scout.sim_drone import turn_left_closed_loop
    state, read, left = _fake_turner(gain=0.93)
    assert turn_left_closed_loop(math.radians(40), read, left)
    assert abs(math.degrees(state["yaw"]) - 40) < 1.5 and state["steps"] < 12
