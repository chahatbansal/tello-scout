"""Motion backend 2: a real DJI Tello over Wi-Fi, using djitellopy.

Same interface as SimTello, so scout.mission runs unchanged.
The Tello cannot report its position, so pose() returns None and the mission
falls back to dead reckoning (adding up the moves it commanded).
"""
import math
import time

import cv2
from djitellopy import Tello

from . import vision

# Tello video is 960x720 with an 82.6 deg diagonal field of view (DJI spec).
# Diagonal = 1200 px  ->  focal = 600 / tan(41.3 deg) ~= 683 px. Calibrate with
# `python run_tello.py --calibrate` for better distance estimates.
TELLO_CAMERA = vision.Camera(960, 720, 600 / math.tan(math.radians(82.6 / 2)))

MIN_BATTERY_PCT = 30


class RealTello:
    def __init__(self, focal_px=None):
        self.camera = vision.Camera(960, 720, focal_px or TELLO_CAMERA.focal_px)
        self.t = Tello()
        self.t.connect()  # your computer must be on the Tello's Wi-Fi
        battery = self.t.get_battery()
        print(f"battery {battery}%")
        if battery < MIN_BATTERY_PCT:
            raise RuntimeError(f"battery {battery}% is below {MIN_BATTERY_PCT}%: charge it first")
        self.t.streamon()
        self.reader = self.t.get_frame_read()
        time.sleep(2)  # let the video stream start

    @property
    def hover_height_m(self):
        return self.t.get_height() / 100

    def pose(self):
        return None

    def takeoff(self):
        self.t.takeoff()

    def land(self):
        self.t.land()

    def emergency(self):
        """Stops all motors immediately. The drone will FALL. Use only if it is about to hit something."""
        self.t.emergency()

    def turn(self, rad):
        deg = int(round(math.degrees(abs(rad))))
        if deg < 1:
            return
        if rad > 0:
            self.t.rotate_counter_clockwise(deg)
        else:
            self.t.rotate_clockwise(deg)

    def forward(self, m):
        cm = int(round(abs(m) * 100))
        if cm < 20:  # the Tello refuses moves shorter than 20 cm
            return
        cm = min(cm, 500)
        if m > 0:
            self.t.move_forward(cm)
        else:
            self.t.move_back(cm)

    def frame(self):
        rgb = self.reader.frame
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)  # djitellopy gives RGB; OpenCV expects BGR

    def close(self):
        try:
            self.t.streamoff()
        finally:
            self.t.end()
