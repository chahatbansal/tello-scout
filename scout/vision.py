"""Perception: find ArUco markers in a camera frame and turn pixels into angles and distances.

Pinhole camera model: a point that is `dx` pixels right of the image centre is at
angle atan(dx / f) right of the camera's forward axis, where f is the focal length
in pixels. An object of real size S that looks `w` pixels wide is about f * S / w away.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_DETECTOR = cv2.aruco.ArucoDetector(DICTIONARY, cv2.aruco.DetectorParameters())


@dataclass
class Camera:
    width: int
    height: int
    focal_px: float  # focal length in pixels (same for x and y on these cameras)

    @property
    def cx(self):
        return self.width / 2

    @property
    def cy(self):
        return self.height / 2

    @classmethod
    def from_vertical_fov(cls, width, height, vfov_rad):
        return cls(width, height, (height / 2) / math.tan(vfov_rad / 2))


@dataclass
class Detection:
    marker_id: int
    corners: np.ndarray  # 4x2 pixel corners

    @property
    def center(self):
        return self.corners.mean(axis=0)

    @property
    def side_px(self):
        """Longest edge. When a wall marker is seen at an angle its horizontal edges
        shrink but its vertical edges keep their length, so the longest edge is the
        best estimate of its true size in pixels."""
        edges = np.roll(self.corners, -1, axis=0) - self.corners
        return float(np.linalg.norm(edges, axis=1).max())


def detect(frame):
    """Return every 4x4 ArUco marker visible in a BGR or RGB frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners, ids, _rejected = _DETECTOR.detectMarkers(gray)
    if ids is None:
        return []
    return [Detection(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]


def bearing_rad(det, cam):
    """Horizontal angle to the marker. Positive = marker is to the LEFT, so the
    drone should turn left (counter-clockwise) by this much to face it."""
    return float(-math.atan2(det.center[0] - cam.cx, cam.focal_px))


def wall_distance_m(det, cam, marker_size_m):
    """Distance to a marker standing on a wall, from its apparent size."""
    return float(cam.focal_px * marker_size_m / det.side_px)


def floor_distance_m(det, cam, camera_height_m):
    """Horizontal distance to a marker lying on the floor, from how far below the
    horizon it appears. Assumes a level, forward-facing camera: a floor point that
    appears `dy` pixels below the image centre is camera_height * f / dy ahead
    (depth); dividing by cos(bearing) turns that depth into distance along the ray."""
    dy = float(det.center[1] - cam.cy)
    if dy <= 1:
        return None  # at or above the horizon: not on the floor in front of us
    depth = camera_height_m * cam.focal_px / dy  # distance along the camera's forward axis
    return depth / math.cos(bearing_rad(det, cam))  # along the ray to the pad (matters if not centred)


def annotate(frame, detections, cam, text_lines=()):
    """Draw markers, IDs, a centre crosshair and status text (used for the demo video)."""
    out = frame.copy()
    if detections:
        cv2.aruco.drawDetectedMarkers(
            out,
            [d.corners.reshape(1, 4, 2).astype(np.float32) for d in detections],
            np.array([[d.marker_id] for d in detections]),
        )
    cx, cy = int(cam.cx), int(cam.cy)
    cv2.line(out, (cx - 12, cy), (cx + 12, cy), (0, 255, 255), 1)
    cv2.line(out, (cx, cy - 12), (cx, cy + 12), (0, 255, 255), 1)
    for i, line in enumerate(text_lines):
        y = 22 + 22 * i
        cv2.putText(out, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out
