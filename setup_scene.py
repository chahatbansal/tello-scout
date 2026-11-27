"""Build the Tello Scout test room in a Cyberwave environment.

Places four ArUco markers (IDs 1-4) on the "walls" at the drone's hover height,
and one landing-pad marker (ID 0) flat on the floor. Safe to run again: markers
that already exist (matched by name) are moved, not duplicated.

Run:  python setup_scene.py
"""
import math
import os

from dotenv import load_dotenv
from cyberwave import Cyberwave
from cyberwave.rest.models.environment_procedural_primitive_create_schema import (
    EnvironmentProceduralPrimitiveCreateSchema as CreatePrimitive,
)
from cyberwave.rest.models.environment_procedural_primitive_patch_schema import (
    EnvironmentProceduralPrimitivePatchSchema as PatchPrimitive,
)
from cyberwave.rest.models.position import Position
from cyberwave.rest.models.rotation import Rotation

FAMILY = "aruco_4x4_50"
HOVER_Z = 1.0  # wall markers sit at the drone's hover height (the Tello twin has no up/down command)

# name: (marker_id, size_m, (x, y, z), facing)
# facing = direction the printed side points, in degrees: 180 = towards -X, 90 = towards +Y, etc.
# None = lying flat on the floor, facing up.
MARKERS = {
    "scout-marker-1": (1, 0.30, (2.5, 0.8, HOVER_Z), 180),
    "scout-marker-2": (2, 0.30, (-0.6, 2.6, HOVER_Z), -90),
    "scout-marker-3": (3, 0.30, (-2.6, -0.4, HOVER_Z), 0),
    "scout-marker-4": (4, 0.30, (0.9, -2.6, HOVER_Z), 90),
    "scout-landing-pad": (0, 0.60, (2.3, -1.9, 0.002), None),  # ~3 m away: from 1 m up a level camera cannot see the floor closer than ~1.7 m
}


def quat_mul(a, b):
    """Hamilton product of two (w, x, y, z) quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def wall_rotation(facing_deg):
    """Stand the plate up (its printed side starts facing +Z), then turn it to face `facing_deg`."""
    stand_up = (math.cos(math.radians(-45)), 0.0, math.sin(math.radians(-45)), 0.0)  # -90 deg about Y: +Z -> -X
    yaw = math.radians(facing_deg - 180)  # after stand_up the plate faces -X (=180 deg)
    turn = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    w, x, y, z = quat_mul(turn, stand_up)
    return {"w": w, "x": x, "y": y, "z": z}


def main():
    load_dotenv(".env")
    env_id = os.environ["CYBERWAVE_ENVIRONMENT_ID"]
    cw = Cyberwave(environment_id=env_id)
    api = cw.assets.api  # the generated REST client; the SDK has no helper for scene primitives yet

    existing = {m.name: m.id for m in api.src_app_api_environments_list_environment_fiducial_markers(env_id)}

    for name, (marker_id, size, (x, y, z), facing) in MARKERS.items():
        if name not in existing:
            created = api.src_app_api_environments_create_environment_procedural_primitive(
                env_id,
                CreatePrimitive(
                    template_key="cyberwave/fiducial_marker",
                    name=name,
                    parameters={"family": FAMILY, "marker_id": marker_id, "size": size},
                ),
            )
            existing[name] = created.id
        # Create ignores the pose, so the pose is always set with a patch.
        # Position/Rotation must be wrapped in their SDK types or they are silently dropped.
        rotation = {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0} if facing is None else wall_rotation(facing)
        api.src_app_api_environments_update_environment_procedural_primitive(
            env_id,
            existing[name],
            PatchPrimitive(
                parameters={"family": FAMILY, "marker_id": marker_id, "size": size},
                position=Position({"x": x, "y": y, "z": z}),
                rotation=Rotation(rotation),
            ),
        )
        print(f"{name}: id={marker_id} at ({x}, {y}, {z})")

    # Remove the one-off marker from the first experiment, if it is still there.
    if "test-marker-1" in existing:
        api.src_app_api_environments_delete_environment_procedural_primitive(env_id, existing["test-marker-1"])
        print("removed test-marker-1")

    print("Scene ready. Restart the simulation so MuJoCo loads it.")


if __name__ == "__main__":
    main()
