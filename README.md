# Tello Scout

An indoor drone that finds and reads ArUco markers on its own, then lands on a marked pad.
A mini version of warehouse inventory and indoor inspection, built on a DJI Tello digital twin in
[Cyberwave](https://cyberwave.com) (MuJoCo simulation), with the same mission code ready for a real Tello.

```bash
python run_command.py "find marker 3, then marker 1, then land on the pad"
```

**Status (honest):** the full mission runs in Cyberwave's MuJoCo simulation (results below).
The real-Tello code path (`run_tello.py`) is written against `djitellopy` but **has not flown yet**:
I do not have a Tello yet.

## What it does

1. Takes off to 1 m.
2. Searches the room by turning in place in 30° steps, looking for ArUco markers (4x4, IDs 1–4).
3. For each new marker: turns to centre it in the image, flies to 1.2 m from it, and logs its ID and
   where in the room it is.
4. Flies back to the search point and keeps searching until it has seen all markers or turned a full circle.
5. Finds the landing pad (marker 0 on the floor), turns to face it, works out how far away it is from
   where it appears in the image, flies over it and lands.

You can also give it a plain-English command; an LLM turns it into a short plan made only of moves
the drone supports, and the plan is validated before anything flies.

## How it works

- **Perception** (`scout/vision.py`): OpenCV's ArUco detector finds marker corners. A pinhole camera
  model turns pixels into geometry: horizontal offset → angle to turn (`atan(dx / f)`), marker size in
  pixels → distance (`f × size / pixels`), and for the floor pad, pixels below the horizon → floor
  distance (`height × f / dy`).
- **Control** (`scout/mission.py`): two proportional (P) controllers. Yaw: turn by 0.9 × the angle error
  until the marker is within 2° of centre. Range: move by 0.8 × (distance − 1.2 m) until within 15 cm.
  Steps are clamped, so a bad detection can't send it far.
- **Decision** (`scout/mission.py`): a small state machine (search → centre → approach → log → return
  → next → pad → land). It runs unchanged on any backend that offers `takeoff/land/turn/forward/frame/pose`.
- **Simulation** (`scout/sim_drone.py`, `setup_scene.py`): a Cyberwave DJI Tello twin in a MuJoCo cloud
  sim. Markers are Cyberwave fiducial-marker primitives placed by code. Cyberwave reports where each
  marker really is, so every run is scored automatically (`run_sim.py`).
- **Language → plan** (`scout/nl_plan.py`): Claude (Anthropic API, structured JSON output) writes a plan
  from five allowed moves. `validate()` checks shape, order (takeoff first, land last), ranges
  (turns ≤ 180°, moves ≤ 1.5 m, 3 m in total), finite numbers, marker IDs, and a 1.5 m geofence around
  the take-off point. If a plan is invalid, nothing flies unless you confirm the default mission.

## Results (simulation)

3 scored runs in Cyberwave's MuJoCo sim at commit `3a003d4`, scored against Cyberwave's ground-truth marker positions
(`python run_sim.py --runs 3`). "On pad" means the drone *ended* within 0.20 m of the pad centre at a low,
stable height. That's a stable low endpoint, not verified touchdown: the sim exposes no contact signal, and
the 0.06 m resting height doesn't match the ~0.02 m the collision box predicts, which I can't explain yet.

| Run | Markers found | Marker position error (m) | Landing error | On pad | Time |
|---|---|---|---|---|---|
| 1 | 4/4 | 0.085, 0.099, 0.061, 0.059 | 0.212 m | no | 176 s |
| 2 | 4/4 | 0.091, 0.081, 0.065, 0.075 | 0.028 m | yes | 168 s |
| 3 | 4/4 | 0.086, 0.061, 0.066, 0.098 | 0.097 m | yes | 185 s |

**Important:** in simulation the drone's own position and heading come from the simulator (true pose).
They're used to close the turn loop, to know when a move has finished, and as the drone position when
placing a marker. Vision measures only the drone-to-marker offset. So these numbers are
*vision + true drone pose*, not vision-only; a real Tello would have to dead-reckon and would do worse.
The scorer's ground-truth **marker** positions are never used for control.

**Total: 12/12 markers found (each placed within 6–10 cm), 2/3 landings on the pad.** Three runs is a small
sample. The miss was 1 cm outside the threshold, and the blind final approach (see Limitations) is the likely cause.
Later commits added stricter checks (settled-touchdown test, turn-overshoot handling, pad-range cap) after a
second review. All three runs ended at 0.06 m height, but these numbers were not re-measured with those checks.

## Limitations (known, not hidden)

- **The last ~1.7 m to the pad is flown blind.** From 1 m up, the forward camera can't see floor that
  close, so the drone measures the pad's distance from afar and flies it open-loop. A real Tello has a
  downward camera that could take over the final approach.
- **Returning to the scan point is open-loop** (fly back the same distance), so small errors add up
  over a run.
- The camera's 4.5 cm forward offset and any lens distortion are ignored; marker distance comes from
  apparent size, not a full pose estimate (`cv2.solvePnP` would be the upgrade).
- Simulation success is not real-flight evidence: the sim twin has no walls, obstacle avoidance or
  calibrated camera, and the real-Tello path is untested.
- **The scene is easy:** four static, inward-facing markers all at hover height, exact black/white patterns,
  one start position, no walls or clutter, and no modelled noise, blur or wind that I know of. These are
  three exploratory runs, not a benchmark.
- **Safety limits cover explicit plan moves only.** The approach/return inside `centre_on` and the pad
  flight are clamped per step but not geofenced, so a valid plan can still travel well over 3 m in total.
- **Marker distance uses the longest edge**, which measures the nearer side of an angled marker (about
  5 cm bias at 20°). Together with the ignored 4.55 cm camera offset, that likely explains the 6–10 cm
  marker errors. Four-corner pose estimation (`cv2.solvePnP`) is the fix.
- **"Settled" can be fooled by a stale pose:** the SDK pose has no timestamp I can check.
- I had the setup reviewed read-only by Cyberwave's agentic controller, three times. Most of this list comes
  from those reviews, and one of them caught a turn bug I had introduced.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your Cyberwave API key (Profile → API Tokens)
python -m pytest -q         # offline tests: no account or drone needed
```

**Simulation** (needs a free Cyberwave account; MuJoCo sims use a few credits, 0.01/minute):

```bash
python fly_square.py        # first run: creates a Tello twin, prints TELLO_TWIN_ID; add it and the
                            # environment ID to .env
python setup_scene.py       # places markers 1-4 and the landing pad
python run_sim.py           # full mission, scored against ground truth (--runs 3 for a summary)
python run_command.py "find marker 2 and land on the pad"   # needs ANTHROPIC_API_KEY in .env
python make_media.py out/runs/<run folder>/run1             # optional: saved frames -> GIF + MP4
```

**Real DJI Tello** (untested so far, see Status). Print 4x4 ArUco markers 1–4 at 15 cm and marker 0
for the pad. Fly in an empty room, away from people.

```bash
python run_tello.py --calibrate    # no flight: measure the camera focal length
python run_tello.py --single       # take off, find one marker, centre on it, land
python run_tello.py                # full mission
```

Safety: refuses to take off under 30% battery; **q** lands, **e** cuts the motors (emergency only),
Ctrl+C lands; the mission gives up after 3 minutes; moves are capped at 0.6 m.

## Things I learned building it

- In `cyberwave` 0.7.5, `cw.affect("simulation")` starts a billable MuJoCo instance; `"playground"` is free
  but cannot return camera frames to Python.
- `cw.twin("dji/tello")` fails with "not found" once an environment is set; creating it from the asset
  UUID works.
- Scene primitives ignore position on create, and `position`/`rotation` must be wrapped in the SDK's
  `Position(...)`/`Rotation(...)` types or they are silently dropped.
- A numpy `float32` distance crashed the drone mid-mission: MQTT command payloads must be plain JSON floats.
- From 1 m up, a level forward camera (60° vertical FOV) cannot see the floor closer than ~1.7 m. My first
  pads were too close, so their near edge fell off the bottom of the image. The pad now sits ~3 m out.
- I asked Cyberwave's own agentic controller (a different model) to review the setup read-only. It confirmed
  every marker faces the drone's start point, and pointed out `ascend`/`descend`/`strafe` commands I had
  missed (they are on `twin.flight` in the SDK). The current mission doesn't need them, because markers sit
  at hover height. Using them to centre vertically would be a next step.

## Credits

Built with Claude Code (Anthropic) as an AI pair-programmer. Uses the
[Cyberwave Python SDK](https://github.com/cyberwave-os/cyberwave-python) (MIT),
[OpenCV](https://opencv.org), and [djitellopy](https://github.com/damiafuentes/DJITelloPy) (MIT).
No code was copied from other Tello projects.
