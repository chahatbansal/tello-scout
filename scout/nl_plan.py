"""Language -> plan: turn a plain-English command into a mission plan the drone can fly.

The LLM never flies the drone. It only writes a small JSON plan made of the five
moves below. Every plan is checked by `validate()` before anything moves; a plan
that fails any check is rejected and the default search mission runs instead.

Allowed moves (all supported by the Tello twin and the real Tello):
    {"action": "takeoff"}
    {"action": "turn", "deg": -180..180}          + = left / counter-clockwise
    {"action": "forward", "m": -1.5..1.5}         - = backwards
    {"action": "centre_on", "marker_id": <id>}    find the marker, centre, approach, log it
    {"action": "land_on_pad"}                     find the pad, fly over it, land
"""
import json
import math

import jsonschema

ACTIONS = ("takeoff", "turn", "forward", "centre_on", "land_on_pad")
MAX_STEPS = 12
TURN_LIMIT_DEG = 180
FORWARD_LIMIT_M = 1.5
GEOFENCE_RADIUS_M = 1.5    # explicit turn/forward moves must keep the drone this close to its start
TOTAL_FORWARD_LIMIT_M = 3.0  # whole plan: stops "fly 10 m" being split into many legal 1.5 m steps

# Shape check. Every step has the same three keys so the schema stays simple for
# structured output; fields an action does not use must be null.
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "deg": {"type": ["number", "null"]},
                    "m": {"type": ["number", "null"]},
                    "marker_id": {"type": ["integer", "null"]},
                },
                "required": ["action", "deg", "m", "marker_id"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["steps"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = f"""You plan missions for a small indoor drone (a DJI Tello).
Turn the user's command into a JSON plan. Use only these actions:
- takeoff: always the first step, exactly once.
- turn: rotate in place by `deg` degrees, -{TURN_LIMIT_DEG} to {TURN_LIMIT_DEG}; positive turns left.
- forward: fly `m` metres straight ahead, -{FORWARD_LIMIT_M} to {FORWARD_LIMIT_M}; negative flies backwards.
  All forward moves together may add up to at most {TOTAL_FORWARD_LIMIT_M} m, and the drone must stay within
  {GEOFENCE_RADIUS_M} m of where it took off (the room is small).
- centre_on: search for ArUco marker `marker_id`, face it, approach it and log it.
- land_on_pad: find the landing pad, fly over it and land. Always the last step, exactly once.
Valid marker IDs: {{marker_ids}}. Set fields an action does not use to null.
At most {MAX_STEPS} steps. If the command asks for something these actions cannot do,
plan only the parts they can do."""


class PlanError(ValueError):
    pass


def validate(plan, marker_ids):
    """Return the plan if it is safe to fly; raise PlanError listing every problem otherwise."""
    try:
        jsonschema.validate(plan, PLAN_SCHEMA)
    except jsonschema.ValidationError as e:
        raise PlanError(f"bad shape: {e.message}") from None

    steps = plan["steps"]
    problems = []
    if not 2 <= len(steps) <= MAX_STEPS:
        problems.append(f"plan has {len(steps)} steps; allowed 2-{MAX_STEPS}")
    actions = [s["action"] for s in steps]
    if actions[:1] != ["takeoff"] or actions.count("takeoff") != 1:
        problems.append("takeoff must be the first step, exactly once")
    if actions[-1:] != ["land_on_pad"] or actions.count("land_on_pad") != 1:
        problems.append("land_on_pad must be the last step, exactly once")

    for i, s in enumerate(steps):
        a = s["action"]
        used = {"turn": "deg", "forward": "m", "centre_on": "marker_id"}.get(a)
        for field in ("deg", "m", "marker_id"):
            if field != used and s[field] is not None:
                problems.append(f"step {i}: {a} must not set {field}")
        if used and s[used] is None:
            problems.append(f"step {i}: {a} needs {used}")
            continue
        if a == "turn" and not -TURN_LIMIT_DEG <= s["deg"] <= TURN_LIMIT_DEG:
            problems.append(f"step {i}: turn {s['deg']} deg is outside +-{TURN_LIMIT_DEG}")
        if a == "forward" and not -FORWARD_LIMIT_M <= s["m"] <= FORWARD_LIMIT_M:
            problems.append(f"step {i}: forward {s['m']} m is outside +-{FORWARD_LIMIT_M}")
        if a == "centre_on" and s["marker_id"] not in marker_ids:
            problems.append(f"step {i}: marker {s['marker_id']} is not one of {sorted(marker_ids)}")

    for i, st in enumerate(steps):
        for field in ("deg", "m"):
            if st[field] is not None and not math.isfinite(st[field]):
                problems.append(f"step {i}: {field} is not a finite number")
    if problems:
        raise PlanError("; ".join(problems))

    # Geofence: dead-reckon the explicit moves from the take-off point. (centre_on and
    # land_on_pad move too, but they are vision-guided with their own clamps.)
    x = y = yaw = 0.0
    for i, st in enumerate(steps):
        if st["action"] == "turn":
            yaw += math.radians(st["deg"])
        elif st["action"] == "forward":
            x += st["m"] * math.cos(yaw)
            y += st["m"] * math.sin(yaw)
            if math.hypot(x, y) > GEOFENCE_RADIUS_M + 1e-9:
                problems.append(f"step {i}: would be {math.hypot(x, y):.1f} m from take-off; limit {GEOFENCE_RADIUS_M} m")

    ids = [s["marker_id"] for s in steps if s["action"] == "centre_on"]
    if len(ids) != len(set(ids)):
        problems.append("each marker may be visited at most once")

    total = sum(abs(s["m"]) for s in steps if s["action"] == "forward" and s["m"] is not None)
    if total > TOTAL_FORWARD_LIMIT_M:
        problems.append(f"forward moves add up to {total:.1f} m; the limit is {TOTAL_FORWARD_LIMIT_M} m")

    if problems:
        raise PlanError("; ".join(problems))
    return plan


def ask_llm(command, marker_ids, client=None):
    """Ask Claude for a plan. Returns the parsed JSON (not yet validated)."""
    import anthropic

    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=2000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": PLAN_SCHEMA}},
        # If the model declines, the API retries on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=SYSTEM_PROMPT.replace("{marker_ids}", ", ".join(map(str, sorted(marker_ids)))),
        messages=[{"role": "user", "content": command}],
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        raise PlanError(f"no usable plan (stop_reason={response.stop_reason})")
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def mission_from_text(command, marker_ids, client=None, log=print):
    """Plain English -> validated plan. Returns (plan or None, reason).
    None means: fall back to the default search-everything mission."""
    try:
        plan = validate(ask_llm(command, marker_ids, client), marker_ids)
        return plan, "llm plan accepted"
    except PlanError as e:
        log(f"plan rejected ({e}); falling back to the default mission")
        return None, f"rejected: {e}"
    except Exception as e:  # no API key, network error, invalid JSON, ...
        log(f"could not get a plan ({e.__class__.__name__}: {e}); falling back to the default mission")
        return None, f"error: {e.__class__.__name__}"
