"""Offline tests for the language -> plan layer (no API key needed)."""
import json

import pytest

from scout.nl_plan import PlanError, mission_from_text, validate

MARKERS = {1, 2, 3, 4}


def step(action, deg=None, m=None, marker_id=None):
    return {"action": action, "deg": deg, "m": m, "marker_id": marker_id}


def test_valid_plan_is_accepted():
    plan = {"steps": [step("takeoff"), step("centre_on", marker_id=3), step("turn", deg=90),
                      step("centre_on", marker_id=1), step("land_on_pad")]}
    assert validate(plan, MARKERS) is plan


@pytest.mark.parametrize("plan, reason", [
    ({"steps": [step("takeoff"), step("flip"), step("land_on_pad")]}, "bad shape"),             # move not allowed
    ({"steps": [step("takeoff"), step("forward", m=4.0), step("land_on_pad")]}, "outside"),     # too far
    ({"steps": [step("takeoff"), step("centre_on", marker_id=9), step("land_on_pad")]}, "not one of"),  # unknown marker
    ({"steps": [step("centre_on", marker_id=1), step("land_on_pad")]}, "takeoff must be"),      # no takeoff
    ({"steps": [step("takeoff"), step("turn", deg=30, m=1.0), step("land_on_pad")]}, "must not set"),  # stray field
    ({"steps": [step("takeoff")] + [step("forward", m=1.5)] * 3 + [step("land_on_pad")]}, "add up to"),  # 4.5 m split into legal steps
    ({"steps": [step("takeoff"), step("forward", m=1.5), step("forward", m=1.5), step("land_on_pad")]}, "from take-off"),  # 3 m: outside the room
    ({"steps": [step("takeoff"), step("turn", deg=float("nan")), step("land_on_pad")]}, "finite"),  # NaN
    ({"steps": [step("takeoff")] + [step("centre_on", marker_id=1)] * 3 + [step("land_on_pad")]}, "at most once"),  # hidden travel
])
def test_bad_plans_are_rejected(plan, reason):
    with pytest.raises(PlanError, match=reason):
        validate(plan, MARKERS)


class FakeClient:
    """Stands in for anthropic.Anthropic() and returns a fixed (bad) reply."""
    def __init__(self, text):
        block = type("Block", (), {"type": "text", "text": text})()
        reply = type("Reply", (), {"stop_reason": "end_turn", "content": [block]})()
        self.beta = type("Beta", (), {"messages": type("M", (), {"create": staticmethod(lambda **kw: reply)})()})()


def test_rejected_llm_plan_falls_back_to_default_mission():
    bad = json.dumps({"steps": [step("takeoff"), step("forward", m=9.0), step("land_on_pad")]})
    plan, reason = mission_from_text("fly 9 metres", MARKERS, client=FakeClient(bad), log=lambda *_: None)
    assert plan is None and reason.startswith("rejected")
