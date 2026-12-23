"""DT751. Prove the first-alert audit on tiny in-memory synthetic banks."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import template_prefix_run as run


class Fake:
    def score(self, raw, vad):
        n = len(raw) // 2560
        i = raw[0]
        # First case is absent, last is false on a control.
        curve = np.full(n, -1.0)
        if i in (2, 3):
            curve[4] = 0.21
        return (None if i == 1 else 1), curve


def _inputs():
    cases = {}
    for i in range(1, 4):
        cases[str(i)] = dict(
            role="request" if i < 3 else "named_nonorder",
            family="off",
            onset=4 * 1280,
            end=9 * 1280,
        )
    waves = {k: bytes([int(k)]) * (2560 * 24) for k in cases}
    refs = {k: (sha(b), 12 if k == "1" else None) for k, b in waves.items()}
    return cases, waves, refs


def _stubs(monkeypatch):
    def report(name, cases, first):
        return dict(n=len(cases), digest=sha(encode(first)))

    monkeypatch.setattr(run.grid, "_report", report)
    monkeypatch.setattr(run, "_SIZES", {"hf2": 3})
    monkeypatch.setattr(run.policy, "blockers", lambda _: ["control"])
    monkeypatch.setattr(run, "_sealed", lambda _: {"hf2": _inputs()[2]})
    monkeypatch.setattr(run, "_waves", lambda *_: _inputs()[:2])


def _score(reverse=False):
    c, w, r = _inputs()
    if reverse:
        w = dict(reversed(list(w.items())))
    return run._score("hf2", c, w, r, set(), Fake(), 0.20, None)


def _make(reverse=False):
    report, panels, rows, t = _score(reverse)
    return json.loads(
        encode(
            dict(
                schema="nexa-synthetic-dt751-v1",
                reverse=reverse,
                blockers=["control"],
                base=run._BASE,
                plan=run.dt.PLAN,
                fit=dict(example=1),
                exposures="a" * 64,
                trace=dict(hf2=rows),
                reports=dict(hf2=report),
                diagnostics=dict(hf2=panels),
                timings=dict(hf2=t),
                schedules=dict(hf2=sha(encode(list(rows.items())))),
                **run._FLAGS,
            )
        )
    )


def test_count_abstention_and_do_not_erase_control(monkeypatch):
    _stubs(monkeypatch)
    r, p, rows, t = _score()
    assert p["requests"] == dict(
        n=2,
        no_vad=1,
        vad_no_cross=0,
        premature=0,
        late=0,
        timely=1,
        reference=1,
        union=2,
        gained=1,
        lost=0,
        added=1,
        advanced=0,
    )
    assert p["controls"]["added"] == 1
    assert rows["1"]["first"] == dict(p12=12, union=12, segmental=None)
    assert t["wall"]["ms"]["n"] == r["n"] == 3
    direct, inverse = _make(), _make(True)
    assert direct["schedules"] != inverse["schedules"]
    verdict = run.compare(None, direct, inverse)
    assert (
        verdict["blockers"] == ["control"]
        and not verdict["production_authorized_by_report"]
    )


@pytest.mark.parametrize(
    "attack", ["early_p12", "after", "duplicate", "changed", "absent", "mismatched"]
)
def test_reference_and_coverage(monkeypatch, attack):
    _stubs(monkeypatch)
    c, w, r = _inputs()
    seen = set()
    pin, _ = r["1"]
    if attack == "early_p12":
        r["1"] = (pin, 11)
    elif attack == "after":
        r["1"] = (pin, 25)
    elif attack == "duplicate":
        seen.add(pin)
    elif attack == "changed":
        w["1"] = bytes(2560 * 24)
    elif attack == "absent":
        del r["3"]
    else:
        r["1"], r["2"] = r["2"], r["1"]
    with pytest.raises(Invalid):
        run._score("hf2", c, w, r, seen, Fake(), 0.2, None)


@pytest.mark.parametrize(
    "field",
    [
        "reverse",
        "fit",
        "plan",
        "exposures",
        "reports",
        "blockers",
        "schedules",
        "trace",
        "control",
        "physical_actions_measured",
    ],
)
def test_report_parity_and_reconstruction(monkeypatch, field):
    _stubs(monkeypatch)
    a, b = _make(), _make(True)
    if field == "reverse":
        b = deepcopy(a)
    elif field == "control":
        for q in (a, b):
            q["diagnostics"]["hf2"]["controls"]["added"] = 0
    elif field == "fit":
        b["fit"]["example"] = True
    elif field == "trace":
        b[field]["hf2"]["2"]["curve"] = "f" * 64
    elif field == "schedules":
        b[field] = a[field]
    elif field == "reports":
        for q in (a, b):
            q[field]["hf2"]["digest"] = "0" * 64
    elif field == "blockers":
        b[field] = []
    elif field == "physical_actions_measured":
        b[field] = 0
    else:
        b[field] = "f" * 64
    with pytest.raises(Invalid):
        run.compare(None, a, b)
