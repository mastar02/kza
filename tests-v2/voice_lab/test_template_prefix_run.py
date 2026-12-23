"""DT751. Prove the first-alert audit on tiny in-memory synthetic banks."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import template_prefix_run as run


class Fake:
    def digest(self):
        return "b" * 64

    def score(self, raw, vad):
        n = len(raw) // 2560
        i = raw[0]
        # First case is absent, last is false on a control.
        curve = np.full(n, -1.0)
        if i in (2, 3) and n >= 5:
            curve[4] = 0.21
        return (None if i == 1 or n == 1 else 1), curve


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
    monkeypatch.setattr(run, "_learn", lambda _: ([], set()))
    monkeypatch.setattr(run.dt.front, "engine", lambda _: None)
    # Independent VAD oracle for the three invented S16 waves.
    monkeypatch.setattr(run.dt.front, "_first", lambda _, x: None if x[0] == 257 else 1)
    monkeypatch.setattr(
        run.dt,
        "fit",
        lambda *_: (Fake(), 0.2, dict(example=1, template_sha256="b" * 64)),
    )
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
                fit=dict(example=1, template_sha256="b" * 64),
                exposures=sha(encode([])),
                trace=dict(hf2=rows),
                reports=dict(hf2=report),
                diagnostics=dict(hf2=panels),
                timings=dict(hf2=t),
                schedules=dict(hf2=sha(encode(list(rows.items())))),
                **run._FLAGS,
            )
        )
    )


def test_count_abstention_and_do_not_erase_control(monkeypatch, tmp_path):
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
    verdict = run.compare(tmp_path.resolve(), direct, inverse)
    assert verdict["prefixes"] == 3 * 24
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
def test_report_parity_and_reconstruction(monkeypatch, field, tmp_path):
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
        run.compare(tmp_path.resolve(), a, b)


@pytest.mark.parametrize(
    "field",
    [
        "absent_clock",
        "timing_count",
        "negative",
        "backwards",
        "extra_trace",
        "extra_schedule",
        "same_fit",
        "same_exposure",
        "same_curve",
        "extra_field",
        "extra_row",
        "bad_clock",
        "leaked",
    ],
)
def test_reject_same_damage_in_two_runs(monkeypatch, tmp_path, field):
    _stubs(monkeypatch)
    direct, inverse = _make(), _make(True)
    for rev, q in ((False, direct), (True, inverse)):
        bank = q["trace"]["hf2"]
        t = q["timings"]["hf2"]["wall"]
        if field == "absent_clock":
            del q["timings"]
        elif field == "timing_count":
            t["ms"]["n"] = 4
        elif field == "negative":
            t["total_ns"] = -1
        elif field == "backwards":
            t["ms"]["p95"] = -1
        elif field == "extra_trace":
            q["trace"]["wn4"] = {}
        elif field == "extra_schedule":
            q["schedules"]["ba1"] = "d" * 64
        elif field == "same_fit":
            q["fit"]["example"] = True
        elif field == "same_exposure":
            q["exposures"] = "a" * 64
        elif field == "extra_field":
            q["message"] = True
        elif field == "leaked":
            leaked = bank["1"]["pcm"]
            monkeypatch.setattr(run, "_learn", lambda _: ([], {leaked}))
            q["exposures"] = sha(encode([leaked]))
        else:
            if field == "extra_row":
                bank["2"]["debug"] = True
            elif field == "bad_clock":
                bank["2"]["vad"] = 0
            else:
                bank["2"]["curve"] = "0" * 64
            q["schedules"]["hf2"] = sha(
                encode([(k, bank[k]) for k in run._order(_inputs()[0], rev)])
            )
    with pytest.raises(Invalid):
        run.compare(tmp_path.resolve(), direct, inverse)


def test_pair_requires_external_root(monkeypatch):
    _stubs(monkeypatch)
    for path in (None, run.exp.LAB):
        with pytest.raises(Invalid):
            run.compare(path, _make(), _make(True))


@pytest.mark.parametrize("frames", [5, 15, 23])
def test_prefix_replay_rejects_one_lookahead(monkeypatch, tmp_path, frames):
    _stubs(monkeypatch)
    direct, inverse = _make(), _make(True)
    original = Fake.score

    def dishonest(self, b, vad):
        f, curve = original(self, b, vad)
        if len(b) == frames * 2560 and b[0] == 2:
            curve[4] = 0.0
        return f, curve

    monkeypatch.setattr(Fake, "score", dishonest)
    with pytest.raises(Invalid, match="^dt751_prefix$"):
        run.compare(tmp_path.resolve(), direct, inverse)


@pytest.mark.parametrize(
    "frames, error, kind",
    [
        (24, "curve", "shape"),
        (24, "curve", "short"),
        (24, "curve", "high"),
        (24, "curve", "low"),
        (24, "curve", "nonfinite"),
        (24, "curve", "list"),
        (15, "prefix", "short"),
        (5, "prefix", "bits"),
        (5, "prefix", "bool"),
        (24, "tail", "after"),
        (24, "tail", "before"),
        (24, "tail", "absent"),
    ],
)
def test_malformed_or_outside_horizon(monkeypatch, tmp_path, frames, error, kind):
    _stubs(monkeypatch)
    original = Fake.score

    def broken(self, raw, vad):
        f, x = original(self, raw, vad)
        if raw[0] != (1 if kind == "absent" else 2):
            return f, x
        if kind in ("before", "absent"):
            x[0] = 0.2  # Consistent on every prefix, no crossing, but not the floor.
            return f, x
        if len(x) != frames:
            return f, x
        if kind == "shape":
            return f, x[:, None]
        if kind == "short":
            return f, x[:-1]
        if kind == "list":
            return f, x.tolist()
        if kind == "bits":
            return f, x.view(np.uint64)  # identical bytes, invalid margins
        if kind == "bool":
            return True, x
        if kind == "after":
            x[14] = 0.4
        else:
            x[4] = {"high": 0.51, "low": -1.01, "nonfinite": np.nan}[kind]
        return f, x

    shared = kind in ("before", "absent")
    if shared:
        monkeypatch.setattr(Fake, "score", broken)
    direct, inverse = _make(), _make(True)
    if not shared:
        monkeypatch.setattr(Fake, "score", broken)
    with pytest.raises(Invalid, match=f"^dt751_{error}$"):
        run.compare(tmp_path.resolve(), direct, inverse)


def test_shared_onset_error_disagrees_with_vad(monkeypatch, tmp_path):
    _stubs(monkeypatch)
    original = Fake.score

    def shifted(self, raw, vad):
        f, x = original(self, raw, vad)
        return (0 if raw[0] == 2 else f), x

    monkeypatch.setattr(Fake, "score", shifted)
    with pytest.raises(Invalid, match="^dt751_vad$"):
        run.compare(tmp_path.resolve(), _make(), _make(True))


@pytest.mark.parametrize("field", ["pcm", "vad", "curve", "p12", "segmental", "union"])
def test_common_scoring_defect_cannot_certify_its_own_trace(
    monkeypatch, tmp_path, field
):
    _stubs(monkeypatch)
    original = run._score

    def damaged(*args):
        report, panels, rows, timing = original(*args)
        row = rows["2"]
        if field in ("pcm", "curve"):
            row[field] = "f" * 64
        elif field == "vad":
            row[field] = True  # equal to 1 with a loose comparison
        else:
            row["first"][field] = 12
        return report, panels, rows, timing

    # Both traversals, both schedule digests and replay share the same defect.
    monkeypatch.setattr(run, "_score", damaged)
    with pytest.raises(Invalid, match="^dt751_row$"):
        run.compare(tmp_path.resolve(), _make(), _make(True))


@pytest.mark.parametrize("defect", [None, "inclusive", "ignore_p12"])
def test_strict_first_tick_and_union_at_the_last_valid_frame(
    monkeypatch, tmp_path, defect
):
    _stubs(monkeypatch)
    cases, waves, refs = _inputs()
    refs = {k: (pin, 12) for k, (pin, _) in refs.items()}
    monkeypatch.setattr(run, "_sealed", lambda _: {"hf2": refs})
    monkeypatch.setattr(
        run,
        "_waves",
        lambda _, name, rev: (cases, {k: waves[k] for k in run._order(cases, rev)}),
    )
    original = Fake.score

    def scoring(self, raw, vad):
        f, x = original(self, raw, vad)
        if raw[0] == 2 and len(x) >= 5:
            x[4] = 0.2  # Exactly the cut. First strict alert is f + 12, tick 14.
            if len(x) >= 14:
                x[13] = 0.3
        return f, x

    monkeypatch.setattr(Fake, "score", scoring)
    if defect == "inclusive":
        cross = run.dt.crossing
        monkeypatch.setattr(
            run.dt, "crossing", lambda x, cut: cross(x, float(np.nextafter(cut, 0)))
        )
    if defect == "ignore_p12":
        monkeypatch.setattr(
            run.grid, "_first", lambda p, t: dict(p12=p, segmental=t, union=t or p)
        )
    root = tmp_path.resolve()
    direct, inverse = run.evaluate(root, False), run.evaluate(root, True)
    if defect:
        with pytest.raises(Invalid, match="^dt751_row$"):
            run.compare(root, direct, inverse)
    else:
        rows = direct["trace"]["hf2"]
        assert rows["2"]["first"] == dict(p12=12, segmental=14, union=12)
        assert rows["3"]["first"] == dict(p12=12, segmental=5, union=5)
        assert run.compare(root, direct, inverse)["prefixes"] == 72


@pytest.mark.parametrize("field", ["pin", "clock"])
def test_reconstruction_must_match_the_actual_targets(monkeypatch, tmp_path, field):
    _stubs(monkeypatch)
    refs = _inputs()[2]
    refs["2"] = ("a" * 64, None) if field == "pin" else (refs["2"][0], 11)
    monkeypatch.setattr(run, "_sealed", lambda _: {"hf2": refs})
    original = run._score

    def stale(name, cases, audio, _targets, *rest):
        return original(name, cases, audio, _inputs()[2], *rest)

    monkeypatch.setattr(run, "_score", stale)
    with pytest.raises(Invalid, match="^dt751_reference$"):
        run.compare(tmp_path.resolve(), _make(), _make(True))
