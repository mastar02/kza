"""WN10-E. Signed inventory geometry, exact boundaries and CPU replay doubles."""

from copy import deepcopy
from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import private_literal_drift as drift
import private_literal_drift_inputs as inputs
import private_literal_drift_score as score
from test_boundary_trace import _manifest
import test_private_literal_run as direct_fixtures
import test_wake_literal_score as wn9

grid = wn9.grid
sample = wn9.sample
tiny = direct_fixtures.tiny


def history(bank):
    return {
        **bank.before,
        "fj1": [
            dict(bank.cases[row["id"]], trace=row["trace"]) for row in bank.journey_rows
        ],
    }


def test_full_frozen_geometry_preserves_omissions_and_third_party_controls(grid):
    bank, masses, _ = grid
    wn9._script(grid)
    before = score.judge.summarize(*grid)["rules"]
    ledger = history(bank)
    modified = masses.copy()
    refs = [0, 0, 0]
    for part, reason, new in (
        ("ba15", "confusable", wn9._mass(1, 0.001)),
        ("wn4v", "negated", wn9._mass(2, 0.01)),
        ("fj1", "withdrawal", wn9._mass(0, 0.2)),
    ):
        j = next(
            k
            for k, (b, i, _, _) in enumerate(bank.slots)
            if b == part and score.judge._reference(b, ledger[b][i])[2] == reason
        )
        modified[j] = new
    rows = []
    rechecked = {}
    for k, ((b, i, pin, clip), old, new) in enumerate(
        zip(bank.slots, masses, modified, strict=True)
    ):
        if old != new:
            rechecked[k] = (new, dict(changed_cells=1))
            for j, rule in enumerate(score.THRESHOLDS):
                refs[j] += int(score.choice(old, rule) != score.choice(new, rule))
        rows.append([[b, i, pin, len(clip)], score._vote(new), 1])
    receipt = dict(
        rows=rows,
        differences={f"changed_{i}": n for i, n in enumerate(refs, 1)},
        needs_analysis=True,
    )
    doc = score.reconcile(ledger, before, receipt, masses, rechecked)
    assert (doc["waves"], doc["closed"], doc["without_window"]) == (2740, 2567, 173)
    assert doc["discordant_windows"] == 3 and refs == [3, 2, 1]
    assert [d["truth"]["control"] for d in doc["changes"]] == [
        "confusable",
        "negated",
        "withdrawal",
    ]
    assert [doc["rules"][n]["changes"] for n in score.THRESHOLDS] == refs
    assert doc["rules"]["literal"]["after"]["fj1"]["controls"]["control_positive"] == 1
    assert doc["rules"]["literal"]["after"]["discard"]
    assert "wn4v_outside_positive" in doc["rules"]["literal"]["after"]["blockers"]
    raw = encode(doc)
    assert not any(
        v in raw
        for v in (
            b"pcm_sha256",
            b"wn6_positive",
            b"transcript",
            b"Nexa",
            bank.slots[0][2].encode(),
        )
    )
    bad = deepcopy(before)
    bad["floor_1e_1"]["ba15"]["total"]["cut_end"] += 1
    with pytest.raises(Invalid, match="drift_wn9_recount"):
        score.reconcile(ledger, bad, receipt, masses, rechecked)
    with pytest.raises(Invalid, match="drift_missing"):
        score.reconcile(ledger, before, receipt, masses, {})
    with pytest.raises(Invalid, match="drift_excess"):
        score.reconcile(ledger, before, receipt, masses, rechecked | {-1: None})
    receipt["rows"][0][0][1] += 1
    with pytest.raises(Invalid, match="drift_order"):
        score.reconcile(ledger, before, receipt, masses, rechecked)


@pytest.mark.parametrize("rule", score.THRESHOLDS)
@pytest.mark.parametrize("i", range(4))
def test_exact_floor_inclusive_for_every_position(i, rule):
    floor = score.judge._RULES[rule]
    m = wn9._mass(i, floor)
    below = wn9._mass(i, math.nextafter(floor, 0))
    item = score.explain(below, m, rule)
    assert item["before"] is None and item["after"] == score.CLASSES[i + 1]
    assert item["predicates_changed"] == ["floor"] and item["after_margin"] == 0
    assert score.explain(m, below, rule)["before"] == score.CLASSES[i + 1]


def test_strict_rivals_ties_and_simultaneous_changes():
    both = (0.125, 0.03125, 0.0, 0.0)
    lower = (0.125, math.nextafter(0.03125, 0), 0.0, 0.0)
    assert not score.evidence(both)["dominates"]
    item = score.explain(lower, both, "literal")
    assert item["predicates_changed"] == ["rivals"] and item["after"] is None
    switched = score.explain(lower, (0.0, 0.0, 0.125, 0.0), "literal")
    assert (
        switched["predicates_changed"] == ["winner"] and switched["after"] == "on_desk"
    )
    tie = (0.001, 0.001, 0.0, 0.0)
    assert score.evidence(tie)["winner"] is None
    assert score.explain(lower, tie, "literal")["predicates_changed"] == [
        "floor",
        "rivals",
        "winner",
    ]


@pytest.mark.parametrize(
    "bad",
    [
        (1.0,),
        (0.0, 0.0, -1.0, 0.0),
        (1.0, 1.0, 0.0, 0.0),
        (True, 0.0, 0.0, 0.0),
        (math.nan, 0.0, 0.0, 0.0),
    ],
)
def test_bad_masses_rejected(bad):
    with pytest.raises(Invalid):
        score.evidence(bad)


def probs(i):
    p = np.zeros((15, 41), dtype="<f4")
    p[:, i] = 1
    return p


def test_posterior_delta_is_a_reduction_without_values_or_padded_rows():
    a, b = probs(1), probs(1)
    b[0] = probs(3)[0]
    b[2, 1], b[2, 2] = 0.75, 0.25
    result = score.posterior_delta(a, b)
    assert result["changed_cells"] == 4 and result["changed_frames"] == 2
    assert result["changed_argmax"] == 1 and result["max_abs"] == 1.0
    assert result["max_frame_l1"] == 2.0 and result["frames"] == 15
    for bad in (b[1:], b.astype("f8"), b * 2):
        with pytest.raises(Invalid):
            score.posterior_delta(a, bad)


@dataclass
class Reading:
    samples: int
    label: int
    band: int


@pytest.fixture
def replay(monkeypatch):
    calls = []
    fresh = []

    class Reader:
        def __init__(self, assets):
            self._session = object()

        def evaluate(self, clip, *, stop):
            assert not stop()
            i = int(clip[0] * 32768)
            calls.append(i)
            return Reading(len(clip), i, 2)

    ml = SimpleNamespace(
        LiteralProbe=Reader,
        LiteralReading=Reading,
        _masses=lambda p: wn9._mass(int(p.argmax(axis=1)[0]) - 1),
    )

    def posterior(session, clip):
        p = probs(int(clip[0] * 32768))
        fresh.append(p)
        return p

    def original(ml, slot, p):
        return score._vote(ml._masses(p))

    monkeypatch.setattr(inputs.data.prior.front, "posterior", posterior)
    monkeypatch.setattr(inputs.direct, "_original", original)
    cases = []
    for i in (1, 2):
        clip = np.full(5120, i / 32768, dtype="<f4")
        slot = ("ba15", i, inputs.data.prior.inputs.key(clip), clip)
        cases.append(inputs.Conflict(i, slot, probs(0), (0, 0), (i, 2)))
    return ml, cases, calls, fresh


def test_two_fresh_directions_exactly_and_explicit_scratch_cleanup(tmp_path, replay):
    ml, cases, calls, fresh = replay
    a = drift.repeat(tmp_path, ml, cases, False)
    b = drift.repeat(tmp_path, ml, cases, True)
    assert a == b and calls == [1, 2, 2, 1]
    assert all(not p.any() for p in fresh)
    assert all(c.prob.any() for c in cases)
    assert drift.repeat(tmp_path, ml, [], False) == {} and len(calls) == 4


@pytest.mark.parametrize("bad", ["unavailable", "matrix", "vote", "pcm", "duplicate"])
def test_never_skip_a_discordant_row(tmp_path, replay, monkeypatch, bad):
    ml, cases, _, fresh = replay
    if bad == "unavailable":
        monkeypatch.setattr(ml.LiteralProbe, "evaluate", lambda *a, **kw: None)
    elif bad == "matrix":
        monkeypatch.setattr(inputs.data.prior.front, "posterior", lambda *_: probs(0))
    elif bad == "vote":
        monkeypatch.setattr(inputs.direct, "_original", lambda *_: [0, 0])
    elif bad == "pcm":
        cases[0].slot[3][0] = 0
    else:
        cases.append(cases[0])
    with pytest.raises(Invalid):
        drift.repeat(tmp_path, ml, cases, False)
    assert all(not p.any() for p in fresh)


def test_sealed_rebuild_repeats_in_reverse_and_detects_changed_cells(
    tmp_path, monkeypatch, replay
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    ml, cases, calls, _ = replay
    pin = "a" * 64
    reviews = ["b" * 64, "c" * 64]
    monkeypatch.setattr(inputs, "source", lambda *_: dict(sealed=True))
    monkeypatch.setattr(inputs.direct, "_worker", lambda: (ml, dict(ort="1.32.0")))
    monkeypatch.setattr(inputs, "history", lambda *_: ({}, {}))
    monkeypatch.setattr(inputs, "evidence", lambda *_: ("x", {}, [], cases))
    monkeypatch.setattr(score, "reconcile", lambda *args: dict(n=len(args[-1])))
    seal = drift.run(root, pin, reviews)
    out = root / drift.FILE
    assert sha(out.read_bytes()) == seal and out.stat().st_mode & 0o777 == 0o600
    with pytest.raises(Invalid):
        drift.run(root, pin, reviews)
    assert drift.run(root, pin, reviews, seal) == seal
    assert calls == [1, 2, 2, 1, 2, 1, 1, 2]
    out.write_bytes(out.read_bytes() + b" ")
    with pytest.raises(Invalid):
        drift.run(root, pin, reviews, seal)
    with pytest.raises(Invalid):
        drift.run(root, pin, reviews, sha(out.read_bytes()))
    orig = drift.repeat

    def mismatch(*args):
        result = orig(*args)
        if args[-1]:
            result[1] = ("0" * 64, *result[1][1:])
        return result

    monkeypatch.setattr(drift, "repeat", mismatch)
    with pytest.raises(Invalid, match="drift_changed_order"):
        drift.result(root, pin, reviews)


def test_manifest_geometry_ignores_other_models_but_fails_on_substitution(
    tmp_path, monkeypatch, sample
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank, *_ = sample
    pins = {}
    for split in inputs.fj.SPLITS:
        raw = b"".join(encode(row) for row in _manifest(split))
        pins[split] = sha(raw)
        (root / split).mkdir()
        (root / split / "manifest.jsonl").write_bytes(raw)
    monkeypatch.setattr(inputs.fj, "BANKS", pins)
    rows = [dict(r, wn6="not_a_prediction") for r in bank.journey_rows]
    witness = dict(
        production_authorized=False,
        synthetic_only=True,
        replica=1,
        matrix=inputs.wn9.journey.MATRIX,
        transfer_agenda=inputs.data.prior.AGENDA,
        inventory=inputs.wn9.inputs.FJ,
        science=dict(journey_rows=rows),
    )

    def save():
        path = root / "wn8-transfer1.json"
        raw = encode(witness)
        path.write_bytes(raw)
        path.chmod(0o600)
        monkeypatch.setattr(inputs, "W8", sha(raw))

    save()
    cases = inputs._history(root)
    assert len(cases) == 1204
    assert sum(r["trace"]["result"] == "closed" for r in cases) == 1099
    assert not any({"wn6", "text", "id", "pcm_sha256"} & r.keys() for r in cases)
    rows[1], rows[2] = rows[2], rows[1]
    save()
    with pytest.raises(Invalid, match="drift_geometry"):
        inputs._history(root)
    rows[1], rows[2] = rows[2], rows[1]
    save()
    (root / "tune" / "manifest.jsonl").write_bytes(b"{}\n")
    with pytest.raises(Invalid, match="sm1_changed"):
        inputs._history(root)


def test_authenticated_rebind_rejects_reordering_or_resealing_changed_counts(
    tiny, monkeypatch
):
    ml, calls = direct_fixtures.runner(tiny, monkeypatch)
    monkeypatch.setattr(inputs.uds, "ORIGINAL", sha(encode(drift.direct._source())))
    monkeypatch.setattr(inputs.uds, "PRODUCER", "abc")
    pin = "c" * 64
    seals = [drift.direct._measure(tiny.root, pin, i) for i in (1, 2)]
    calls.clear()
    key, report, masses, conflicts = inputs.evidence(
        tiny.root, pin, seals, ml, dict(test=True)
    )
    assert key == report["semantic_sha256"]
    assert len(masses) == 3 and not calls and not conflicts
    with pytest.raises(Invalid):
        inputs.evidence(tiny.root, pin, seals[::-1], ml, dict(test=True))
    path = tiny.root / drift.direct.FILES[1]
    obj = drift.store.record(path.read_bytes(), "test")
    obj["differences"]["changed_1"] += 1
    path.write_bytes(encode(obj))
    seals[1] = sha(path.read_bytes())
    with pytest.raises(Invalid, match="drift_rebuild"):
        inputs.evidence(tiny.root, pin, seals, ml, dict(test=True))
