"""WN8-V. Scripted full-size grids without files, weights, audio or a GPU."""

from copy import deepcopy
from functools import lru_cache
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_wake_complete_score import synthetic_grid, ON, OFF, REJECT
from test_wake_journey_score import _closed
from test_wake_posterior_pairs import _no_window
import wake_encoder_votes as v

MODELS = (("old", 5), ("candidate", 8))
TORCH = object()


@lru_cache(maxsize=16)
def _fixture(marker, n):
    # Reuse byte patterns to bound resident memory. Slots are identified by
    # bank and original row, never by the frequency of any particular value.
    clip = np.full(n * 1280, marker / 32768, dtype="<f4")
    clip.setflags(write=False)
    half = np.full((4 * n, 1280), marker, dtype="<f2")
    return clip, sha(clip.tobytes()), half.astype("<f4"), sha(half.tobytes())


def _raw_cases():
    cases, info = fj._matrix([r for s in fj.SPLITS for r in _manifest(s)])
    rows = []
    for i, c in enumerate(cases.values()):
        t = _closed(c["samples"], first=31, last=33)
        t["voiced"] = 3
        if i % 11 == 0 and i < 11 * 105:
            _no_window({"trace": t})
        rows.append(dict(id=c["id"], trace=t, pcm_sha256=sha(c["id"].encode())))
    return cases, info["matrix_sha256"], rows


def _mark(split, monkeypatch):
    split.inventory = dict(
        windows_sha256=sha(encode(sorted(split.windows))),
        exposure_sha256=sha(encode(sorted(split.exposures))),
    )
    monkeypatch.setattr(v.inputs.front, "INVENTORY", sha(encode(split.inventory)))


@pytest.fixture
def sample(monkeypatch):
    before = json.loads(encode(synthetic_grid()))
    for bench in before.values():
        for r in bench[-34:]:
            _no_window(r)
    cases, pin, rows = _raw_cases()
    monkeypatch.setattr(v.inputs, "FJ", v.journey._inventory(rows))
    monkeypatch.setattr(v.journey, "MATRIX", pin)
    split = SimpleNamespace(exposures={"original"}, windows={"window"})
    _mark(split, monkeypatch)
    slots, values, frames, expected = [], [], [], []
    for b, (part, group) in enumerate(
        (("ba15", before["ba15"]), ("wn4v", before["wn4v"]), ("fj1", rows))
    ):
        for i, r in enumerate(group):
            tr = r["trace"]
            if tr["result"] == "closed":
                marker = 3 * b + 1 + i % 3
                clip, pin, x, digest = _fixture(marker, tr["end"] - tr["start"])
                slots.append((part, i, pin, clip))
                values.append(x)
                frames.append([part, i, pin, len(x), digest])
                if part == "fj1":
                    expected.append((5, marker))
                expected.append((8, marker))
    bank = v.inputs.Population(split, slots, before, cases, rows)
    assert len(values) == 2567
    return bank, values, sha(encode(frames)), expected


@pytest.fixture
def calls(monkeypatch):
    ledger = []

    def features(x):
        assert not x.flags.writeable
        return int(x[0] * 32768)

    def old(torch, net, params, feature):
        assert torch is TORCH and (net, params) == MODELS[0]
        ledger.append((5, feature))
        return OFF if feature == 8 else REJECT

    def candidate(torch, net, params, x):
        assert torch is TORCH and (net, params) == MODELS[1]
        assert not x.flags.writeable and x.shape[1] == 1280
        marker = int(x[0, 0])
        ledger.append((8, marker))
        return (REJECT, ON, OFF)[marker % 3]

    monkeypatch.setattr(v._BASE.data, "features", features)
    monkeypatch.setattr(v._BASE.model, "classify", old)
    monkeypatch.setattr(v.model, "classify", candidate)
    return ledger


def run(sample, reverse=False):
    bank, values, *_ = sample
    return v.evaluate(TORCH, bank, values, MODELS, reverse=reverse)


def test_opposite_computation_same_science_without_mutating_inputs(sample, calls):
    bank, values, seal, expected = sample
    saved = encode((bank.before, bank.cases, bank.journey_rows))
    forward, perf = run(sample)
    assert calls == expected
    calls.clear()
    backward, cost = run(sample, True)
    assert calls == list(reversed(expected))
    assert encode(forward) == encode(backward)
    assert forward["semantic_sha256"] == seal
    assert forward["ready"] == dict(ba15=1118, wn4v=350, fj1=1099)
    assert set(forward) == {
        "ready",
        "semantic_sha256",
        "observations",
        "journey_rows",
        "pairs",
        "journey",
    }
    for d in (perf, cost):
        v.check_cost(json.loads(encode(d)))
        assert {k: r["n"] for k, r in d.items()} == dict(
            mel=1099, baseline=1099, complete=2567
        )
    obs = forward["observations"]
    rows = forward["journey_rows"]
    assert obs["ba15"][0]["probs"] == ON and bank.before["ba15"][0]["probs"] == list(
        OFF
    )
    for b in obs:
        assert len(obs[b]) == len(bank.before[b])
        assert all(r["probs"] is None for r in obs[b][-34:])
        for left, right in zip(bank.before[b], obs[b], strict=True):
            assert left == dict(right, probs=left["probs"])
    assert len(rows) == 1204 and [r["id"] for r in rows] == list(bank.cases)
    assert sum(r["wn5"] is r["wn6"] is None for r in rows) == 105
    assert rows[1]["wn5"] == OFF and rows[1]["wn6"] == OFF
    assert rows[2]["wn5"] == REJECT and rows[2]["wn6"] == REJECT
    assert forward["pairs"] == v.pairs.compare(bank.before, obs)
    assert forward["journey"] == v.journey.score.summarize(bank.cases, rows)
    assert forward["pairs"]["arms"]["alone"]["discard"]
    assert forward["journey"]["discard"] and "exposed" in forward["journey"]["blockers"]
    # Returned mutable structures must not expose references into the source.
    obs["ba15"][0]["address"].clear()
    rows[0]["trace"].clear()
    assert saved == encode((bank.before, bank.cases, bank.journey_rows))
    assert values[0].flags.writeable and np.all(values[0] == 1)
    assert not bank.slots[0][3].flags.writeable


@pytest.mark.parametrize(
    "why",
    [
        "order",
        "missing_slot",
        "missing_matrix",
        "duplicate",
        "index_bool",
        "wrong_part",
        "bad_pin",
        "bad_length",
        "wrong_journey",
        "missing_id",
        "extra_field",
        "name",
        "abstention",
        "split",
        "exposure",
        "window",
        "invalid_matrix",
        "reverse",
    ],
)
def test_rejects_drift_without_selecting_a_replacement(sample, calls, monkeypatch, why):
    bank, values, *_ = sample
    slots = bank.slots
    part, i, pin, clip = slots[0]
    if why == "order":
        slots[0], slots[1] = slots[1], slots[0]
    elif why == "missing_slot":
        slots.pop()
    elif why == "missing_matrix":
        values.pop()
    elif why == "duplicate":
        slots[1] = slots[0]
    elif why == "index_bool":
        slots[0] = (part, False, pin, clip)
    elif why == "wrong_part":
        slots[0] = ("fj1", i, pin, clip)
    elif why == "bad_pin":
        slots[0] = (part, i, "f" * 64, clip)
    elif why == "bad_length":
        slots[0] = (part, i, v.inputs.key(clip[:-1280]), clip[:-1280])
    elif why == "wrong_journey":
        bank.journey_rows.reverse()
    elif why == "missing_id":
        del bank.journey_rows[0]["id"]
    elif why == "extra_field":
        bank.journey_rows[0]["wn6"] = REJECT
    elif why == "name":
        del bank.before["ba15"][0]["address"]["original"]
    elif why == "abstention":
        bank.before["ba15"][-1]["probs"] = REJECT
    elif why == "split":
        bank.split.windows.clear()
    elif why == "exposure":
        bank.split.exposures.add(bank.before["wn4v"][-1]["pcm_sha256"])
        _mark(bank.split, monkeypatch)
    elif why == "window":
        bank.split.windows.add(pin)
        _mark(bank.split, monkeypatch)
    elif why == "invalid_matrix":
        values[0] = values[0][:-4]
    with pytest.raises(Invalid):
        run(sample, reverse=0 if why == "reverse" else False)
    assert not calls


def test_equal_shapes_swapped_are_detectable_only_against_the_cache_seal(sample, calls):
    _, values, seal, _ = sample
    assert values[0].shape == values[1].shape
    values[0], values[1] = values[1], values[0]
    science, _ = run(sample)
    assert science["semantic_sha256"] != seal
    assert science["observations"]["ba15"][0]["probs"] == OFF


@pytest.mark.parametrize(
    "bad",
    [
        None,
        (0.0, 0.0, float("nan")),
        (0.0, 0.0, 1.1),
        (False, 0.0, 1.0),
        [0.0, 0.0, 1.0],
        (0.0, 0.0, 0.0),
    ],
)
def test_bad_votes_cannot_be_reported_as_valid_abstentions(sample, monkeypatch, bad):
    monkeypatch.setattr(v.model, "classify", lambda *_: bad)
    with pytest.raises(Invalid):
        run(sample)


def test_classifier_cannot_edit_the_original(sample, monkeypatch):
    def mutate(torch, net, params, x):
        x.setflags(write=True)
        x[0, 0] = 19
        return REJECT

    monkeypatch.setattr(v.model, "classify", mutate)
    with pytest.raises(Invalid):
        run(sample)
    assert sample[1][0][0, 0] == 1


@pytest.mark.parametrize(
    "why",
    [
        "f16",
        "f64",
        "fortran",
        "nonfinite",
        "unrepresentable",
        "large",
        "channels",
        "length",
        "rank",
        "nonarray",
    ],
)
def test_matrices_must_roundtrip_to_finite_cache_f16(why):
    x = np.zeros((36, 1280), dtype="<f4")
    if why == "f16":
        x = x.astype("<f2")
    elif why == "f64":
        x = x.astype("<f8")
    elif why == "fortran":
        x = np.asfortranarray(x)
    elif why == "nonfinite":
        x[0, 0] = np.inf
    elif why == "unrepresentable":
        x[0, 0] = 0.1
    elif why == "large":
        x[0, 0] = 65536
    elif why == "channels":
        x = x[:, :-1].copy()
    elif why == "length":
        x = x[:-1]
    elif why == "rank":
        x = x.reshape(36, 2, -1)
    elif why == "nonarray":
        x = None
    with pytest.raises(Invalid):
        v._view(x, 36)


def test_cost_rejects_changed_counts_nonfinite_extras_and_impossible_quantiles():
    perf = {k: dict(n=n, p50=0.0, p95=1.0, p99=2.0) for k, n in v._STAGES.items()}
    saved = deepcopy(perf)
    v.check_cost(perf)
    assert perf == saved
    with pytest.raises(Invalid):
        v.check_cost({**perf, "rss_kib": 100})
    for change in (
        dict(n=True),
        dict(n=1098),
        dict(p50=False),
        dict(p50=-0.01),
        dict(p99=0.0),
        dict(p99=float("inf")),
        dict(p95=float("nan")),
        dict(p99=10**400),
        dict(min=0),
    ):
        with pytest.raises(Invalid):
            v.check_cost(dict(perf, mel={**perf["mel"], **change}))
