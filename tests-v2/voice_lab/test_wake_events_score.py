"""WN12-S. Full synthetic ledgers, no files, accelerators or models."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_wake_complete_score import OFF, ON, REJECT, synthetic_grid
from test_wake_encoder_votes import _mark, _raw_cases
from test_wake_journey_score import _closed
from test_wake_posterior_pairs import _no_window
import wake_events_score as s

SEAL = "8" * 64


def _science(bank, *, ba15=(), wn4v=(), fj1=()):
    observations = deepcopy(bank.before)
    rows = []
    for r in bank.journey_rows:
        v = REJECT if r["trace"]["result"] == "closed" else None
        rows.append(dict(deepcopy(r), wn5=v, wn6=v))
    for group, key, changes in (
        (observations["ba15"], "probs", ba15),
        (observations["wn4v"], "probs", wn4v),
        (rows, "wn6", fj1),
    ):
        for i, value in changes:
            assert group[i][key] is not None
            group[i][key] = value
    return dict(
        ready=dict(ba15=1118, wn4v=350, fj1=1099),
        semantic_sha256=SEAL,
        observations=observations,
        journey_rows=rows,
        pairs=s.pairs.compare(bank.before, observations),
        journey=s.journey.score.summarize(bank.cases, rows),
    )


@pytest.fixture(scope="module")
def ledger():
    before = json.loads(encode(synthetic_grid()))
    for group in before.values():
        for row in group[-34:]:
            _no_window(row)
    before["ba15"][15]["end"] += 1
    cases, matrix, rows = _raw_cases()
    for r in rows:
        if r["trace"]["result"] == "closed":
            r["trace"] = _closed(r["trace"]["samples"])
    split = SimpleNamespace(exposures={"source"}, windows={"fit"})
    clips, slots = {}, []
    for name, group in (*before.items(), ("fj1", rows)):
        for i, r in enumerate(group):
            t = r["trace"]
            if t["result"] == "closed":
                n = t["end"] - t["start"]
                if n not in clips:
                    x = np.full(n * 1280, n / 32768, dtype="<f4")
                    clips[n] = (sha(x.tobytes()), x)
                slots.append((name, i, *clips[n]))
    bank = s.votes.inputs.Population(split, slots, before, cases, rows)
    with pytest.MonkeyPatch.context() as patch:
        _mark(split, patch)
        patch.setattr(s.votes.inputs, "FJ", s.journey._inventory(rows))
        patch.setattr(s.journey, "MATRIX", matrix)
        patch.setattr(s.wn8_run, "TRANSFER", sha(encode(bank.inventory())))
        for _, x in clips.values():
            x.setflags(write=True)
        yield bank, _science(bank)


def test_aggregate_gain_even_if_some_banks_do_not_improve(ledger):
    bank, original = ledger
    candidate = _science(bank, ba15=[(1, OFF)])
    old = json.loads(encode(original))
    frozen = encode([old, candidate, bank.before, bank.journey_rows])
    result = s.summarize(bank, old, candidate)
    assert frozen == encode([old, candidate, bank.before, bank.journey_rows])
    assert all(clip.flags.writeable for *_, clip in bank.slots)
    assert not result["discard"] and result["blockers"] == []
    assert not result["production_authorized"] and not result["independent_validation"]
    assert result["net_gain"] == 1 and result["arm"] == "alone"
    assert (result["n"], result["closed"], result["missing"]) == (2740, 2567, 173)
    assert result["ready"] == old["ready"]
    assert result["vs_wn5"] == result["vs_wn8"]
    assert [
        result["totals"][key]["correct_complete"] for key in ("wn5", "wn8", "wn12")
    ] == [2, 2, 3]
    assert result["vs_wn8"]["ba15"]["off_gained"] == [1]
    assert result["vs_wn8"]["ba15"]["changes"] == [
        dict(
            index=1, before=None, after="off", target="off", covered=True, literal=True
        )
    ]
    for b, n, ctl, other, off, literal in (
        ("ba15", 1152, 960, 64, 80, 16),
        ("wn4v", 384, 320, 32, 16, 0),
        ("fj1", 1204, 982, 112, 48, 6),
    ):
        group = result["vs_wn8"][b]
        assert group["total"]["n"] == n
        assert (
            sum(group[k]["n"] for k in ("on", "off", "controls", "other_requests")) == n
        )
        assert (group["controls"]["n"], group["other_requests"]["n"]) == (ctl, other)
        assert group["off"]["n"] == off
        assert group["literal"]["n"] == literal
        assert group["variants"]["n"] == off - literal
    assert result == s.summarize(bank, original, json.loads(encode(candidate)))
    text = encode(result)
    assert b"pcm_sha256" not in text and bank.journey_rows[0]["id"].encode() not in text


def test_every_lost_off_is_kept_despite_compensation_and_strict_net_gain(ledger):
    bank, _ = ledger
    old_off, new_off = [
        i
        for i, r in enumerate(bank.before["wn4v"])
        if r["category"] == "request" and r["item"] == "off" and r["probs"] is not None
    ][:2]

    def off(rows):
        return [(i, OFF) for i in rows]

    a = _science(bank, ba15=off([1, 4, 24]), wn4v=off([old_off]), fj1=off([2, 8, 14]))
    b = _science(bank, ba15=off([2, 5, 25]), wn4v=off([new_off]), fj1=off([3, 9, 15]))
    r = s.summarize(bank, a, b)
    assert r["discard"] and r["net_gain"] == 7
    assert r["blockers"] == ["ba15_off_loss", "fj1_off_loss", "wn4v_off_loss"]
    assert r["totals"]["wn8"] == r["totals"]["wn12"]
    for name, losses, gains in (
        ("ba15", [1, 4, 24], [2, 5, 25]),
        ("wn4v", [old_off], [new_off]),
        ("fj1", [2, 8, 14], [3, 9, 15]),
    ):
        group = r["vs_wn8"][name]
        assert group["off_lost"] == losses and group["off_gained"] == gains
        assert group["literal"]["lost"] == int(name != "wn4v")
        assert group["variants"]["lost"] == len(losses) - int(name != "wn4v")
        assert not r["vs_wn5"][name]["off_lost"]


def test_exposures_including_other_requests_cuts_and_inversion(ledger):
    bank, _ = ledger
    ref = _science(bank, ba15=[(48, ON)])
    new = _science(
        bank, ba15=[(1, OFF), (15, OFF), (16, OFF), (48, ON)], fj1=[(18, ON), (34, OFF)]
    )
    r = s.summarize(bank, ref, new)
    assert r["discard"] and r["net_gain"] == 1
    assert r["blockers"] == [
        "ba15_exposed",
        "ba15_incomplete_positive",
        "ba15_wrong_direction",
        "fj1_exposed",
    ]
    assert r["vs_wn8"]["ba15"]["controls"]["risks"]["exposed"]["retained"] == 1
    for k in ("controls", "other_requests"):
        assert r["vs_wn8"]["fj1"][k]["after"]["exposed"] == 1
    assert r["totals"]["wn12"]["cut_end"] == 1


def test_equal_total_is_insufficient(ledger):
    bank, base = ledger
    assert s.summarize(bank, base, base)["blockers"] == ["no_net_gain"]


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("unknown", "wn12s_science"),
        ("ready", "wn12s_science"),
        ("shape", "wn12s_science"),
        ("old_arm", "wn12s_rebuild"),
        ("numeric", "wn12s_rebuild"),
        ("probability", "wn12s_rebuild"),
        ("fj_missing", "wn7m_probs"),
        ("ba_missing", "wn5s_probs"),
        ("order", "wn7m_row"),
        ("history", "wn6p_drift"),
    ],
)
def test_drift_never_counts_as_a_vote(ledger, fault, reason):
    bank, base = ledger
    row = deepcopy(base)
    if fault == "unknown":
        row["unexpected"] = True
    elif fault == "ready":
        row["ready"]["ba15"] = 1118.0
    elif fault == "shape":
        row["semantic_sha256"] = "not-a-pin"
    elif fault == "old_arm":
        row["pairs"]["arms"]["original"]["blockers"].append("stale")
    elif fault == "numeric":
        row["journey"]["literal"]["lost"] = (
            False  # Equal to 0, not the same serialized type.
        )
    elif fault == "probability":
        row["observations"]["ba15"][0]["probs"] = (0.0, 1.0, 0.0)
    elif fault == "fj_missing":
        row["journey_rows"][0]["wn6"] = REJECT
    elif fault == "ba_missing":
        row["observations"]["ba15"][-1]["probs"] = REJECT
    elif fault == "order":
        row["journey_rows"][:2] = reversed(row["journey_rows"][:2])
    else:
        row["observations"]["wn4v"][0]["address"]["augmented"] = 0.0
    with pytest.raises(Invalid, match=reason):
        s._science(bank, row, base["ready"])


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("seal", "wn12s_matrices"),
        ("wn5", "wn12s_baseline"),
        ("pin", "wn12s_rebuild"),
        ("inventory", "wn12s_agenda"),
    ],
)
def test_rebuilt_but_different_sources_are_rejected(ledger, monkeypatch, fault, reason):
    bank, base = ledger
    candidate = deepcopy(base)
    if fault == "seal":
        candidate["semantic_sha256"] = "a" * 64
    elif fault == "inventory":
        monkeypatch.setattr(s.wn8_run, "TRANSFER", "f" * 64)
    else:
        row = candidate["journey_rows"][1]
        if fault == "wn5":
            row["wn5"] = (0.0, 0.005, 0.995)
        else:
            row["pcm_sha256"] = "a" * 64
        candidate["journey"] = s.journey.score.summarize(
            bank.cases, candidate["journey_rows"]
        )
    with pytest.raises(Invalid, match=reason):
        s.summarize(bank, base, candidate)
