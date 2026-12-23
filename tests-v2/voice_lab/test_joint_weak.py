"""NV712. Label isolation, cross-bank identity, paired P12 and decision clocks."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import joint_weak as lab
from test_wake_address_front import Vad
from test_weak_bound import _feed, _probe


@pytest.mark.parametrize("p12", [None, 12, 16, 17, 18, 19, 32])
@pytest.mark.parametrize("weak", [0.0, 0.55, 0.89, 0.90])
def test_both_reference_paths_reconstruct_the_same_opportunity(p12, weak):
    scores = _feed({16: weak, p12: 1.0})
    raw, expected = _probe(scores, scores)
    pcm = np.frombuffer(raw, "<i2").astype(np.float32) / np.float32(32768)
    pcm.flags.writeable = False
    actual = lab._grid_anchor(
        pcm,
        lambda p: list(range(1, len(p) // 1280 + 1)),
        lambda w: scores[w[-1] - 1],
        Vad(0),
    )
    assert actual == {k: expected[k] for k in ("first", "window", "scores")}


def test_cross_bank_and_training_wave_reuse_rejected():
    reader = SimpleNamespace(exposures=frozenset([sha(b"training")]))
    seen = set()
    with pytest.raises(Invalid, match="nv712_overlap"):
        lab._open(b"training", seen, reader)
    assert not seen
    assert lab._open(b"unseen", seen, reader) == sha(b"unseen")
    with pytest.raises(Invalid, match="nv712_overlap"):
        lab._open(b"unseen", seen, reader)


def _row(p12=18, wait=80_000_001):
    scores = _feed({16: 0.68, p12: 1.0})
    raw, anchor = _probe(scores, scores)
    seen = []

    def reader(clip):
        seen.append(clip)
        return 0.99, 1.0, True

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            lab.deadline.time, "perf_counter_ns", iter((10, 10 + wait)).__next__
        )
        row = lab._finish(raw, sha(raw), anchor, 77, reader)
    assert seen == [bytes(3 * 2560) + raw[: 16 * 2560]]
    return row


def test_reference_cost_does_not_move_the_confirmation_clock():
    row = _row(p12=17)
    assert row["completion"] == 18
    assert row["first"] == dict(p12=17, segmental=18, union=17)
    assert row["elapsed_ns"] == 80_000_001 and row["reference_ns"] == 77
    assert row["probabilities"] == (0.99, 1.0) and row["votes"] == (True, True, True)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("error", ["none", "order", "lost", "crossing", "wave", "bool"])
def test_grid_alignment_validates_the_position_not_just_the_count(reverse, error):
    rows = {"a": _row(), "b": dict(_row(19), pcm=sha(b"b"))}
    cases = {k: dict(pcm_sha256=v["pcm"]) for k, v in rows.items()}
    keys = lab._order(cases, reverse)
    hits = {k: rows[k]["first"].copy() for k in keys}
    pending = [rows[k] for k in keys]
    if error == "order":
        hits = dict(reversed(hits.items()))
    elif error == "lost":
        pending.pop()
    elif error == "crossing":
        hits["b"]["p12"] = None
    elif error == "wave":
        pending.reverse()
    elif error == "bool":
        hits["a"]["p12"] = True
    else:
        output = lab._align(cases, hits, pending, reverse)
        assert output == rows and list(output) == keys
        return
    with pytest.raises(Invalid, match="nv712_grid"):
        lab._align(cases, hits, pending, reverse)


def _runs():
    direct = dict(
        replica=1,
        exposures="verified",
        blockers=["keep"],
        trace={},
        reports={},
        diagnostics={},
    )
    for name in lab.BANKS:
        direct["trace"][name] = {"a": _row(), "b": _row(19)}
        direct["reports"][name] = {"bank": name}
        direct["diagnostics"][name] = dict(
            bank_sha256=sha(name.encode()), panels={"n": 2}
        )
    inverse = deepcopy(direct)
    inverse["replica"] = 2
    for name, rows in direct["trace"].items():
        inverse["trace"][name] = deepcopy(dict(reversed(rows.items())))
    return direct, inverse


@pytest.mark.parametrize(
    "field",
    [
        "scores",
        "pcm",
        "tick",
        "window",
        "probabilities",
        "votes",
        "completion",
        "first",
    ],
)
def test_change_one_position_in_one_bank_preserves_both_passes_and_stops(field):
    a, b = _runs()
    b["trace"]["wn4"]["b"][field] = None
    b["blockers"].append("also_reverse")
    result = lab._compare(a, b)
    assert result["blockers"] == ["keep", "also_reverse", "wn4_different_" + field]
    assert result["differences"]["wn4"][field] == 1
    assert result["forward"] is a and result["reverse"] is b
    assert result["production_authorized_by_report"] is False


def test_wall_time_changes_in_one_frame_are_not_a_crossing_change():
    a, b = _runs()
    b["trace"]["hf2"]["a"]["elapsed_ns"] += 1
    b["trace"]["hf2"]["b"]["reference_ns"] += 1
    assert lab._compare(a, b)["blockers"] == ["keep"]


@pytest.mark.parametrize("change", ["bank", "order", "exposure", "report"])
def test_unpaired_runs_do_not_produce_a_summary(change):
    a, b = _runs()
    if change == "bank":
        a["diagnostics"]["ba1"]["bank_sha256"] = sha(b"another")
    if change == "order":
        a["trace"]["wn4"] = deepcopy(b["trace"]["wn4"])
    if change == "exposure":
        a["exposures"] = "shift"
    if change == "report":
        a["reports"]["ba1"]["bank"] = "substitution"
    with pytest.raises(Invalid, match="nv712_"):
        lab._compare(a, b)


@pytest.mark.parametrize("first,last", [(1, 1), (True, 2), (1, 2.0), (2, 1)])
def test_two_independent_artifact_loads_are_required(first, last):
    a, b = _runs()
    a["replica"], b["replica"] = first, last
    with pytest.raises(Invalid, match="nv712_replica"):
        lab._compare(a, b)


def test_disagreement_in_the_panels_is_not_explained_by_elapsed_time():
    a, b = _runs()
    b["trace"]["wn4"]["a"]["reference_ns"] += 1
    a["diagnostics"]["wn4"]["panels"]["n"] = 1
    with pytest.raises(Invalid, match="nv712_panels"):
        lab._compare(a, b)
