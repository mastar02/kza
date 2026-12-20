"""Synthetic FT67-S ballots, using the real margin geometry and BA3-R rule."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest

import activity_pcm
import delivery_edges as edges
import delivery_margins as margins
from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import journey_inputs
import p12_increment as ipa
from test_boundary_trace import _manifest
from test_delivery_edges import _trial

YES = margins.Evidence(0.7, 0.5, 0.2, (0.01,) * 5)
# Same positive base rule, strong rival prevents a selected crossing.
NO = replace(YES, anchored=0.1, rival=0.8)


@pytest.fixture
def ballot(monkeypatch):
    pcm, layout = {}, {}
    for name, votes in zip(
        "abcdefghi",
        (
            {6, 7},
            {10, 11},
            {14, 15},
            {18, 19},
            {22, 23, 42, 43},
            range(24, 99),
            {2, 3},
            (),
            {26, 27},
        ),
        strict=True,
    ):
        _, args = _trial(110, votes)
        layout[name] = edges._row(pcm, *args)
    samples = [
        ipa.source.Sample(
            k, activity_pcm._units(x, publication=False).astype("<i2").tobytes()
        )
        for k, x in pcm.items()
    ]
    by_key = {s.key: s.pcm for s in samples}

    def sound(name, corner):
        return by_key[layout[name]["views"][corner]["key"]]

    decisions = {sound("a", "l3k2"): NO, sound("b", "l6k2"): NO}

    def engine(paths, threads, output):
        output["runtime"] = dict(provider="CPUExecutionProvider", threads=threads)
        return lambda raw: decisions.get(raw, YES)

    monkeypatch.setattr(ipa.ipa, "Engine", engine)
    decisions[sound("d", "l6k4")] = NO
    forward = ipa.pass_once(samples, None, False)
    decisions.pop(sound("d", "l6k4"))
    decisions[sound("c", "l3k2")] = NO
    decisions[sound("c", "l6k4")] = replace(YES, rival=0.21)
    backward = ipa.pass_once(samples, None, True)
    changes = ipa.contrast(samples, forward, backward)
    assert len(changes["decisions"]) == 2 and len(changes["scores"]) == 3
    return layout, forward, backward


def test_nested_masks_use_both_orders_and_ignore_native_flags(ballot):
    layout, a, b = ballot
    expected = {
        k: dict(single=n >= 1, default=n >= 2, long=n >= 3, all=n == 4)
        for k, n in zip(layout, (3, 2, 3, 1, 0, 0, 0, 0, 4), strict=True)
    }
    assert margins.masks(*ballot) == expected
    layout["i"].update(native_ambiguous=True, native_leading_cut=True, short_same=False)
    assert margins.masks(*ballot) == expected
    # Canonical JSON sorts both dictionaries and converts tuples to lists.
    assert margins.masks(*json.loads(encode(ballot))) == expected
    assert all(k != v["pcm"] for k, v in a["readings"].items())
    assert list(a["readings"]) == list(reversed(b["readings"]))


def test_paired_gains_losses_exclude_unstable_endpoints_and_missing_inputs(ballot):
    layout, a, b = ballot
    flags = margins.masks(*ballot)
    group = margins._group(set(layout), layout, flags, margins._votes(layout, a, b))
    assert group["masks"] == dict(single=5, default=4, long=3, all=1)
    assert group["states"] == dict(absent=1, closed=7, cap=1, cap_eof=0, eof=0)
    assert group["n"] == 9 and group["eligible"] == 6 and group["fragmented"] == 1
    long = group["views"]["l6k4"]
    assert long == dict(
        present=8,
        forward=7,
        backward=8,
        both=7,
        neither=0,
        forward_only=0,
        backward_only=1,
        score_changed=2,
        kept_changed=1,
        selected_changed=1,
        missing=1,
        single_both=4,
        fragmented_present=1,
        fragmented_both=1,
        non_single_both=3,
    )
    assert group["views"]["l3k2"]["forward_only"] == 1
    assert group["views"]["l3k2"]["missing"] == 2
    assert group["edges"]["lead_k2"] == dict(
        comparable=4,
        not_comparable=5,
        unstable_single=1,
        gained=1,
        lost=1,
        both=2,
        neither=0,
    )
    assert group["edges"]["lead_k4"]["gained"] == 0
    for k in ("keep_l3", "keep_l6"):
        assert group["edges"][k]["gained"] == 1 and group["edges"][k]["lost"] == 0


@pytest.fixture
def matrix(ballot, monkeypatch):
    prototypes, a, b = ballot
    cases, data = fj._matrix([row for split in fj.SPLITS for row in _manifest(split)])
    monkeypatch.setattr(journey_inputs, "MATRIX", data["matrix_sha256"])
    layout, history = {}, {}
    streams = iter(prototypes)
    heard = 0
    for key, c in cases.items():
        name = next(streams, "h") if c["request"] else "i"
        row = dict(prototypes[name])
        detected = c["cohort"] == "reference" and c["goal"] == "f02" and heard < 4
        if detected:
            row.update(native_ambiguous=False, native_leading_cut=False)
            heard += 1
        layout[key] = row
        history[key] = dict(
            bits=dict(command=detected, detected=detected, success=False)
        )
    monkeypatch.setattr(margins.delivery_reads, "BASELINE", sha(encode(history)))
    return cases, history, layout, a, b


def test_whole_denominators_include_risky_controls_and_no_identifiers(matrix):
    snapshot = encode(matrix)
    report = margins.report(*matrix)
    assert snapshot == encode(matrix) and json.loads(encode(report)) == report
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert not report["physical_actions_measured"]
    groups = report["groups"]
    assert groups["all"]["n"] == 1204 and groups["reference_missed"]["n"] == 76
    assert groups["off_missed"]["n"] == 2 and groups["off_literal"]["n"] == 6
    assert groups["reference"]["n"] == 80 and groups["variant"]["n"] == 142
    assert groups["control"]["masks"]["all"] == groups["control"]["n"] == 982
    assert groups["addressed"]["n"] + groups["unaddressed"]["n"] == 982
    assert groups["prefix"]["masks"]["single"] == groups["prefix"]["n"] == 68
    assert groups["withdrawal"]["masks"]["all"] == groups["withdrawal"]["n"] > 0
    assert sum(groups[f"split/{s}/control"]["n"] for s in fj.SPLITS) == 982
    assert report["unique"]["present"] == len(matrix[3]["readings"])
    assert report["unique"]["score_changed"] == 3
    for group in groups.values():
        assert sum(group["states"].values()) == group["n"]
        for counts in group["views"].values():
            assert counts["present"] + counts["missing"] == group["n"]
            assert (
                counts["both"] + counts["neither"] + counts["selected_changed"]
                == counts["present"]
            )
        for pair in group["edges"].values():
            assert pair["comparable"] + pair["not_comparable"] == group["n"]
            assert (
                pair["gained"] + pair["lost"] + pair["both"] + pair["neither"]
                == pair["comparable"]
            )
    output = encode(report)
    for marker in (
        b"Nexa",
        next(iter(matrix[0])).encode(),
        next(iter(matrix[3]["readings"])).encode(),
    ):
        assert marker not in output


@pytest.mark.parametrize(
    "flaw",
    [
        "missing",
        "extra",
        "wrong_order",
        "selected_int",
        "score",
        "fake_vote",
        "different_signal",
        "short_only",
        "state",
        "count",
        "eligible",
        "no_close",
        "absent",
        "clipped",
        "wrong_length",
        "unknown_view",
        "invalid_alias",
        "time",
        "blank",
    ],
)
def test_no_implicit_crossing_on_irregular_or_unbound_input(ballot, flaw):
    layout, a, b = ballot
    views = layout["i"]["views"]
    key = views["l6k4"]["key"]
    r = b["readings"][key]
    if flaw == "missing":
        del b["readings"][layout["f"]["views"]["l6k4"]["key"]]
    elif flaw == "extra":
        a["readings"]["f" * 64] = r
    elif flaw == "wrong_order":
        b["reverse"] = 1
    elif flaw == "selected_int":
        r["kept"]["selected"] = 1
    elif flaw == "score":
        r["score"]["rival"] = float("nan")
    elif flaw == "fake_vote":
        r["kept"]["selected"] = False
    elif flaw == "different_signal":
        r["pcm"] = "f" * 64
    elif flaw == "short_only":
        views["l6k2"] = None
    elif flaw == "state":
        layout["i"]["state"] = "quiet"
    elif flaw == "count":
        layout["i"]["n_intervals"] = True
    elif flaw == "eligible":
        layout["g"]["eligible"] = True
    elif flaw == "no_close":
        views["l3k2"]["closed"] = False
    elif flaw == "absent":
        layout["h"]["views"] = views
    elif flaw == "clipped":
        views["l3k4"]["start"] += edges.F
    elif flaw == "wrong_length":
        views["l3k2"]["key"] = key
    elif flaw == "unknown_view":
        views["extra"] = None
    elif flaw == "invalid_alias":
        layout["g"]["views"]["l6k2"]["key"] = key
    elif flaw == "time":
        b["timing"]["audio_ms"] += 1
    else:
        del a["runtime"]
    with pytest.raises(Invalid):
        margins.masks(*ballot)


@pytest.mark.parametrize("state, size", [("eof", 23), ("cap_eof", 80)])
def test_partial_view_can_cross_but_never_vote_as_a_closed_island(state, size):
    pcm = {}
    _, args = _trial(size, range(size))
    row = edges._row(pcm, *args)
    assert row["state"] == state and margins._fits(row, size * edges.F)
    assert not margins._fits(row, (size + 1) * edges.F)
    votes = {k: margins._Vote(True, True, False, False) for k in pcm}
    assert not any(margins._mask(row, votes).values())


def test_disallow_more_islands_than_the_recording_can_hold(matrix):
    row = next(r for r in matrix[2].values() if r["eligible"])
    row["n_intervals"] = 10_000
    with pytest.raises(Invalid):
        margins.report(*matrix)


def test_no_unsealed_or_reordered_history(matrix):
    cases, history, *rest = matrix
    with pytest.raises(Invalid):
        margins.report(cases, dict(reversed(history.items())), *rest)
    modified = deepcopy(history)
    next(iter(modified.values()))["bits"]["detected"] = True
    with pytest.raises(Invalid):
        margins.report(cases, modified, *rest)
