"""FT75-I. Fabricated BA1 waves and two independently scripted IPA passes."""

from copy import deepcopy
from dataclasses import asdict
import json
from unittest.mock import patch

import pytest

import delivery_causal_inputs as causal
import delivery_edges as edges
import delivery_margins as margins
import delivery_reach_inputs as reach
from experiment import Invalid
from hybrid_run import encode, sha
from test_delivery_edges import _trial
import test_delivery_margins as ft67
import test_delivery_reach_inputs as ft73

ballot = ft67.ballot
bank = ft73.bank
sealed = ft73.sealed


def _project(layout, a, b):
    return causal._tape(layout, a, b, margins.masks(layout, a, b))


def test_acknowledged_repeats_preserve_order_and_disagreement(ballot):
    layout, a, b = ballot
    before = deepcopy(ballot)
    tape = _project(*ballot)
    assert list(tape) == list(layout)
    assert causal.NAMES == ("l6k4", "l6k2", "l3k4", "l3k2")
    for row in tape.values():
        if row is not None:
            assert tuple(row) == causal.NAMES
            assert all(
                type(pair) is tuple
                and len(pair) == 2
                and all(type(v) is bool for v in pair)
                for pair in row.values()
            )
    assert tape["a"] == {
        "l6k4": (True, True),
        "l6k2": (True, True),
        "l3k4": (True, True),
        "l3k2": (False, False),
    }
    assert tape["b"]["l6k2"] == (False, False)
    assert tape["c"]["l3k2"] == (True, False)
    assert tape["d"]["l6k4"] == (False, True)
    assert tape["e"] == dict.fromkeys(causal.NAMES, (True, True))
    assert tape["f"] is tape["g"] is tape["h"] is None
    assert before == ballot
    # Canonical storage sorts keys independently of the real traversal.
    assert _project(layout, *json.loads(encode([a, b]))) == tape


@pytest.mark.parametrize("extra", [{22, 23}, {22, 23, 40, 41}, {100, 101}])
def test_appending_islands_changes_only_the_old_single_mask(ballot, extra):
    layout, a, b = ballot
    original = _project(*ballot)
    assert margins.masks(*ballot)["a"]["single"]
    _, args = _trial(110, {6, 7, *extra})
    later = edges._row({}, *args)
    assert later["n_intervals"] >= 2
    assert later == dict(layout["a"], n_intervals=later["n_intervals"])
    if 100 in extra:
        assert not args[3][-1]["closed"]
    layout["a"] = later
    assert not any(margins.masks(*ballot)["a"].values())
    assert _project(layout, a, b) == original


def test_native_flags_short_alignment_and_dictionary_order_never_vote(ballot):
    layout, a, b = ballot
    expected = _project(*ballot)
    for row in layout.values():
        row.update(native_leading_cut=True, native_ambiguous=True)
        if row["state"] == "closed":
            row["short_same"] = not row["short_same"]
        row["views"] = dict(reversed(row["views"].items()))
    actual = _project(dict(reversed(layout.items())), a, b)
    assert list(actual) == list(reversed(layout))
    assert actual == expected
    assert tuple(actual["a"]) == causal.NAMES


@pytest.mark.parametrize(
    "frames,hits,state,present",
    [
        (21, {5, 6}, "closed", False),
        (22, {6, 7}, "closed", True),
        (21, {6, 7}, "eof", False),
        (80, set(range(6, 80)), "cap_eof", False),
        (120, {*range(9, 83), 88, 89}, "cap", False),
    ],
)
def test_both_sides_of_lead_and_close_never_promote_a_later_pause(
    frames, hits, state, present
):
    _, args = _trial(frames, hits)
    pcm = {}
    row = edges._row(pcm, *args)
    assert row["state"] == state
    if state == "cap":
        assert args[3][1]["closed"]
    # Even a valid complete four-way negative ballot differs from no ballot.
    readings = {
        k: dict(
            pcm=sha(reach.ipa._units(wave, publication=False).astype("<i2").tobytes()),
            score=asdict(ft67.NO),
            kept=margins.decisions(ft67.NO),
        )
        for k, wave in pcm.items()
    }
    first = dict(
        runtime=dict(provider="CPUExecutionProvider", threads=2),
        timing=dict(audio_ms=sum(w.size for w in pcm.values()) / 16),
        load_ms=0,
        reverse=False,
        readings=readings,
    )
    result = _project({"one": row}, first, dict(first, reverse=True))
    assert result["one"] == (
        dict.fromkeys(causal.NAMES, (False, False)) if present else None
    )


@pytest.mark.parametrize(
    "fault", "direction missing s16 vote type lead geometry view".split()
)
def test_no_partial_ballots_or_silent_repair(ballot, fault):
    layout, a, b = ballot
    flags = margins.masks(*ballot)
    row = layout["e"]  # The previous exclusion is not a validation exemption.
    key = row["views"]["l3k2"]["key"]
    if fault == "direction":
        b["reverse"] = False
    elif fault == "missing":
        del b["readings"][key]
    elif fault == "s16":
        b["readings"][key]["pcm"] = "b" * 64
    elif fault == "vote":
        b["readings"][key]["kept"]["selected"] = False
    elif fault == "type":
        b["readings"][key]["kept"]["selected"] = 1
    elif fault == "lead":
        row["eligible"] = False
    elif fault == "geometry":
        row["closed_at"] -= edges.F
    else:
        row["views"]["l3k2"] = None
    with pytest.raises(Invalid):
        causal._tape(layout, a, b, flags)


@pytest.mark.parametrize("fault", "single default long all order type".split())
def test_legacy_masks_must_agree_in_every_position(ballot, fault):
    flags = margins.masks(*ballot)
    if fault == "order":
        flags = dict(reversed(flags.items()))
    elif fault == "type":
        flags["a"]["single"] = 1
    else:
        flags["e"][fault] = True
    with pytest.raises(Invalid, match="ft75i_parity"):
        causal._tape(*ballot, flags)


def test_sealed_schedule_keeps_the_join_and_uses_only_two_inventories(bank, capsys):
    ipa = reach.ipa
    pins = dict(reversed(bank.pins.items()))
    with (
        patch.object(ipa, "_inventory", wraps=ipa._inventory) as inventory,
        patch.object(ipa, "_restore", wraps=ipa._restore) as restore,
    ):
        cases, base, tape, views, clock, tails, readings = causal.load(
            bank.root, bank.pin, pins
        )
    assert inventory.call_count == restore.call_count == 2
    assert all(c.args[1] == bank.pin for c in restore.call_args_list)
    assert list(cases) == list(base) == list(tape) and len(cases) == 1204
    assert (cases, base) == bank.data[:2] and views == bank.views
    first, split = list(tape.values())[:2]
    assert first["l3k2"] == (True, False)
    assert first["l6k4"] == (True, True)
    assert clock["pause"][0].closed_at == tails["pause"][0].closed_at == 33
    assert tails["pause"][0].original.state == "unknown"
    # This particular second wave has two islands and only three lead frames.
    assert len(views["pause"][1]) == 2 and split is None
    assert list(tape.values())[2:] == [None] * 1202
    assert tuple(readings) == reach.readers.NAMES
    first, reverse = readings["q17"]
    key = next(iter(first))
    assert first[key]["status"] == "ok" and reverse[key]["status"] == "truncated"
    assert pins == bank.pins and list(pins) == list(reversed(bank.pins))
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("fault", "missing duplicate ipa swapped".split())
def test_reuse_requires_all_the_original_pins(bank, fault):
    pins = bank.pins.copy()
    if fault == "missing":
        del pins["q17"]
    elif fault == "duplicate":
        pins["q17"] = pins["nano"]
    elif fault == "ipa":
        pins["q17"] = bank.pin
    else:
        pins["q17"], pins["nano"] = pins["nano"], pins["q17"]
    with pytest.raises(Invalid):
        causal.load(bank.root, bank.pin, pins)


def test_checkout_drift_still_invalidates_the_result(bank, monkeypatch):
    original = reach._source
    revisions = iter(("b" * 40, "c" * 40))

    def moved(root):
        _, paths, plan = original(root)
        return next(revisions), paths, plan

    monkeypatch.setattr(reach, "_source", moved)
    with pytest.raises(Invalid, match="ft75i_drift"):
        causal.load(bank.root, bank.pin, bank.pins)
