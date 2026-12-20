"""CV163. Synthetic fixtures for geometry only. No data files or models."""

from copy import deepcopy
import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import leading_inputs as li


F = 1280


def _one(i=0, *, right=None, begin=10, frames=32, votes=(10, 11), cut=False):
    # One threshold pair starts the island at frame four by default.
    samples = frames * F
    wave = np.arange(samples, dtype="<i4") % 100 - 50
    wave = wave.astype("<f4") / np.float32(32768)
    wave.setflags(write=False)
    case = dict(goal="f02", request=True, cohort="reference", split="tune")
    marks = dict(samples=samples, profile="near", onset=9 * F + 40, end=13 * F)
    first = dict(
        start=begin * F,
        end=right or F * 15,
        score=0.75,
        rms=0.0625,
        solo=True,
        ambiguous=False,
        leading_speech_cut=cut,
        parent=None,
        matches=1,
        kind=1,
    )
    row = dict(
        i=i,
        frames=frames,
        arms=[dict(enabled=False), dict(enabled=True, published=1, clips=[first])],
    )
    activity = dict(activity=[(float(k in votes), 0.125) for k in range(frames)])
    return (case, wave, marks), row, activity


def test_first_clip_only_with_a_guarded_extension_and_partial_last_frame():
    slot, row, act = _one(right=15 * F + F // 2)
    a = row["arms"][1]
    a["published"] = 2
    a["clips"].append(dict(a["clips"][0], start=0, end=19 * F))
    old = deepcopy(row)
    pcm = {}
    item, c = li._row(0, slot, row, act, pcm)
    assert row == old and c["extra_publication"] == 1
    assert item["key"] == sha(slot[1]) and item["clip"] == a["clips"][0]
    assert item["native"]["start"] == 10 * F
    assert item["early"]["start"] == 4 * F
    assert item["bounded"] == item["early"]
    assert c["native_late"] == 1 and c["native_complete_no_cut"] == 0
    assert c["bounded_complete_no_cut"] == c["bounded_gained_complete"] == 1
    assert c["bounded_restored_samples"] == F - 40
    assert c["bounded_outside_samples"] == 5 * F + 40
    assert len(pcm) == 2
    for v in li.VIEWS:
        x = item[v]
        assert x["closed"] is None and x["end"] == 15 * F + 640
        y = pcm[x["key"]]
        assert not y.flags.writeable
        assert y.tobytes() == slot[1][x["start"] : x["end"]].tobytes()


def test_never_uses_scores_beyond_the_last_observed_complete_frame(monkeypatch):
    slot, row, act = _one(right=13 * F + 640, votes=(12, 13))
    choose = li.lead.choose

    def check(scores, clip):
        assert len(scores) == 13 and sum(scores) == 1
        clip["solo"] = False
        return choose(scores, clip)

    monkeypatch.setattr(li.lead, "choose", check)
    item, c = li._row(0, slot, row, act, {})
    assert item["clip"]["solo"] is True and item["early"] == item["native"]
    assert not c["early_changed"]


def test_veto_is_retained_even_on_a_complete_exploratory_read():
    slot, row, act = _one(cut=True)
    item, c = li._row(0, slot, row, act, {})
    assert c["early_gained_complete"] == 1 and c["veto"] == 1
    assert c["early_complete_no_cut"] == c["bounded_changed"] == 0
    assert item["native"] == item["bounded"]


def test_unreadable_extension_preserves_all_native_samples_and_counts_overflow():
    slot, row, act = _one(right=90 * F, frames=91, begin=22, votes=(17, 18))
    # The first island starts at 11 and ends at 23. Use a longer voiced
    # sequence to reach the 7 s bound with its six-frame lead.
    act["activity"][:] = [(float(6 <= k <= 25), 0.125) for k in range(91)]
    pcm = {}
    item, c = li._row(0, slot, row, act, pcm)
    assert c["early_overflow"] == 1 and len(pcm) == 1
    assert item["native"] == item["bounded"] == item["early"]
    assert item["early"]["end"] == 90 * F


def test_synthetic_missing_audio_and_no_native_keep_dense_denominators(monkeypatch):
    slot, row, act = _one()
    more, rr, a2 = _one(i=1)
    rr["arms"][1].update(clips=[], published=0)
    hole = (dict(slot[0]), None, dict(slot[2]))
    monkeypatch.setitem(li.replay.ft97.COUNTS, "ba1", 3)
    pcm, layout, groups = li._assemble(
        "ba1", [slot, more, hole], [row, rr, None], [act, a2, None]
    )
    assert len(pcm) == 2 and len(layout) == 3 and layout[-1]["key"] is None
    assert layout[1]["key"] == sha(more[1])
    assert all(layout[i][v] is None for i in (1, 2) for v in (*li.VIEWS, "clip"))
    assert groups["all"] == groups["off_literal"] == groups["split/tune/request"]
    assert [
        groups["all"][k]
        for k in ("scheduled", "observed", "unavailable", "published", "no_publication")
    ] == [3, 2, 1, 1, 1]


@pytest.mark.parametrize(
    "bad",
    ["invent", "too_far", "late", "wrong_native", "bool", "third", "veto", "shadow"],
)
def test_invalid_proposal_rejected_before_reading(monkeypatch, bad):
    slot, row, act = _one(cut=bad == "veto")
    arm = row["arms"][1]
    choices = dict(native=10 * F, early=4 * F, bounded=4 * F)
    if bad == "invent":
        arm.update(clips=[], published=0)
    if bad == "too_far":
        choices.update(early=3 * F, bounded=3 * F)
    if bad == "late":
        choices["bounded"] = 11 * F
    if bad == "wrong_native":
        choices["native"] = 11 * F
    if bad == "bool":
        choices["early"] = False
    if bad == "third":
        choices["bounded"] = 6 * F
    if bad == "shadow":
        arm["clips"][0]["kind"] = 5
    monkeypatch.setattr(li.lead, "choose", lambda *args: choices)
    with pytest.raises(Invalid, match="cv163_(policy|created)"):
        li._row(0, slot, row, act, {})


@pytest.mark.parametrize(
    "fault",
    [
        "enabled",
        "extra",
        "boolean",
        "count",
        "position",
        "loss",
        "activity",
        "hole",
        "clip",
    ],
)
def test_invalid_row_is_not_reclassified_as_a_miss(fault):
    slot, row, act = _one()
    arm = row["arms"][1]
    if fault == "enabled":
        row["arms"][0]["enabled"] = True
    if fault == "extra":
        row["arms"].append(arm)
    if fault == "boolean":
        arm["published"] = True
    if fault == "count":
        arm["published"] = 2
    if fault == "position":
        row["i"] = 1
    if fault == "loss":
        act["activity"].pop()
    if fault == "activity":
        act = None
    if fault == "hole":
        slot = (slot[0], None, slot[2])
    if fault == "clip":
        arm["clips"][0]["end"] = 17
    with pytest.raises(Invalid, match="(cv163_(slot|count|alignment|hole)|lp157_clip)"):
        li._row(0, slot, row, act, {})
