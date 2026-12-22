"""CV163. Synthetic fixtures for geometry only. No data files or models."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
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


@pytest.mark.parametrize(
    "right,expected", [(None, 0), (13 * F, 13), (13 * F + F // 2, 13), (14 * F, 14)]
)
def test_clock_counts_tape_access_not_published_clip_length(right, expected):
    seen = []

    class Tape(list):
        def __getitem__(self, i):
            assert type(i) is int and 0 <= i < expected
            seen.append(i)
            return super().__getitem__(i)

        def __iter__(self):
            pytest.fail("unbounded tape read")

    slot, row, act = _one(right=right, votes=(12, 13))
    if right is None:
        row["arms"][1].update(published=0, clips=[])
    act["activity"] = Tape(act["activity"])
    entry, counts = li._row(0, slot, row, act, {})
    assert seen == list(range(expected))
    assert counts["score_frames_observed"] == len(seen)
    assert counts["extra_frames_observed"] == 0
    assert (entry["early"] != entry["native"]) is (expected == 14)


def test_independent_clock_rejects_access_inside_a_partial_frame(monkeypatch):
    _, row, act = _one(right=13 * F + F // 2)
    clip = row["arms"][1]["clips"][0]
    # A wrong selection cadence would supply a fourteenth vote too early.
    monkeypatch.setattr(li.lead, "FRAME", 1200)
    with pytest.raises(Invalid, match="^cv163_clock$"):
        li._selection(row, act, clip)


def _long(i=0, end=90 * F):
    slot, row, act = _one(
        i, right=end, frames=91, begin=22, votes=range(6, 26), cut=True
    )
    # Frame zero to 90 covers both marks. The retained native misses the onset.
    slot[0].update(goal=None, request=False, cohort="control")
    slot[2].update(onset=7 * F + 41, end=69 * F)
    return slot, row, act


@pytest.mark.parametrize(
    "end,overflow", [(112000, False), (112000 + F // 2, True), (90 * F, True)]
)
def test_unlimited_geometry_and_strict_ct2_cap_are_independent(end, overflow):
    slot, row, act = _long(end=end)
    pcm = {}
    entry, c = li._row(0, slot, row, act, pcm)
    assert c["early_overflow"] == int(overflow)
    assert c["early_proposed_samples"] == end and c["early_proposed_veto"] == 1
    assert c["early_proposed_gained_onset"] == c["early_proposed_gained_complete"] == 1
    assert c["early_proposed_complete_no_cut"] == 0
    assert c["early_proposed_added_samples"] == 22 * F
    assert c["early_proposed_restored_samples"] == 15 * F - 41
    assert c["early_proposed_outside_samples"] == 7 * F + 41
    assert c["early_proposed_covered_samples"] == 62 * F - 41
    for k in ("samples", "added_samples", "gained_complete", "gained_onset", "veto"):
        assert c["early_overflow_" + k] == (c["early_proposed_" + k] if overflow else 0)
    assert c["early_gained_complete"] == int(not overflow)
    assert c["early_gained_onset"] == int(not overflow)
    assert entry["bounded"] == entry["native"]
    wave = slot[1]
    spans = [(22 * F, end)] if overflow else [(22 * F, end), (0, end)]
    assert list(pcm) == [sha(wave[a:b]) for a, b in spans]
    assert [x.tobytes() for x in pcm.values()] == [
        wave[a:b].tobytes() for a, b in spans
    ]
    assert entry["early"]["start"] == spans[-1][0]
    assert all(entry[k]["end"] == end for k in li.VIEWS)


def _stored(folder, files):
    folder.mkdir(mode=0o700)
    for name, raw in files.items():
        path = folder / name
        path.write_bytes(raw)
        path.chmod(0o600)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    # Keep the real CV162 summary binding, LP157 receipt and dense wire reader.
    # Replace only the two-checkout setup and the FT97 wave reconstruction.
    root = tmp_path.resolve() / "lab"
    root.mkdir(mode=0o700)
    r = li.replay
    suite = "ba1"
    source = dict(archive=r.ANCHOR, driver="b" * 40, files={})
    monkeypatch.setattr(r, "_sources", lambda: source)
    _, analysis = li.cv._identity()
    first = _one(right=15 * F + F // 2)
    last = _one(2)
    last[1]["arms"][1].update(published=0, clips=[])
    slots, rows, activities = map(list, zip(first, _long(1), last, strict=True))
    monkeypatch.setitem(r.ft97.COUNTS, suite, len(slots))
    monkeypatch.setattr(r.frames, "verified", lambda *_: (slots, [], activities, None))
    frozen_bytes = b"example"
    monkeypatch.setattr(r.frames, "blocks", lambda *_: [frozen_bytes])
    monkeypatch.setitem(
        r.frames._STREAMS, suite, (len(frozen_bytes), sha(frozen_bytes))
    )
    packet = []
    for row in rows:
        row["bytes_sha256"] = sha(encode(row))
        packet.append(r.wire.Record(row["i"], row["frames"], row["bytes_sha256"]))
        for arm in row["arms"]:
            arm.setdefault("clips", [])
            n = arm.setdefault("published", 0)
            arm.update(
                selected=n,
                detected=n,
                incomplete=0,
                guard=0,
                no_speech=0,
                dropped=0,
                replies=[],
                followups=0,
            )
    monkeypatch.setattr(r.wire, "layout", lambda _: packet)
    target = dict(
        git=li.cv.TARGET[0],
        sha256=li.cv.TARGET[1],
        test=r.wire.TEST,
        path="target/release/deps/room_pipeline-" + "e" * 16,
    )
    base = r._base(suite, dict(source, driver=li.cv.CAPTURE), frozen_bytes)
    raw = encode(dict(rows=rows))
    report = encode(dict(base, target=target, rows=sha(raw)))
    name = li.cv.BANKS[suite][0]
    monkeypatch.setitem(li.cv.BANKS, suite, (name, sha(report)))
    _stored(root / name, {r.SUMMARY: report, r.ROWS: raw})
    _stored(root / "ft97-ba1", {})
    overlay = encode(
        dict(
            schema="nexa-synthetic-cv162-v1",
            suite=suite,
            synthetic_only=True,
            production_authorized_by_report=False,
            ft97=r.PINS[suite],
            capture=sha(report),
            protocol=li.cv.PLAN,
            sources=dict(source, driver=li.OVERLAY),
            analysis=analysis,
            native_target=target,
        )
    )
    monkeypatch.setitem(li.PINS, suite, sha(overlay))
    _stored(root / "cv162-ba1", {r.SUMMARY: overlay})
    return root


def test_inventory_propagates_clock_and_unlimited_geometry_without_changing_layout(
    frozen,
):
    (_, meta), columns, (slots, pcm, layout) = li.inventory(frozen, "ba1")
    assert (
        meta["synthetic_only"] is True
        and meta["production_authorized_by_report"] is False
    )
    assert meta["ct2_reads_sha256"] == li.CT2_READS
    groups = columns["groups"]
    assert (
        columns["score_frames_observed"]
        == groups["all"]["score_frames_observed"]
        == 105
    )
    assert (
        columns["extra_frames_observed"] == groups["all"]["extra_frames_observed"] == 0
    )
    assert groups["control"]["early_overflow"] == 1
    assert groups["request"]["early_overflow"] == 0
    assert groups["all"]["early_proposed_gained_onset"] == 2
    assert (
        groups["all"]["early_overflow_gained_onset"]
        == groups["all"]["early_gained_onset"]
        == 1
    )
    assert layout[1]["early"] == layout[1]["bounded"] == layout[1]["native"]
    assert all(layout[2][k] is None for k in ("clip", *li.VIEWS))
    expected = [
        slots[i][1][a * F : b].tobytes()
        for i, a, b in [(0, 10, 15 * F + 640), (0, 4, 15 * F + 640), (1, 22, 90 * F)]
    ]
    assert list(pcm) == list(map(sha, expected))
    assert [x.tobytes() for x in pcm.values()] == expected
    # Frozen on 31731c54 with these exact synthetic rows before adding counters.
    assert (
        columns["order_sha256"]
        == sha(encode(list(pcm)))
        == ("ad5afe4bb89747a4e96ed45f49dc75fed24b8696874fdec76bf97ca4148e43de")
    )
    assert (
        columns["layout_sha256"]
        == sha(encode(layout))
        == ("f1b8c720f8acbde87425372de3f12910928fda10e8446bd055d829943250f939")
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("extra_frames_observed", 1),
        ("extra_frames_observed", None),
        ("extra_frames_observed", False),
        ("score_frames_observed", 105.0),
        ("score_frames_observed", 106),
    ],
)
def test_inventory_does_not_mask_lost_or_extra_clock_evidence(
    frozen, monkeypatch, field, value
):
    assemble = li._assemble

    def drift(*args):
        pcm, layout, groups = assemble(*args)
        if value is None:
            del groups["all"][field]
        else:
            groups["all"][field] = value
        return pcm, layout, groups

    monkeypatch.setattr(li, "_assemble", drift)
    with pytest.raises(Invalid, match="^cv163_clock$"):
        li.inventory(frozen, "ba1")


@pytest.mark.parametrize(
    "fault",
    [
        "wire",
        "attach",
        "frame",
        "type",
        "voice_path",
        "reads_path",
        "module",
        "digest",
        "late_digest",
    ],
)
def test_misbound_implementation_or_changed_reader_rejects_inventory(
    frozen, monkeypatch, fault
):
    if fault == "wire":
        monkeypatch.setattr(li.lead, "sealed_wire", object())
    elif fault == "attach":
        monkeypatch.setattr(li.lead, "attach", lambda *_: None)
    elif fault in ("frame", "type"):
        monkeypatch.setattr(li.lead, "FRAME", 640 if fault == "frame" else float(F))
    elif fault == "voice_path":
        monkeypatch.setattr(li.voice, "__file__", li.__file__)
    elif fault == "reads_path":
        monkeypatch.setattr(li.ct2_reads, "__file__", li.__file__)
    elif fault == "module":
        monkeypatch.setattr(
            li, "ct2_reads", SimpleNamespace(__file__=li.ct2_reads.__file__)
        )
    else:
        calls = 0
        real = li.replay.exp.digest

        def change(path):
            nonlocal calls
            if path.name == "ct2_reads.py":
                calls += 1
                if fault == "digest" or calls == 2:
                    return "f" * 64
            return real(path)

        monkeypatch.setattr(li.replay.exp, "digest", change)
    with pytest.raises(Invalid, match="^cv163_(source|reads)$"):
        li.inventory(frozen, "ba1")
