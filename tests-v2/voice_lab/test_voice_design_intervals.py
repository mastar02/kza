"""VD54-G. Fabricated native signals and A1, B1, B2, A2 publications only."""

from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_voice_design_capture as tiny
import voice_design_adapter as adapter
import voice_design_capture as capture
import voice_design_intervals as intervals

lab = tiny.lab


def _inputs(lab, folder, change=None):
    paths = tiny._write_runs(lab, folder, change)
    report, arms = capture.acquire(*lab.args, paths)
    return paths, sha(encode(report)), arms


def _digest(samples):
    return sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest()


def test_exact_pcm_first_seen_order_immutable_deduplicated_and_unlabeled(lab, tmp_path):
    paths, pin, arms = _inputs(lab, tmp_path)
    result = intervals.inventory(*lab.args, paths, pin)
    assert isinstance(result, intervals.Inventory) and result.arms == arms
    assert len(result.slots) == 480
    assert tuple(result.views) == ("whole", "a", "b")
    expected = {}
    for i, (slot, source) in enumerate(zip(result.slots, lab.slots, strict=True)):
        assert slot[:3] == source[:3] and slot[-1] == source[-1]
        wave = source[3]
        if wave is not None:
            assert np.array_equal(slot[3], wave)
        else:
            assert slot[3] is None
        for name, events in zip(result.views, (None, *arms), strict=True):
            x = wave
            if events is not None and x is not None:
                clips = events[i]["clips"]
                x = wave[clips[0]["start"] : clips[0]["end"]] if clips else None
            digest = _digest(x) if x is not None else None
            assert result.views[name][i] == digest
            if x is not None:
                expected.setdefault(digest, x)

    assert list(result.pcm) == list(expected)
    for key, x in result.pcm.items():
        assert x.dtype == np.dtype("<f4") and x.dtype.metadata is None
        assert x.ndim == 1 and x.flags.c_contiguous and not x.flags.writeable
        assert type(x.base) is bytes and x.base == expected[key].tobytes()
        with pytest.raises(ValueError):
            x.setflags(write=True)
    assert result.views["a"][0] == result.views["b"][0]
    assert result.slots[0][3] is result.slots[240][3]
    assert result.views["whole"][212] and result.views["a"][212] is None
    assert (
        result.views["a"][86] and result.proof["rows"][86]["a"][0]["leading_speech_cut"]
    )
    assert result.proof["rows"][100]["status"] == "vd54_no_activity"
    assert result.proof["rows"][2]["status"] == "silent"
    assert result.proof["counts"] == dict(
        slots=480,
        unique=len(expected),
        selected=dict(whole=16, a=4, b=4),
        additional=dict(a=0, b=0),
    )
    assert result.proof["pcm"] == [
        dict(sha256=k, samples=x.size) for k, x in expected.items()
    ]
    assert result.proof["views_sha256"] == sha(encode(result.views))
    assert result.proof["capture"] == pin
    assert result.proof["files"] == {
        k: sha(p.read_bytes()) for k, p in zip(capture.RUNS, paths, strict=True)
    }
    public = encode([result.views, result.proof])
    for text in (
        "synthetic-sentinel",
        "blind-vd54-",
        "Nexa",
        str(lab.args[0]),
        lab.slots[0][0]["text"],
    ):
        assert text.encode() not in public
    again = intervals.inventory(*lab.args, iter(paths), pin)
    assert encode(again.proof) == encode(result.proof)


def test_all_intervals_retained_first_even_if_later_covers_more_or_variant_differs(
    lab, tmp_path
):
    def change(run, rows):
        tiny._clip(rows[0], lab.slots[0], 5, start=66, end=94, tick=78)
        tiny._clip(rows[83], lab.slots[83], 5, start=16, end=64, tick=36)
        if run.startswith("b"):
            rows[86]["clips"].clear()
            rows[86]["dropped"] = 1
            tiny._clip(rows[212], lab.slots[212], 5)

    paths, pin, arms = _inputs(lab, tmp_path, change)
    result = intervals.inventory(*lab.args, paths, pin)
    assert result.proof["repeats_match"] and not result.proof["variants_match"]
    assert result.proof["counts"]["additional"] == {"a": 2, "b": 2}
    assert result.arms == arms
    assert result.views["a"][86] and result.views["b"][86] is None
    assert result.views["b"][212] and result.views["a"][212] is None
    row = result.proof["rows"][83]
    assert row["whole"]["native"]["fraction"] == row["whole"]["active"]["fraction"] == 1
    for arm in ("a", "b"):
        first, second = row[arm]
        assert [first["ordinal"], second["ordinal"]] == [0, 1]
        assert [first["kind"], second["kind"]] == [1, 5]
        assert first["native"] == dict(
            samples=2880, fraction=0.75, lost_start=960, lost_end=0
        )
        assert first["active"] == dict(
            samples=1280, fraction=1, lost_start=0, lost_end=0
        )
        assert second["native"]["fraction"] == 1
        assert first["pcm_f32le_sha256"] == result.views[arm][83]
        assert second["pcm_f32le_sha256"] == _digest(
            lab.slots[83][3][16 * 1280 : 64 * 1280]
        )
        assert second["pcm_f32le_sha256"] not in result.pcm
        extra = result.proof["rows"][0][arm][1]
        assert extra["native"]["fraction"] == extra["active"]["fraction"] == 0
        assert extra["native"]["lost_start"] == 3840


@pytest.mark.parametrize("run", ["a2", "b2"])
def test_divergent_replica_rejected_even_with_matching_report_pin(lab, tmp_path, run):
    def change(key, rows):
        if key != run:
            return
        if key == "a2":
            rows[0]["trace"][7][0] = 0.125
        else:
            rows[82]["clips"][0]["shadow"] = "other-sentinel"

    paths, pin, _ = _inputs(lab, tmp_path, change)
    with pytest.raises(Invalid, match="vd54g_replicas"):
        intervals.inventory(*lab.args, paths, pin)


def test_duplicate_read_rejected_for_both_alias_and_independent_file(lab, tmp_path):
    paths = tiny._write_runs(lab, tmp_path)
    paths[1].write_bytes(paths[0].read_bytes())
    report, _ = capture.acquire(*lab.args, paths)
    pin = sha(encode(report))
    with pytest.raises(Invalid, match="vd54g_copy"):
        intervals.inventory(*lab.args, paths, pin)
    paths[1] = paths[0]
    with pytest.raises(Invalid, match="vd54f_duplicate"):
        intervals.inventory(*lab.args, paths, pin)


def test_absent_read_bad_pin_and_timer_only_change_rejected(lab, tmp_path):
    paths, pin, _ = _inputs(lab, tmp_path)
    with pytest.raises(Invalid, match="vd54g_paths"):
        intervals.inventory(*lab.args, paths[:-1], pin)
    with pytest.raises(Invalid, match="vd54g_capture"):
        intervals.inventory(*lab.args, paths, "0" * 64)
    for i in range(1, 5):
        args = list(lab.args)
        args[i] = "0" * 64
        with pytest.raises(Invalid):
            intervals.inventory(*args, paths, pin)

    def change(run, rows):
        if run == "b2":
            rows[82]["clips"][0]["shadow_ms"] += 1

    tiny._write_runs(lab, tmp_path, change)
    with pytest.raises(Invalid, match="vd54g_capture"):
        intervals.inventory(*lab.args, paths, pin)


def test_equal_clips_keep_both_ordinals_and_only_one_model_input(lab, tmp_path):
    def change(run, rows):
        event = rows[0]
        event["clips"].append(event["clips"][0].copy())
        event["detected"] += 1
        event["selected"] += 1

    paths, pin, _ = _inputs(lab, tmp_path, change)
    result = intervals.inventory(*lab.args, paths, pin)
    assert result.proof["counts"]["additional"] == {"a": 1, "b": 1}
    for arm in ("a", "b"):
        first, other = result.proof["rows"][0][arm]
        assert first == dict(other, ordinal=0) and other["ordinal"] == 1
        assert result.views[arm][0] == other["pcm_f32le_sha256"]


@pytest.mark.parametrize(
    "change,reason",
    [
        ("alias", "event"),
        ("shadow", "receipt"),
        ("timer", "receipt"),
        ("bounds", "bounds"),
        ("missing", "event"),
        ("wave", "pcm"),
        ("marks", "slot"),
        ("case", "slot"),
    ],
)
def test_returned_data_must_still_match_the_seals(
    lab, tmp_path, monkeypatch, change, reason
):
    paths = tiny._write_runs(lab, tmp_path)
    report, arms = capture.acquire(*lab.args, paths)
    pin = sha(encode(report))
    slots = deepcopy(lab.slots)
    event = arms[1][82]
    if change == "alias":
        event["id"] = adapter.label(83)
    elif change == "shadow":
        event["clips"][0]["shadow"] = "changed"
    elif change == "timer":
        event["clips"][0]["shadow_ms"] += 1
    elif change == "bounds":
        event["clips"][0]["end"] = slots[82][-1]["samples"] + 1
    elif change == "missing":
        arms[1][82] = None
    elif change == "wave":
        slots[82][3][0] += np.float32(1 / 32768)
    elif change == "marks":
        slots[82][-1]["active_end"] -= 1
    else:
        slots[82][0]["request"] = not slots[82][0]["request"]
    monkeypatch.setattr(capture, "acquire", lambda *args: (report, arms))
    monkeypatch.setattr(adapter, "load", lambda *args: slots)
    with pytest.raises(Invalid, match="vd54g_" + reason):
        intervals.inventory(*lab.args, paths, pin)


def test_replacement_with_identical_bytes_between_checks_is_rejected(
    lab, tmp_path, monkeypatch
):
    paths, pin, _ = _inputs(lab, tmp_path)
    original = intervals._close

    def replace(*args):
        original(*args)
        copy = paths[3].with_suffix(".new")
        copy.write_bytes(paths[3].read_bytes())
        copy.chmod(0o600)
        copy.replace(paths[3])

    monkeypatch.setattr(intervals, "_close", replace)
    with pytest.raises(Invalid, match="vd54g_changed"):
        intervals.inventory(*lab.args, paths, pin)


@pytest.mark.parametrize(
    "start,end,head,tail",
    [(0, 10, 0, 10), (8, 13, 0, 7), (10, 20, 0, 0), (11, 18, 1, 2), (20, 28, 10, 0)],
)
def test_half_open_fraction_counts_only_overlap_with_marks(start, end, head, tail):
    assert intervals._coverage(start, end, 10, 20) == dict(
        samples=10 - head - tail,
        fraction=(10 - head - tail) / 10,
        lost_start=head,
        lost_end=tail,
    )
