"""SS140-I. Fabricated VD86 signals and sealed synthetic SS98 events only."""

import json

import numpy as np
import pytest

from experiment import Invalid
from fresh_detection import label
from hybrid_run import encode, sha
import separation_matched_inputs as lab
import test_separation_rescue_inputs as demo
from test_dual_phase_events import F

vd86, trial, study = demo.vd86, demo.trial, demo.study


@pytest.fixture
def matched(study, monkeypatch):
    # The small SS98 fixture has seven extra clips at a different seal.
    root, arm, pin = study
    monkeypatch.setitem(lab.words.REFERENCES, arm, (pin, len(demo.EXTRA)))
    return root, arm, pin


def test_exact_ss132_payload_and_original_slice_once(matched, trial, monkeypatch):
    slots, native, views, rows = trial
    expected = lab.src.load(*matched)
    seen = []
    rebuild = lab.src._rebuild

    def checked(*args):
        seen.append(args)
        return rebuild(*args)

    monkeypatch.setattr(lab.src, "_rebuild", checked)
    monkeypatch.setattr(lab.src, "load", lambda *_: pytest.fail("second acquisition"))
    data, jobs, receipt = lab.load(*matched)
    assert seen == [matched]
    cases, clips, filtered, inv = data
    keys = list(map(label, demo.EXTRA))
    assert list(clips) == keys == inv["additional"]
    assert list(cases.items()) == list(expected[0].items())
    assert list(clips.items()) == list(expected[1].items())
    assert encode(inv) == encode(expected[3])
    assert lab.words.plan(
        filtered, keys, "clean", inv["wave_sha256"]
    ) == lab.words.plan(expected[2], keys, "clean", expected[3]["wave_sha256"])
    hashes, schedule = {}, []
    for i, (k, arm, wave) in zip(demo.EXTRA, jobs, strict=True):
        assert (k, arm) == (label(i), "clean")
        x, marks = slots[i][1:]
        assert x.flags.owndata and not x.flags.writeable
        assert native[i]["sha256"] == marks["sha256"] != marks["pcm_sha256"]
        clip = rows[i]["clips"][0]
        assert clips[k] == clip and not native[i]["clips"]
        start, end = clip["start"], clip["end"]
        original = x[start:end].tobytes()
        assert wave.base == wave.tobytes() == original != views[i][start:end].tobytes()
        assert wave.shape == (end - start,) and wave.dtype == np.dtype("<f4")
        assert not np.shares_memory(wave, x)
        with pytest.raises(ValueError):
            wave.setflags(write=True)
        hashes[k] = sha(original)
        schedule.append((k, arm, hashes[k], end - start))
    assert len(rows[7]["clips"]) == 2 and clips[label(7)]["leading_speech_cut"]
    assert jobs[1][2].size == 112000 and clips[label(12)]["end"] % F == F // 2
    assert jobs[2][2].size == 14 * F
    assert inv["vetoed"] and not cases[label(640)]["request"]
    assert receipt == dict(
        schema="nexa-ss140-inputs-v1",
        arm="clean",
        anchor=matched[-1],
        wave_sha256=hashes,
        schedule_sha256=sha(encode(schedule)),
        inventory_sha256=sha(encode(inv)),
    )
    assert list(receipt["wave_sha256"]) == keys
    assert json.loads(encode(receipt)) == receipt
    assert b"synthetic-sentinel" not in encode(receipt)
    assert len(lab.words.plan(jobs, keys, "clean", hashes)) == len(keys)
    assert encode(lab.load(*matched)[2]) == encode(receipt)
    assert seen == [matched, matched]


@pytest.mark.parametrize("arm,n", [("noisy", 245), ("clean", 211), ("enhance", 56)])
def test_real_denominators_preserve_repeated_signal_and_holes(
    tmp_path, vd86, arm, n, monkeypatch
):
    # Exercise the whole selection grid without materializing 1528 distinct
    # signals. The full wire validation is exercised by the SS98 fixture above.
    pin, count = lab.words.REFERENCES[arm]
    assert count == n
    grid, events = vd86
    _, marks, x = grid[12]
    selected = list(range(0, 1536, 5))
    selected = [i for i in selected if i not in lab.src.HOLES][:n]
    slots, native, views, rows = [], [], [], []
    for c in lab.src.fresh.matrix.cases():
        for profile in ("near", "far", "overlap", "music"):
            i = len(slots)
            original = None if i in lab.src.HOLES else x
            slots.append((c, original, dict(marks, slot=i, profile=profile)))
            views.append(original)
            if original is None:
                rows.append(None)
                native.append(None)
                continue
            native.append(dict(events[12], id=label(i)))
            clips = [dict(start=16 * F, end=30 * F)] if i in selected else []
            rows.append(dict(events[12], id=lab.src.s.cross.label(i), clips=clips))
    group = dict(
        scheduled=1536,
        readable=1528,
        missing_positions=list(lab.src.HOLES),
        paired_publications=0,
        transitions=dict(
            published=dict(before=0, after=n, gained=n, gained_positions=selected)
        ),
    )
    summary = dict(
        matrix_sha256=lab.src.fresh.matrix.MATRIX_SHA256,
        repeats_match=True,
        groups=dict(all=group),
    )
    monkeypatch.setattr(
        lab.src, "_rebuild", lambda *_: (slots, native, views, rows, summary)
    )
    data, jobs, receipt = lab.load(tmp_path, arm, pin)
    assert len(data[0]) == 1528 and len(jobs) == n
    assert [k for k, _, _ in jobs] == list(map(label, selected))
    assert len(set(receipt["wave_sha256"].values())) == 1
    assert receipt["schedule_sha256"] == data[3]["schedule_sha256"]
    assert (
        lab.words.header(arm, pin, data, {}, {})["inventory"]
        == receipt["inventory_sha256"]
    )


@pytest.mark.parametrize(
    "arm,anchor",
    [
        ("clean", lab.words.REFERENCES["noisy"][0]),
        ("enhance", lab.words.REFERENCES["clean"][0]),
        ("noisy", "0" * 64),
        ("clean", None),
        ("CLEAN", lab.words.REFERENCES["clean"][0]),
        ([], "a" * 64),
    ],
)
def test_other_revisions_and_crossed_arms_rejected_before_access(
    tmp_path, arm, anchor, monkeypatch
):
    monkeypatch.setattr(lab.src, "_rebuild", lambda *_: pytest.fail("opened input"))
    with pytest.raises(Invalid, match="^ss140_reference$"):
        lab.load(tmp_path, arm, anchor)


def test_right_pin_wrong_population_or_modified_measurement(matched, monkeypatch):
    root, arm, pin = matched
    with monkeypatch.context() as m:
        m.setitem(lab.words.REFERENCES, arm, (pin, len(demo.EXTRA) + 1))
        with pytest.raises(Invalid, match="^ss140_population$"):
            lab.load(*matched)
    summary = root / "ss98-vd86-clean-measure" / "summary.json"
    summary.write_bytes(b" " + summary.read_bytes())
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.load(*matched)


@pytest.mark.parametrize(
    ("issue", "error"),
    [
        ("outside", "vd86w_pcm"),
        ("inside", "vd86w_pcm"),
        ("nonfinite", "vd86w_signal"),
        ("sub_lsb", "vd86w_pcm"),
        ("dtype", "vd86w_signal"),
        ("metadata", "ss140_original"),
        ("writable", "ss140_original"),
        ("profile", "ss140_position"),
        ("source", "ss140_position"),
        ("wrong_slot_signal", "vd86w_pcm"),
        ("wave_as_pcm", "vd86w_pcm"),
        ("pcm_as_wave", "ss140_original"),
        ("negative_start", "ss140_interval"),
        ("truncated_end", "ss140_interval"),
    ],
)
def test_invalid_slot_after_rebuild_is_not_a_mixture_job(
    matched, issue, error, monkeypatch
):
    slots, native, views, rows, result = lab.src._rebuild(*matched)
    i = demo.EXTRA[0]
    source, original, m = slots[i]
    x, marks = original.copy(), m.copy()
    clip = rows[i]["clips"][0]
    if issue in ("outside", "inside"):
        pos = 0 if issue == "outside" else clip["start"]
        x[pos] += np.float32(1 / 32768)
    elif issue == "nonfinite":
        x[-1] = np.nan
    elif issue == "sub_lsb":
        x[0] += np.float32(1 / 65536)
    elif issue == "dtype":
        x = x.astype("<f8")
    elif issue == "metadata":
        x = x.view(np.dtype("<f4", metadata={"extra": 1}))
    elif issue == "profile":
        marks["profile"] = "near"
    elif issue == "source":
        source = slots[12][0]
    elif issue == "wrong_slot_signal":
        x = slots[5][1].copy()
    elif issue == "wave_as_pcm":
        marks["pcm_sha256"] = marks["sha256"]
    elif issue == "pcm_as_wave":
        native[i]["sha256"] = marks["sha256"] = marks["pcm_sha256"]
    elif issue == "negative_start":
        # NumPy would silently return exactly the expected interval.
        clip["start"] -= x.size
    elif issue == "truncated_end":
        clip.update(start=x.size - 14 * F, end=x.size + F)
    if issue != "writable":
        x.setflags(write=False)
    slots[i] = source, x, marks
    monkeypatch.setattr(
        lab.src, "_rebuild", lambda *_: (slots, native, views, rows, result)
    )
    with pytest.raises(Invalid, match=f"^{error}$"):
        lab.load(*matched)


@pytest.mark.parametrize(
    ("issue", "error"),
    [
        ("shift", "ss140_interval"),
        ("second", "ss140_interval"),
        ("key", "ss132i_population"),
        ("wave", "ss140_interval"),
        ("other_arm", "ss132_signal"),
    ],
)
def test_first_filtered_interval_cannot_be_reassigned(
    matched, monkeypatch, issue, error
):
    select = lab.src._select

    def changed(arm, slots, events, views, rows):
        result = select(arm, slots, events, views, rows)
        cases, clips, jobs, _, _ = result
        key, _, wave = jobs[0]
        clip = clips[key]
        if issue == "shift":
            clip.update(start=clip["start"] + F, end=clip["end"] + F)
        elif issue == "second":
            clips[key] = rows[7]["clips"][1]
        elif issue == "key":
            cases[key]["slot"] = 12
        elif issue == "wave":
            jobs[0] = key, arm, np.frombuffer(bytes(wave.nbytes), "<f4")
        else:
            jobs[0] = key, "enhance", wave
        return result

    monkeypatch.setattr(lab.src, "_select", changed)
    with pytest.raises(Invalid, match=f"^{error}$"):
        lab.load(*matched)
