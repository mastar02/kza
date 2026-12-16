"""PC4-C. No asset, service or reserved-bank access. One frame is 80 ms."""

from types import SimpleNamespace

import numpy as np
import pytest

import ambient_contrast as lab
import ambient_contrast_replay as replay
import ambient_contrast_score as score
from experiment import Invalid
from rearm_proof_inputs import FRAME as F
from test_ambient_contrast_inputs import clip

ON, PROBE = replay.GATES["primary"], replay.GATES["probe"]
ZONES = [
    dict(onset=60 * F, end=75 * F, request=True, expected="off", source="tune-0-001-0"),
    dict(onset=102 * F, end=115 * F, request=False, expected="none", source="other"),
]


def signals(n, probe=(), primary=()):
    return dict(
        probe=[PROBE if i in probe else 0.0 for i in range(n)],
        primary=[ON if i in primary else 0.0 for i in range(n)],
        bank=[0.0] * n,
    )


def contrast(start=50, stop=90, probe=(64,), primary=(), zones=ZONES):
    cold = signals(
        stop - start, [p - start for p in probe], [p - start for p in primary]
    )
    return replay.contrast(
        dict(start=start * F, end=stop * F), cold, signals(190, probe, primary), zones
    )


@pytest.mark.parametrize("frames", [1, 23, 150])
def test_public_wake_replay_and_independent_scan_with_stub_sessions(
    frames, monkeypatch
):
    monkeypatch.syspath_prepend(str(lab.exp.ROOT / "workers/nexa-ml/src"))
    from nexa_ml import wake_replay

    def session(fn):
        return SimpleNamespace(
            run=lambda _, inputs: [fn(next(iter(inputs.values()))).copy()]
        )

    mel = session(lambda x: x[0, ::6][:256].reshape(8, 32))
    embed = session(lambda x: x[0, [0, 34, 75], :, 0].reshape(1, 96))
    classifier = session(lambda x: np.array([0.5 + float(x.mean()) / 1000], np.float32))
    heads = {
        k: wake_replay._Head(classifier, "input", n)
        for k, n in (("primary", 16), ("probe", 12))
    }
    oracle = wake_replay.WakeReplay(lab.exp.ROOT)
    oracle._models = wake_replay._Models(mel, embed, **heads)
    paths = {"melspectrogram.onnx": mel, "embedding_model.onnx": embed}
    monkeypatch.setattr(replay.cold.contrast, "session", lambda x: x)
    stream = replay.cold.contrast.Stream(paths)
    pcm = np.linspace(-0.01, 0.01, frames * F, dtype=np.float32)
    readings, padded = replay.replay(pcm, oracle, stream, heads)
    assert all(len(v) == frames for v in readings.values())
    assert all(1 <= row["replay_peak_frame"] <= frames + 10 for row in padded.values())
    assert replay.replay(pcm, oracle, stream, heads) == (readings, padded)


def test_only_in_tail_is_excluded_and_peak_tie_requires_first_index(monkeypatch):
    n = 40
    count = n + replay.LEAD + replay.TAIL
    fake = signals(count, [20, 70, 71], [30, 31, 79])
    fake.pop("bank")
    monkeypatch.setattr(replay.cold, "scan", lambda *_: fake)
    answer = SimpleNamespace(
        recipe="oww-p12-v1",
        primary_frame=1,
        primary_peak=ON,
        probe_frame=41,
        probe_peak=PROBE,
    )
    oracle = SimpleNamespace(evaluate=lambda _: answer)
    pcm = np.zeros(F * n, np.float32)
    values, meta = replay.replay(pcm, oracle, None, None)
    assert meta["probe"] == dict(
        lead_crossings=1,
        tail_crossings=2,
        tail_only=True,
        replay_peak=PROBE,
        replay_peak_frame=41,
        peak_in_tail=True,
    )
    assert not meta["primary"]["tail_only"]
    assert max(values["probe"]) == 0.0
    answer.probe_frame = 42
    with pytest.raises(Invalid, match="peak_or_first_frame"):
        replay.replay(pcm, oracle, None, None)


@pytest.mark.parametrize("size", [0, F - 1, 151 * F])
def test_no_truncation_or_partial_padding(size):
    with pytest.raises(Invalid, match="replay_samples"):
        replay.replay(np.zeros(size, np.float32), None, None, None)


def test_float32_ties_before_clip_and_after_end_have_different_denominators():
    cold = signals(40, [14, 25], [10, 11])
    old = signals(120, [49, 64, 74, 90], [60, 61])
    cold["probe"][24] = np.nextafter(np.float32(PROBE), np.float32(0))
    old["primary"][61] = np.nextafter(np.float32(ON), np.float32(0))
    result = replay.contrast(dict(start=50 * F, end=90 * F), cold, old, ZONES)
    probe = result["heads"]["probe"]
    assert probe["before_clip"] == probe["after_clip"] == 1
    assert probe["paired"]["all_real"] == dict(
        neither=37, cold_only=1, continuous_only=1, both=1
    )
    assert result["heads"]["primary"]["paired"]["all_real"]["both"] == 1
    first = result["positions"]["first"]
    assert first["bands"]["cold"]["probe"] == dict(before=0, inside=1, edge=0, after=1)
    assert first["joint_probe"] and first["joint_primary"] and first["first_aligned"]
    assert not first["exclusive"] and not first["strict"]


@pytest.mark.parametrize("shift,when", [(0, "inside"), (1, "edge")])
def test_one_sample_straddling_cannot_count(shift, when):
    zones = [dict(ZONES[0], onset=60 * F + shift, end=75 * F - shift), ZONES[1]]
    pos = contrast(probe=(59, 60, 74, 75), zones=zones)["positions"]["first"]
    assert pos["bands"]["continuous"]["probe"][when] == 2
    assert pos["joint_probe"] is (not shift)
    assert not pos["first_aligned"]


@pytest.mark.parametrize(
    "a,b,margin",
    [(52, 77, "complete"), (53, 77, "left"), (52, 76, "right"), (53, 76, "both")],
)
def test_strict_requires_twelve_real_and_measured_frames_on_each_side(a, b, margin):
    result = contrast(a, b)
    assert result["anchors"]["cold"]["group"]["margin"] == margin
    assert result["positions"]["first"]["strict"] is (margin == "complete")


@pytest.mark.parametrize("first", [31, 32, 43, 44])
def test_wave_warmup_is_independent_of_clip_start(first):
    zones = [dict(ZONES[0], onset=30 * F, end=53 * F), ZONES[1]]
    result = contrast(20, 80, (first,), zones=zones)
    pos = result["positions"]["first"]
    assert result["wave_warm_frames"] == 12 and result["clip_start_frames"] == 32
    assert pos["joint_probe"] and pos["first_aligned"] == (first >= 32)
    assert pos["strict"] == (first >= 44)
    paired = result["heads"]["probe"]["paired"]
    assert paired["after_pc3_warmup"]["both"] == int(first >= 32)
    assert paired["clip_start"]["both"] == 1


def test_no_late_rescue_and_no_primary_elsewhere_on_take():
    result = contrast(probe=(51, 64))
    assert result["positions"]["first"]["joint_probe"]
    assert not result["positions"]["first"]["first_aligned"]
    assert not result["positions"]["first"]["strict"]
    result = contrast(primary=(88,))
    assert result["positions"]["first"]["solo_probe_frame"]
    assert not result["positions"]["first"]["exclusive"]


def observation(start=50, stop=90, frames=220, changes=None, position=64):
    raw = np.zeros(frames * F, "<i2").tobytes()
    event = clip(raw, start, stop) | (changes or {})
    pcm = np.zeros(frames * F, np.float32)

    def cold(view):
        return signals(view.size // F, [position - start]), {}

    return score.observation(event, pcm, signals(frames, [position]), ZONES, cold)


def classify(items, comparable=True, contacts=0, problems=(), pos=0):
    name = ("first", "second")[pos]
    prior = dict(
        touched=False,
        strict_gain=False,
        linked=False,
        **{"class": "control" if pos else "off_here"},
    )
    previous = dict(
        current={name: dict(contacts=0)},
        subordinate={name: dict(contacts=contacts)} if comparable else None,
    )
    link = dict(comparable=comparable, positions={name: prior})
    return score.position(pos, ZONES[pos], items, link, previous, problems)


@pytest.mark.parametrize(
    "condition",
    [
        "after_snapshot",
        "leading_speech_cut",
        "continues_segment",
        "has_parent",
        "ambiguous_source",
        "uncontested_wake",
        "saturation",
        "wave_end",
        "at_limit",
    ],
)
def test_excluded_contact_still_has_acoustic_record_but_never_a_hit(condition):
    if condition == "saturation":
        item = observation(changes=dict(clipped_samples=1))
    elif condition == "wave_end":
        item = observation(frames=90)
    elif condition == "at_limit":
        item = observation(0, 150)
        assert condition in item["excluded"]
    else:
        item = observation(changes={condition: True})
    assert item["contrast"]["positions"]["first"]["joint_probe"]
    pos = classify([item])
    assert condition in pos["excluded"]
    assert not pos["metrics"]["eligible"] and not pos["metrics"]["joint_new"]


def test_geometry_excludes_unseen_partial_duplicate_and_mixed_positions():
    full = observation()
    assert classify([full])["metrics"]["strict_new_clean"]
    for items, why in [
        ([], "absent"),
        ([observation(61, 90)], "partial"),
        ([observation(40, 120)], "mixed"),
        ([full, full], "duplicate"),
        ([observation(50, 66), observation(66, 90)], "duplicate"),
    ]:
        item = classify(items)
        assert item["status"] == why and not item["metrics"]["eligible"]
    for pos in [
        classify([full], comparable=False),
        classify([full], contacts=1),
        classify([full, dict(full, kind=3)]),
    ]:
        assert pos["metrics"]["eligible"]
        assert (
            not pos["metrics"]["additional_possible"]
            and not pos["metrics"]["strict_new"]
        )
    alert = classify([full], problems=["guard"])["metrics"]
    assert alert["strict_new"] and not alert["strict_new_clean"]
    control = classify([observation(84, 140, position=107)], pos=1)
    assert control["metrics"]["strict_new_clean"] and control["category"] == "control"


def test_all_720_positions_and_no_ambient_preserve_control_denominators():
    rows = []
    for i in range(360):
        positions = {}
        for j, name in enumerate(("first", "second")):
            value = classify([], pos=j)
            k = i * 2 + j
            value["category"] = (
                "off_here" if k < 30 else "other" if k < 480 else "control"
            )
            positions[name] = value
        rows.append(
            dict(
                id=str(i),
                positions=positions,
                clips=[],
                alerts=[],
                counts=dict.fromkeys(score.source.COUNTS, 0),
                gap=score.source.bank.GAPS[i % 5],
            )
        )
    summary = score.summarize(rows)
    assert summary["positions"]["control"]["n"] == 240
    assert summary["positions"]["off_here"]["n"] == 30
    assert summary["positions"]["all"]["geometry"] == dict(absent=720)
    assert summary["positions"]["all"]["strict_new_clean"] == 0
    with pytest.raises(Invalid):
        score.summarize(rows[:-1])


@pytest.mark.parametrize(
    "head,frame,level,blocked",
    [
        ("bank", 64, ON, False),
        ("bank", 64, float(np.nextafter(np.float32(0.55), np.float32(0))), False),
        ("bank", 64, float(np.float32(0.55)), True),
        ("bank", 64, float(np.nextafter(np.float32(0.55), np.float32(1))), True),
        ("bank", 0, 0.56, True),
        ("bank", 65, 0.56, False),
        ("primary", 0, ON, True),
        ("primary", 64, ON, True),
        ("primary", 65, ON, False),
    ],
)
def test_veto_includes_the_same_frame_and_respects_bank_threshold(
    head, frame, level, blocked
):
    pcm = np.zeros(120 * F, np.float32)
    item = clip(np.zeros(120 * F, "<i2").tobytes(), 50, 90)
    full = signals(120, [64])
    full[head][frame] = level
    c = score.observation(item, pcm, full, ZONES, lambda _: (signals(40, [14]), {}))
    assert c["veto_through_probe"] is blocked
    metrics = classify([c])["metrics"]
    if head == "bank" or frame < 50:
        assert metrics["strict_new_clean"]
        assert metrics["strict_new_no_veto"] is not blocked
    else:
        assert not metrics["strict_new_no_veto"]


def test_alerts_are_per_wave_not_assumed_timing_of_lost_speech():
    wave = dict.fromkeys(score.source.COUNTS, 0)
    wave.update(clips=[], late_us=[0, 79999])
    assert score.alerts(wave) == []
    wave.update(
        guard=1,
        dropped=1,
        late_us=[0, 80000],
        detected=2,
        selected=1,
        clips=[dict(kind=3, has_parent=True, parent=None)],
    )
    assert set(score.alerts(wave)) == {
        "guard",
        "dropped",
        "overrun",
        "selection_gap",
        "unlocated",
        "orphan",
    }
    wave.update(
        no_speech=1,
        incomplete=1,
        detected=3,
        selected=1,
        clips=[dict(kind=1, has_parent=False, parent=None)],
    )
    assert set(score.alerts(wave)) == {
        "guard",
        "dropped",
        "overrun",
        "no_speech",
        "incomplete",
    }
