"""EA1-X fixtures use only fabricated frame scores and segment coordinates."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import pytest

import boundary_trace as trace
import corpus
from experiment import Invalid

F = 1280


def _manifest(split):
    profiles = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    rows = []
    for v, (name, speaker, speed) in enumerate(corpus.VOICES[split]):
        for i, (text, label) in enumerate(corpus.phrases(split)):
            for p, profile in enumerate(profiles):
                key = f"{split}-{v}-{i:03}-{p}"
                named = text.startswith("Nexa, ")
                pause = [160, 320, 480, 720][(v + i) % 4] if p == 2 and named else 0
                end = 56 * F + pause * 16
                rows.append(
                    dict(
                        schema="nexa-synthetic-v1",
                        split=split,
                        id=key,
                        voice=name,
                        voice_sha256=corpus.VOICE_HASHES[name],
                        speaker=speaker,
                        length_scale=speed,
                        profile=profile,
                        text=text,
                        expected=label,
                        action=label in corpus.EFFECTS,
                        request=label != "none",
                        named=named,
                        seed=10000 * (v + 1) + 100 * i + p,
                        onset=30 * F + p * 320,
                        pause_ms=pause,
                        room="escritorio",
                        end=end,
                        clipped=0,
                        samples=end + 66 * F,
                        sha256=hashlib.sha256(key.encode()).hexdigest(),
                    )
                )
    return rows


def _event(case):
    frames = case["samples"] // F
    scores = [[0.01, 0.02, 1.0] for _ in range(frames)]
    scores[31][0] = 0.75
    scores[38][1] = 0.875
    scores[77][0] = 0.9375
    return dict(
        id=case["id"],
        sha256=case["sha256"],
        clips=[],
        frames=frames,
        trace=scores,
        peak=0.9375,
        secondary=0.875,
        max_wake_ms=1.0,
        detected=1,
        selected=0,
        no_speech=1,
        incomplete=0,
        guard=0,
        dropped=0,
        threshold=0.4000000059604645,
    )


def publish(row, *, first=16, last=64, kind=1, tail="quiet", score=None):
    clip = dict(
        start=first * F,
        end=last * F,
        kind=kind,
        solo=True,
        rms=0.1,
        score=score if score is not None else (0.75 if kind == 1 else 0.875),
        leading_speech_cut=False,
        command_tail=tail,
        shadow_ms=0,
        shadow="" if kind == 1 else "synthetic verifier",
    )
    row["clips"].append(clip)
    row.update(selected=len(row["clips"]), no_speech=0, detected=len(row["clips"]))
    return clip


@pytest.fixture(scope="module")
def bank():
    return _manifest("holdout")


@pytest.fixture
def sample(bank):
    case = bank[0].copy()
    row = _event(case)
    publish(row)
    return case, row


def test_timing_is_the_only_ignored_data_and_b_has_only_vetoes(bank, monkeypatch):
    a = list(map(_event, bank))
    publish(a[0])
    publish(a[1], kind=5, tail="unknown")
    publish(a[2], tail="continued")
    b = a.copy()
    for i in (0, 1):
        b[i] = deepcopy(a[i])
        b[i]["clips"][0].update(command_tail="continued", shadow_ms=39)
    ref = a.copy()
    ref[1] = deepcopy(a[1])
    ref[1]["trace"][2][2] = 78.5
    ref[1]["max_wake_ms"] = 78.5
    ref[1]["clips"][0]["shadow_ms"] = 33
    before = deepcopy([a[0], b[1], ref[1]])

    def external(*args, **kwargs):
        raise AssertionError("unexpected I/O")

    with monkeypatch.context() as m:
        m.setattr("builtins.open", external)
        report = trace.compare(bank, ref, {"b": b, "a": a})
    assert before == [a[0], b[1], ref[1]]
    assert report["schema"] == "nexa-boundary-trace-v1" and report["synthetic_only"]
    assert report["production_authorized_by_report"] is False
    assert report["waves"] == 280 and report["split"] == "holdout"
    reference = report["comparisons"]["reference"]
    assert reference["same_capture"] and reference["same_asr_inputs"]
    assert reference["changed_indices"] == []
    diff = report["comparisons"]["b"]
    assert diff["changed_indices"] == diff["clip_changed_indices"] == [0, 1]
    assert (
        not diff["same_capture"]
        and diff["same_asr_inputs"]
        and not diff["asr_changed_indices"]
    )
    assert diff["overall"]["clip_fields"]["command_tail"] == 2
    assert diff["requests"]["first_tail"]["quiet"]["continued"] == 1
    assert diff["requests"]["first_tail"]["unknown"]["continued"] == 1
    assert diff["requests"]["paired"]["complete_quiet"]["lost"] == 1
    assert diff["overall"]["waves_new_quiet_uncut"] == 0
    assert report["totals"]["a"]["requests"]["n"] == 120
    assert report["totals"]["b"]["controls"]["n"] == 160
    assert report["totals"]["b"]["overall"]["tails"]["continued"] == 3
    body = json.dumps(report, allow_nan=False)
    assert json.loads(body) == report
    for private in (
        bank[0]["id"],
        bank[0]["sha256"],
        bank[0]["text"],
        "synthetic verifier",
        "shadow_ms",
        "max_wake_ms",
    ):
        assert private not in body


def test_measure_reference_drift_and_real_changes_separately(bank):
    a = list(map(_event, bank))
    control = next(i for i, c in enumerate(bank) if not c["request"])
    publish(a[0])
    publish(a[1], last=54)
    publish(a[control + 1], kind=5)
    ref = a.copy()
    ref[0] = deepcopy(a[0])
    ref[0]["trace"][0] = [0.02, 0.03, 0.5]
    ref[0]["trace"][1][1] = 0.2
    ref[0]["trace"][77][0] = ref[0]["peak"] = 1.0
    ref[0]["clips"][0]["command_tail"] = "unknown"
    ref[control] = deepcopy(a[control])
    ref[control]["guard"] = 1
    c = a.copy()
    c[0] = _event(bank[0])
    c[1] = deepcopy(a[1])
    c[1]["clips"][0]["end"] = 56 * F
    c[control] = _event(bank[control])
    publish(c[control])
    f = a.copy()
    f[0] = deepcopy(a[0])
    f[0]["clips"][0]["leading_speech_cut"] = True
    f[control + 1] = deepcopy(a[control + 1])
    f[control + 1]["clips"][0]["shadow"] = "another hidden hypothesis"
    report = trace.compare(bank, ref, dict(a=a, b=a, c=c, f=f))
    reference = report["comparisons"]["reference"]
    assert reference["changed_indices"] == [0, control]
    assert reference["clip_changed_indices"] == [0]
    assert reference["asr_changed_indices"] == []
    assert reference["overall"]["score_frames"] == dict(
        primary=2, secondary=2, either=3
    )
    assert reference["requests"]["event_fields"]["peak"] == 1
    assert reference["controls"]["event_fields"]["guard"] == 1
    candidate = report["comparisons"]["c"]
    assert (
        candidate["changed_indices"]
        == candidate["asr_changed_indices"]
        == [0, 1, control]
    )
    assert candidate["requests"]["paired"]["published"]["lost"] == 1
    assert candidate["requests"]["paired"]["complete"] == dict(
        neither=118, both=0, gained=1, lost=1
    )
    assert candidate["controls"]["paired"]["published"]["gained"] == 1
    assert (
        candidate["controls"]["waves_new_interval"]
        == candidate["controls"]["waves_new_quiet_uncut"]
        == 1
    )
    assert candidate["requests"]["first_close"]["during"]["after"] == 1
    assert candidate["requests"]["first_end_delta_ms"]["p50"] == 160
    metadata = report["comparisons"]["f"]
    assert metadata["same_asr_inputs"] and metadata["clip_changed_indices"] == [
        0,
        control + 1,
    ]
    assert metadata["requests"]["clip_fields"]["leading_speech_cut"] == 1
    assert metadata["controls"]["clip_fields"]["shadow"] == 1
    assert metadata["controls"]["waves_new_clip"] == 1
    assert "another hidden" not in json.dumps(report)


def test_each_contact_counts_even_if_wave_already_delivered(sample):
    case, row = sample
    extra = deepcopy(row)
    publish(extra, first=65, last=110, score=0.9375)
    delta = trace._comparison([trace._delta(case, row, extra, "c")])
    assert delta["paired"]["multiple"]["gained"] == 1
    assert delta["paired"]["published"]["both"] == 1
    assert delta["clips"]["new_intervals"] == delta["clips"]["added"] == 1
    assert delta["waves_new_quiet_uncut"] == 1
    assert delta["unchanged_end"] == 1
    reordered = deepcopy(extra)
    reordered["clips"].reverse()
    delta = trace._delta(case, extra, reordered, "f")
    assert delta["changed"] and delta["asr"] and delta["clips"]
    assert delta["added"] == delta["removed"] == delta["new_clips"] == 0
    assert delta["clip_fields"]["start"] == 2


@pytest.mark.parametrize(
    ("before", "after", "ok"),
    [
        (left, right, left == right or right == "continued")
        for left in ("quiet", "unknown", "continued")
        for right in ("quiet", "unknown", "continued")
    ],
)
def test_only_monotonic_veto_transitions_in_b(sample, before, after, ok):
    case, a = sample
    a["clips"][0]["command_tail"] = before
    b = deepcopy(a)
    b["clips"][0]["command_tail"] = after
    if ok:
        result = trace._delta(case, a, b, "b")
        assert result["changed"] == (before != after)
        assert not result["asr"] and not result["new_quiet_uncut"]
    else:
        with pytest.raises(Invalid, match="ea1_not_veto_only"):
            trace._delta(case, a, b, "b")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("start", 17 * F),
        ("end", 65 * F),
        ("solo", False),
        ("kind", 5),
        ("score", 0.875),
        ("rms", 0.01),
        ("leading_speech_cut", True),
        ("shadow", "do-not-return"),
    ],
)
def test_every_content_field_fixed_for_b_even_while_vetoing(sample, key, value):
    case, a = sample
    b = deepcopy(a)
    b["clips"][0].update(command_tail="continued", shadow_ms=1)
    b["clips"][0][key] = value
    with pytest.raises(Invalid, match="^ea1_not_veto_only$"):
        trace._delta(case, a, b, "b")


@pytest.mark.parametrize(
    "fault", ["dropped", "added", "counter", "trace", "typed", "zero", "later_clip"]
)
def test_full_new_stream_cannot_hide_changes_on_last_wave(bank, fault):
    a = list(map(_event, bank))
    publish(a[-1])
    name = "b"
    b = a.copy()
    b[-1] = deepcopy(a[-1])
    if fault == "dropped":
        b[-1] = _event(bank[-1])
    elif fault == "added":
        publish(b[-1], first=62, last=105, score=0.9375)
    elif fault == "later_clip":
        for events in (a, b):
            publish(events[-1], first=62, last=105, score=0.9375)
        b[-1]["clips"][0]["command_tail"] = "continued"
        b[-1]["clips"][1]["leading_speech_cut"] = True
    elif fault == "counter":
        b[-1]["guard"] = 1
    elif fault == "trace":
        b[-1]["trace"][-1][1] = 0.123
        name = "c"
    else:
        a[-1]["trace"][-1][0] = 0.0
        b[-1]["trace"][-1][0] = 0 if fault == "typed" else -0.0
        name = "f"
    with pytest.raises(Invalid, match="ea1_(not_veto_only|changed_scores)"):
        trace.compare(bank, a, {"a": a, "b": a, name: b})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("shadow_ms", -1),
        ("shadow_ms", 2**32),
        ("shadow_ms", True),
        ("shadow", None),
        ("leading_speech_cut", 1),
        ("solo", 1),
        ("command_tail", None),
        ("command_tail", "Quiet"),
        ("start", False),
        ("kind", True),
        ("kind", 3),
        ("start", 16 * F + 1),
        ("end", 30 * F - 1),
        ("end", 29 * F),
        ("end", 110 * F),
        ("end", 64 * F + 640),
        ("score", -1),
        ("score", 0.25),
        ("score", 0.9375),
        ("rms", float("nan")),
        ("rms", True),
        ("unexpected", 1),
    ],
)
def test_corrupted_clip_identity_geometry_and_guard_fields(sample, field, value):
    case, row = sample
    row["clips"][0][field] = value
    with pytest.raises(Invalid):
        trace._capture([row], {case["id"]: case})


def test_maximum_cap_is_allowed_even_with_partial_final_frame(sample):
    case, row = sample
    row["clips"][0].update(start=7 * F, end=32 * F + 80000)
    assert trace._capture([row], {case["id"]: case})
    row["clips"][0]["start"] -= F
    with pytest.raises(Invalid, match="duration"):
        trace._capture([row], {case["id"]: case})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("id", "unknown"),
        ("sha256", "0" * 64),
        ("threshold", 0.4),
        ("peak", 0.8),
        ("secondary", False),
        ("max_wake_ms", 0.88),
        ("detected", True),
        ("selected", 0),
        ("guard", -1),
        ("incomplete", 1),
        ("frames", 1),
        ("dropped", 0.0),
        ("unexpected", 1),
    ],
)
def test_unauthenticated_capture_fields_are_invalid_even_for_reference(
    sample, key, value
):
    case, row = sample
    row[key] = value
    with pytest.raises(Invalid):
        trace._capture([row], {case["id"]: case})


@pytest.mark.parametrize(
    "fault",
    ["frame", "time", "negative", "shape", "counter", "clip_key", "trace_shape"],
)
def test_validation_of_ignored_timings_and_missing_fields(sample, fault):
    case, row = sample
    if fault == "frame":
        row["trace"].pop()
    elif fault == "time":
        row["trace"][0][2] = float("inf")
        row["max_wake_ms"] = float("inf")
    elif fault == "negative":
        row["trace"][0][2] = -1e-9
    elif fault == "shape":
        row["trace"][0] = tuple(row["trace"][0])
    elif fault == "counter":
        row.update(detected=2, selected=2, dropped=0)
    elif fault == "clip_key":
        del row["clips"][0]["command_tail"]
    else:
        row["trace"][0].append(0.1)
    with pytest.raises(Invalid):
        trace._capture([row], {case["id"]: case})


@pytest.mark.parametrize(
    "fault",
    [
        "missing_wave",
        "order",
        "text",
        "bounds",
        "type",
        "label",
        "split",
        "duplicate",
        "seed",
        "speaker",
        "profile",
        "length",
        "unknown",
    ],
)
def test_grid_cannot_be_forged_by_agreement_between_arms(bank, fault):
    cases = list(map(dict, bank))
    if fault == "order":
        cases[1], cases[0] = cases[0], cases[1]
    elif fault == "missing_wave":
        cases.pop()
    elif fault == "duplicate":
        cases[1]["sha256"] = cases[0]["sha256"]
    else:
        key, value = {
            "text": ("text", "not to be echoed"),
            "bounds": ("samples", 92 * F),
            "type": ("action", 1),
            "label": ("expected", "off"),
            "split": ("split", "absent"),
            "seed": ("seed", 99),
            "speaker": ("speaker", False),
            "profile": ("profile", "far"),
            "length": ("length_scale", 2.0),
            "unknown": ("extra", 0),
        }[fault]
        cases[0][key] = value
    with pytest.raises(Invalid) as exc:
        trace.compare(cases, [], dict(a=[], b=[]))
    assert "echoed" not in str(exc.value) and cases[0]["id"] not in str(exc.value)


@pytest.mark.parametrize(
    "names",
    [("a",), ("b",), ("A", "b"), ("a", "b", "z0"), ("a", "b", "é"), ("a", "b", True)],
)
def test_arm_names_are_closed(bank, names):
    with pytest.raises(Invalid, match="ea1_arms"):
        trace.compare(bank, [], {k: [] for k in names})


def test_guard_has_zero_requests_and_only_control_exposures():
    manifest = _manifest("guard")
    a = list(map(_event, manifest))
    z = list(a)
    z[3] = deepcopy(a[3])
    publish(z[3], kind=5).update(shadow="")
    result = trace.compare(manifest, a, dict(a=a, b=a, z=z))
    requests = result["comparisons"]["z"]["requests"]
    assert requests["n"] == 0 and requests["first_end_delta_ms"]["p50"] is None
    assert result["comparisons"]["z"]["controls"]["waves_new_quiet_uncut"] == 1
    assert result["totals"]["z"]["controls"]["empty_verifier"] == 1


def test_tune_grid_complete_and_capture_rows_cannot_swap_or_repeat():
    manifest = _manifest("tune")
    split, cases = trace._manifest(manifest)
    events = list(map(_event, manifest))
    assert split == "tune" and len(cases) == 348
    for rows in (events[:-1], [events[0], *events[:-1]], events[::-1], tuple(events)):
        with pytest.raises(Invalid):
            trace._capture(rows, cases)


def test_second_ordinal_veto_is_visible_when_first_keeps_the_wave_quiet(sample):
    case, a = sample
    publish(a, first=65, last=110, score=0.9375)
    b = deepcopy(a)
    b["clips"][1]["command_tail"] = "continued"
    result = trace._comparison([trace._delta(case, a, b, "b")])
    assert result["paired"]["quiet_uncut"]["both"] == 1
    assert result["first_tail"]["quiet"]["continued"] == 0
    assert result["all_tails"]["quiet"]["continued"] == 1
    assert result["all_closes"]["after"]["after"] == 2
    assert result["clips"]["new_quiet_uncut"] == 0
    assert result["clips"]["lost_quiet_uncut"] == 1
    b["clips"].pop()
    result = trace._comparison([trace._delta(case, a, b, "c")])
    assert result["all_tails"]["quiet"]["missing"] == 1
    assert result["all_closes"]["after"]["missing"] == 1
    assert result["clips"]["lost_intervals"] == 1
    assert result["paired"]["published"]["lost"] == 0


def test_extra_clips_and_new_waves_have_distinct_denominators():
    cases = _manifest("tune")
    a = list(map(_event, cases))
    for i, row in enumerate(a):
        if i % 3:
            publish(row, kind=1 if i % 3 == 1 else 5)
        if i % 11 == 1:
            publish(row, first=65, last=110, score=0.9375)
    c = deepcopy(a)
    for row in c[::3]:
        publish(row)
        row["clips"].sort(key=lambda clip: clip["end"])
    result = trace.compare(cases, a, dict(a=a, b=a, c=c))
    diff = result["comparisons"]["c"]
    assert diff["overall"]["paired"]["published"]["gained"] == 105
    assert diff["overall"]["paired"]["multiple"]["gained"] == 11
    assert diff["overall"]["clips"]["added"] == 116
    assert diff["overall"]["waves_new_interval"] == 116
    for group in ("requests", "controls", "overall"):
        for axis, pairs in diff[group]["paired"].items():
            assert sum(pairs.values()) == diff[group]["n"]
            assert pairs["gained"] - pairs["lost"] == (
                result["totals"]["c"][group]["waves"][axis]
                - result["totals"]["a"][group]["waves"][axis]
            )
