"""AG350. Synthetic S16LE and native-shaped events, entirely in memory."""

from copy import deepcopy
import math
import struct

import numpy as np
import pytest

from experiment import Invalid
import gain_events as gain
from hybrid_run import encode, sha
from test_dual_phase_events import idle, publish

F = 1280
FIRST, LAST = "tune-0-000-0", "tune-0-001-1"


def _wav(data):
    # Independent RIFF header for mono PCM. No wave module or file access.
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        len(data),
    )
    return header + data


def _rms(data, clip, skip):
    units = np.frombuffer(data, dtype="<i2")[
        clip["start"] + skip * F : clip["end"]
    ].astype(np.int64)
    return float(np.float32(math.sqrt(int(units @ units) / len(units)) / 32768))


def _stream(events):
    return b"".join(map(encode, events))


@pytest.fixture
def trial():
    cases, pcm = {}, {}
    for i, key in enumerate((FIRST, LAST)):
        levels = np.arange(1, 153, dtype="<i2") * (80 + i)
        x = np.repeat(levels, F)
        x[::2] *= -1
        x[16 * F : 16 * F + 4] = (-32768, 32767, 32440, -32441)
        pcm[key] = x.tobytes()
        cases[key] = dict(
            schema="nexa-synthetic-v1",
            split="tune",
            id=key,
            samples=len(x),
            sha256=sha(_wav(pcm[key])),
        )
    events = [idle(c) for c in cases.values()]
    a = publish(events[1], 5, first=14, last=46, tick=34)
    a.update(
        leading_speech_cut=True, command_tail="continued", rms=_rms(pcm[LAST], a, 0)
    )
    b = publish(events[1], 1, first=55, last=105, tick=78)
    b.update(rms=_rms(pcm[LAST], b, 9))
    return cases, events, pcm


def _reject(cases, raw, pcm):
    with pytest.raises(Invalid, match="^ag350_events$") as exc:
        gain.validate(cases, raw, pcm)
    assert exc.value.__cause__ is exc.value.__context__ is None


@pytest.mark.parametrize("reverse", [False, True])
def test_acquisition_order_idle_multiple_and_exact_bytes(trial, reverse):
    cases, events, pcm = trial
    if reverse:
        cases = dict(reversed(cases.items()))
        pcm = dict(reversed(pcm.items()))
        events.reverse()
    before = deepcopy((cases, events, pcm))
    raw = _stream(events)
    got = gain.validate(cases, raw, pcm)
    assert list(got) == list(cases)
    assert _stream(got.values()) == raw
    assert not got[FIRST]["clips"] and len(got[LAST]["clips"]) == 2
    assert (cases, events, pcm) == before


@pytest.mark.parametrize("skip", [0, 1, 5, 9, 10])
def test_decision_level_offset_is_bounded_in_whole_frames(trial, skip):
    cases, events, pcm = trial
    clip = events[-1]["clips"][-1]
    clip["rms"] = _rms(pcm[LAST], clip, skip)
    if skip > 9:
        _reject(cases, _stream(events), pcm)
    else:
        assert gain.validate(cases, _stream(events), pcm)[LAST] == events[-1]


@pytest.mark.parametrize(
    "size, ok",
    [
        (13 * F, False),
        (14 * F, True),
        (14 * F + 640, False),
        (80000, False),
        (80000 + F, True),
        (80000 + 25 * F, True),
        (80000 + 26 * F, False),
    ],
)
def test_duration_and_partial_final_frame_only_at_cap(trial, size, ok):
    cases, _, pcm = trial
    events = [idle(c) for c in cases.values()]
    clip = publish(events[1], 1, first=0, tick=0)
    clip.update(end=size, command_tail="unknown")
    clip["rms"] = _rms(pcm[LAST], clip, 0)
    if ok:
        assert gain.validate(cases, _stream(events), pcm)[LAST] == events[1]
    else:
        _reject(cases, _stream(events), pcm)


@pytest.mark.parametrize(
    "fault",
    [
        "pcm_order",
        "missing_pcm",
        "extra_pcm",
        "mutable",
        "short",
        "outside_clip",
        "idle",
        "raw_pin",
        "schema",
        "split",
        "id",
        "case_samples",
        "anchored_wrong_rms",
    ],
)
def test_pcm_and_manifest_must_match_even_without_delivery(trial, fault):
    cases, events, pcm = trial
    if fault == "pcm_order":
        pcm = dict(reversed(pcm.items()))
    elif fault == "missing_pcm":
        del pcm[LAST]
    elif fault == "extra_pcm":
        pcm["extra"] = pcm[LAST]
    elif fault == "mutable":
        pcm[LAST] = bytearray(pcm[LAST])
    elif fault == "short":
        pcm[LAST] = pcm[LAST][:-2]
    elif fault in ("outside_clip", "idle"):
        key = LAST if fault == "outside_clip" else FIRST
        pcm[key] = pcm[key][:-2] + b"\0\0"
    elif fault == "raw_pin":
        cases[LAST]["sha256"] = events[1]["sha256"] = sha(pcm[LAST])
    elif fault in ("schema", "split", "id"):
        cases[LAST][fault] = "canary"
    elif fault == "case_samples":
        cases[LAST]["samples"] = float(cases[LAST]["samples"])
    elif fault == "anchored_wrong_rms":
        pcm[LAST] = pcm[FIRST]
        cases[LAST]["sha256"] = events[1]["sha256"] = sha(_wav(pcm[LAST]))
    _reject(cases, _stream(events), pcm)


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "text",
        "order",
        "duplicate",
        "extra",
        "missing",
        "lf",
        "crlf",
        "blank",
        "utf8",
        "duplicate_key",
        "nan",
        "infinity",
    ],
)
def test_framing_and_all_identities_are_strict(trial, fault):
    cases, events, pcm = trial
    a, b = map(encode, events)
    raw = a + b
    if fault == "empty":
        _reject({}, b"", {})
        return
    malformed = {
        "text": raw.decode(),
        "order": b + a,
        "duplicate": a + a,
        "extra": raw + b,
        "missing": a,
        "lf": raw[:-1],
        "crlf": raw.replace(b"\n", b"\r\n"),
        "blank": a + b"\n" + b,
        "utf8": a + b"\xff" + b,
        "duplicate_key": a + b.replace(b'"solo":true', b'"solo":true,"solo":true', 1),
        "nan": a + b.replace(b"1.0", b"NaN", 1),
        "infinity": a + b.replace(b"1.0", b"1e999", 1),
    }[fault]
    _reject(cases, malformed, pcm)


@pytest.mark.parametrize(
    "fault",
    [
        "threshold",
        "frames",
        "sha",
        "id",
        "extra",
        "bool",
        "count",
        "balance",
        "width",
        "length",
        "maximum",
        "score_range",
        "clock",
        "max_clock",
        "score",
        "start",
        "rms",
        "solo",
        "cut",
        "tail",
        "surrogate",
        "ms",
        "primary_verifier",
    ],
)
def test_reject_native_drift_in_the_last_record(trial, fault):
    cases, events, pcm = trial
    event = events[-1]
    a, b = event["clips"]
    if fault == "threshold":
        event["threshold"] = 0.4
    elif fault == "frames":
        event["frames"] += 1
    elif fault == "sha":
        event["sha256"] = cases[FIRST]["sha256"]
    elif fault == "id":
        event["id"] = "canary"
    elif fault == "extra":
        event["settle_ms"] = 0
    elif fault == "bool":
        event["guard"] = False
    elif fault == "count":
        event["selected"] -= 1
    elif fault == "balance":
        event["no_speech"] += 1
    elif fault == "width":
        event["trace"][-1] = [0.0, 0.0]
    elif fault == "length":
        event["trace"].pop()
    elif fault == "maximum":
        event["secondary"] = 0.5
    elif fault == "score_range":
        event["trace"][-1] = [1.5, 0.0, 1.0]
        event["peak"] = 1.5
    elif fault == "clock":
        event["trace"][-1] = [0.0, 0.0, -1.0]
    elif fault == "max_clock":
        event["trace"][-1] = [0.0, 0.0, 1e40]
        event["max_wake_ms"] = 1e40
    elif fault == "score":
        b["score"] = 0.75
    elif fault == "start":
        b["start"] += 1
    elif fault == "rms":
        b["rms"] = math.nextafter(b["rms"], 0)
    elif fault == "solo":
        a["solo"] = 1
    elif fault == "cut":
        a["leading_speech_cut"] = 1
    elif fault == "tail":
        b["command_tail"] = "canary"
    elif fault == "surrogate":
        a["shadow"] = "canary\ud800"
    elif fault == "ms":
        a["shadow_ms"] = 2**32
    elif fault == "primary_verifier":
        b["shadow"] = "canary"
    _reject(cases, _stream(events), pcm)


@pytest.mark.parametrize(
    "axis, value",
    [(0, 0.01), (1, 0.01), (2, 0.01), (0, -0.0), (1, 0), (2, 0)],
)
def test_native_trace_rejects_non_f32_and_noncanonical_zero_below_maximum(
    trial, axis, value
):
    cases, events, pcm = trial
    tick = events[-1]["trace"][-1].copy()
    tick[axis] = value
    events[-1]["trace"][-1] = tick
    _reject(cases, _stream(events), pcm)


@pytest.mark.parametrize(
    "field, bad", [("peak", 0), ("secondary", -0.0), ("max_wake_ms", 1)]
)
def test_maxima_must_have_native_float_representation_even_when_equal(
    trial, field, bad
):
    cases, events, pcm = trial
    assert bad == events[0][field]
    events[0][field] = bad
    _reject(cases, _stream(events), pcm)


def test_negative_zero_is_not_a_native_rms(trial):
    cases, _, pcm = trial
    pcm[LAST] = bytes(len(pcm[LAST]))
    cases[LAST]["sha256"] = sha(_wav(pcm[LAST]))
    events = [idle(c) for c in cases.values()]
    clip = publish(events[1], 1)
    clip["rms"] = -0.0
    _reject(cases, _stream(events), pcm)


def test_stable_hash_omits_only_the_three_timers_and_keeps_evidence(trial):
    cases, events, pcm = trial
    event = gain.validate(cases, _stream(events), pcm)[LAST]
    before = deepcopy(event)
    content = deepcopy(event)
    del content["max_wake_ms"]
    for trace in content["trace"]:
        del trace[2]
    for clip in content["clips"]:
        del clip["shadow_ms"]
    digest = gain.stable(event)
    assert digest == sha(encode(content)) and event == before
    event["trace"][1] = [0.0, 0.0, 5.0]
    event["max_wake_ms"] = 5.0
    event["clips"][0]["shadow_ms"] += 1
    assert gain.stable(dict(reversed(event.items()))) == digest
    for i, key, value in (
        (0, "leading_speech_cut", False),
        (1, "command_tail", "unknown"),
        (0, "shadow", "different"),
        (1, "solo", False),
    ):
        changed = deepcopy(event)
        changed["clips"][i][key] = value
        assert gain.stable(changed) != digest
    event["trace"][1][0] = 0.125  # Below the peak and threshold.
    assert gain.stable(event) != digest


def test_stable_never_repairs_an_invalid_trace(trial):
    event = trial[1][0]
    event["trace"][0] = [0.0, 0.0, 1.0, 2.0]
    with pytest.raises(Invalid, match="^ag350_stable$"):
        gain.stable(event)
