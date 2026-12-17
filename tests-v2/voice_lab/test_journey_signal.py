"""Signal evidence must remain local to the first entry and to the same samples."""

from hashlib import sha256

import numpy as np
import pytest

from experiment import Invalid
import journey_signal as sig


@pytest.fixture
def probe(monkeypatch):
    n = 2

    def meter(room):
        m = dict.fromkeys(sig.COUNTERS, 0)
        m.update(dict.fromkeys(sig.METERS, n))
        if room == "escritorio":
            m.update(extra_frames=n, detected=1, selected=1, published=1)
        return dict(m, id=room, frames_complete=True, lag_us=[1] * n, wake_us=[2] * n)

    case = dict(room="escritorio", text="Nexa, apagá la luz", samples=n * 1280)
    x = (np.arange(case["samples"], dtype="<f4") / 32768).astype("<f4")
    first = dict(pcm_sha256=sha256(x).hexdigest(), rate=16000, samples=len(x))
    pub = dict(
        first,
        kind=1,
        room=case["room"],
        shadow="",
        shadow_ms=0,
        wake=0.7,
        rms=0.02,
        leading_speech_cut=False,
        solo=True,
        ambiguous=False,
    )

    def ev(name, body, t):
        return dict(event=name, body=body, us=t)

    events = [
        ev("publication", pub, 100),
        ev("asr", first, 200),
        ev("asr_end", dict(latency_ms=90, text="NEXA apaga la luz."), 110200),
    ]
    row = dict(
        case={"scene": "solo"},
        audio=dict(frames=n, rooms=[meter(r) for r in sig.ROOMS]),
        events=events,
    )
    joins = [dict(start=1, finish=2, paired=True)]
    interval = dict(
        status="unique",
        begin=0,
        end=len(x),
        leading_lost=0,
        trailing_lost=0,
        complete=True,
    )
    monkeypatch.setattr(
        sig,
        "locate",
        lambda *args: {
            i: interval for i, e in enumerate(events) if e["event"] == "publication"
        },
    )
    monkeypatch.setattr(sig, "_tracks", lambda *args: {"escritorio": (x, 0)})

    def check():
        return sig.check(None, case, row, joins)

    return check, events, joins, row["audio"]["rooms"], interval, x


@pytest.mark.parametrize("kind", [1, 4, 5])
def test_coincident(kind, probe):
    check, events, *_ = probe
    events[0]["body"]["kind"] = kind
    r = check()
    assert r["complete"] and r["asr_ok"] and r["command_n"] == 1 and not r["reasons"]
    assert r["alternate"] == (kind != 1)
    assert r["primary_read"] == dict(
        words=4,
        edits=0,
        exact=True,
        empty=False,
        initial_name=True,
        negation_lost=False,
        cancel_lost=False,
        rpc_ms=110,
        worker_ms=90,
    )


@pytest.mark.parametrize(
    "key,val,flag",
    [
        ("leading_speech_cut", True, "leading_speech_cut"),
        ("room", "living", "other_mic"),
    ],
)
def test_authority_not_inferred(probe, key, val, flag):
    check, events, *_ = probe
    events[0]["body"][key] = val
    r = check()
    assert flag in r["reasons"] and r["coverage"] and not r["complete"]


def test_ambient_even_when_complete(probe):
    check, events, joins, rooms, *_ = probe
    events[0]["body"]["kind"] = 2
    del events[1:]
    joins.clear()
    rooms[0]["published"] = 0
    r = check()
    assert (
        not r["command"] and not r["complete"] and "noncommand_complete" in r["reasons"]
    )


def test_telemetry_requires_every_frame(probe):
    check, _, _, rooms, *_ = probe
    rooms[-1]["recoveries"] = 1
    with pytest.raises(Invalid):
        check()
    rooms[-1]["frames_complete"] = False
    r = check()
    assert not r["stable"] and "reopened_mic" in r["reasons"]
    rooms[0]["lag_us"].clear()
    with pytest.raises(Invalid):
        check()


def test_no_choosing_favorable_later_publication(probe):
    check, events, _, rooms, interval, _ = probe
    events.append(events[0])
    rooms[0]["published"] = 2
    assert "multiple_commands" in check()["reasons"] and not check()["complete"]
    events.pop()
    rooms[0]["published"] = 1
    interval.update(leading_lost=1, complete=False)
    r = check()
    assert r["desk"] and not r["complete"] and "onset_lost" in r["reasons"]


@pytest.mark.parametrize(
    "pad,changed", [(160, False), (320, False), (0, True), (80, False), (320, True)]
)
def test_only_original_bytes_after_valid_padding(probe, pad, changed):
    check, events, joins, _, _, x = probe
    a, b = events[1:3]
    raw = bytes(pad * 16 * 4) + x.tobytes()
    if changed:
        raw = b"x" + raw[1:]
    events.extend(
        [
            dict(
                a,
                body=dict(
                    a["body"], samples=len(raw) // 4, pcm_sha256=sha256(raw).hexdigest()
                ),
            ),
            b,
        ]
    )
    joins.append(dict(start=3, finish=4, paired=True))
    r = check()
    assert r["complete"] == (not changed and pad in (160, 320))
    assert r["primary_read"]["exact"] and r["calls"] == 2
    assert ("padded_reread" if r["complete"] else "asr_other_clip") in r["reasons"]


def test_later_call_cannot_supply_first_missing(probe):
    check, events, joins, *_ = probe
    events.extend(events[1:3])
    joins.append(dict(start=3, finish=4, paired=True))
    joins[0]["paired"] = False
    assert not check()["asr_ok"] and not check()["primary_read"]
    joins[0]["paired"] = True
    events[2] = dict(events[2], body=dict(text="", latency_ms=90))
    assert not check()["complete"] and check()["primary_read"]["edits"] == 4


def test_control_negation_and_retraction_are_preserved():
    r = sig._words({"text": "Nexa no prendas, cancelá"}, {"text": "Nexa prendé"})
    assert r["negation_lost"] and r["cancel_lost"] and not r["exact"]


@pytest.mark.parametrize(
    "offsets,delay,ok",
    [
        ([160, 320], 5_000_000, True),
        ([160], 5_000_001, True),
        ([320, 160], 5_000_000, False),
        ([160, 320], 4_999_999, False),
        ([160, 160], 5_000_000, False),
        ([160, 320, 160], 5_000_000, False),
        ([0], 5_000_000, False),
        ([80], 5_000_000, False),
    ],
)
def test_post_turn_silence_is_a_distinct_measurement(probe, offsets, delay, ok):
    check, events, joins, _, _, x = probe
    events[0]["body"]["id"] = "first"
    events.append(
        dict(event="turn", body=dict(id="first", value={"admitted": True}), us=120000)
    )
    for i, pad in enumerate(offsets):
        raw = bytes(pad * 64) + x.tobytes()
        when = events[0]["us"] + delay + i * 1_000_000
        start = len(events)
        events.append(
            dict(
                events[1],
                us=when,
                body=dict(
                    events[1]["body"],
                    samples=len(raw) // 4,
                    pcm_sha256=sha256(raw).hexdigest(),
                ),
            )
        )
        events.append(dict(events[2], us=when + 200000))
        joins.append(dict(start=start, finish=start + 1, paired=True))
    result = check()
    assert result["complete"] == ok
    assert result["primary_read"]["rpc_ms"] == 110
    assert result["command_n"] == 1 and result["calls"] == 1 + len(offsets)
    if ok:
        assert "post_turn_padding" in result["reasons"]
        joins[0]["paired"] = False
        assert check()["primary_read"] is None and not check()["complete"]
