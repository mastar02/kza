"""KS828. Rebuild clocks on synthetic S16 waves with an in-memory Silero double."""

from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode
import ssl_acquire as capture
import ssl_traces as study

NAMES = ("ba1", "hf2", "wn4")
# Deliberately not lexical. The second window closes on the last frame.
ROWS = (
    ("zero", 0, 12, -2.0),
    ("last", 1, 14, 1.5),
    ("absent", None, 13, None),
    ("short", 2, None, None),
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def stamp(keys):
    return digest((json.dumps(list(keys), separators=(",", ":")) + "\n").encode())


@pytest.fixture
def batch(tmp_path, monkeypatch):
    cases, audio, refs, rows = {}, {}, {}, {}
    starts, visited, loaded = [], [], []
    for i, name in enumerate(NAMES):
        cases[name], audio[name], refs[name], rows[name] = {}, {}, {}, {}
        for j, (key, first, p12, score) in enumerate(ROWS):
            tag = 10 * (i + 1) + j
            samples = np.full(14 * 1280, tag, dtype="<i2")
            if first is not None:
                samples[first * 1280 + 1] = -32768
            raw = samples.tobytes()
            cases[name][key] = dict(tag=tag)
            audio[name][key] = raw
            refs[name][key] = (digest(raw), p12)
            rows[name][key] = dict(
                pcm=digest(raw),
                p12=p12,
                vad=first,
                tick=first + 13 if score is not None else None,
                score=score,
                features=digest(bytes([tag])) if score is not None else None,
            )

    class Vad:
        def run(self, names, feeds):
            block = feeds["input"][0, -512:]
            if not feeds["state"].any():
                starts.append(int(block[0] * 32768))
            hot = np.any(block == -1.0)
            return np.array([[hot]], np.float32), feeds["state"] + 1

    def engine(root):
        loaded.append(root)
        return Vad()

    def waves(root, name, reverse):
        assert root == tmp_path
        visited.append((name, reverse))
        data = audio[name]
        return cases[name], dict(reversed(data.items())) if reverse else data

    def orders(reverse):
        return {k: stamp(reversed(v) if reverse else v) for k, v in cases.items()}

    monkeypatch.setattr(study.ssl_window.front, "engine", engine)
    monkeypatch.setattr(study.banks, "_waves", waves)
    monkeypatch.setattr(study.banks, "_SIZES", dict.fromkeys(NAMES, len(ROWS)))
    return SimpleNamespace(
        cases=cases,
        audio=audio,
        refs=refs,
        trace=json.loads(encode(rows)),
        root=tmp_path,
        orders=orders,
        loaded=loaded,
        visited=visited,
        starts=starts,
    )


def check(b, reverse=False, order=None):
    return study.validate(
        b.root, b.refs, b.trace, b.orders(reverse) if order is None else order, reverse
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_json_key_order_is_not_the_recorded_traversal(batch, reverse):
    b = batch
    assert list(b.trace["ba1"]) != list(b.cases["ba1"])
    order = b.orders(reverse)
    original = deepcopy((b.cases, b.audio, b.refs, b.trace, order))
    result = check(b, reverse, order)
    assert result == b.cases and list(result) == list(NAMES)
    assert all(list(result[k]) == list(b.cases[k]) for k in NAMES)
    assert original == (b.cases, b.audio, b.refs, b.trace, order)
    assert b.loaded == [b.root]
    names = NAMES[::-1] if reverse else NAMES
    assert b.visited == [(k, reverse) for k in names]
    tags = [c["tag"] for cases in b.cases.values() for c in cases.values()]
    assert b.starts == (tags[::-1] if reverse else tags)


def test_serialized_ks824_rows_can_share_a_vector_but_not_pcm(batch):
    vad = study.ssl_window.front.engine(batch.root)
    encoder = SimpleNamespace(extract=lambda _: np.zeros((6, 768), dtype=np.float32))
    head = SimpleNamespace(score=lambda _: -1.25)
    seen = set()
    rows = {
        name: {
            key: capture._one(raw, batch.refs[name][key], seen, vad, encoder, head)[0]
            for key, raw in data.items()
        }
        for name, data in batch.audio.items()
    }
    batch.trace = json.loads(encode(rows))
    assert check(batch) == batch.cases


@pytest.mark.parametrize("what", ["wrong_pass", "wrong_audio", "resealed", "type"])
def test_order_checked_against_case_sequence_and_actual_wave_order(batch, what):
    order = batch.orders(what == "wrong_pass")
    if what in ("wrong_audio", "resealed"):
        data = batch.audio["hf2"]
        batch.audio["hf2"] = dict(reversed(data.items()))
        if what == "resealed":
            order["hf2"] = stamp(batch.audio["hf2"])
    if what == "type":
        order["hf2"] = True
    with pytest.raises(Invalid, match="^ks828_order$"):
        check(batch, order=order)


@pytest.mark.parametrize("area", ["cases", "audio", "refs", "trace"])
def test_missing_position_is_not_an_absence(batch, area):
    del getattr(batch, area)["wn4"]["absent"]
    with pytest.raises(Invalid, match="^ks828_cases$"):
        check(batch)


def test_matching_shorter_inventories_are_not_a_complete_bank(batch):
    for data in (batch.cases, batch.audio, batch.refs, batch.trace):
        del data["wn4"]["short"]
    with pytest.raises(Invalid, match="^ks828_cases$"):
        check(batch)


def test_bad_envelope_never_initializes_vad(batch):
    with pytest.raises(Invalid, match="^ks828_inputs$"):
        check(batch, 1)
    with pytest.raises(Invalid, match="^ks828_banks$"):
        check(batch, order={"hf2": "f" * 64})
    batch.trace["extra"] = {}
    with pytest.raises(Invalid, match="^ks828_banks$"):
        check(batch)
    assert not batch.loaded


@pytest.mark.parametrize("what", ["changed", "partial", "same_bank", "across_banks"])
def test_wave_identity_including_the_unread_suffix_and_global_duplicates(batch, what):
    raw = batch.audio["hf2"]["last"]
    if what == "changed":
        raw = raw[:-1] + b"\x01"
    elif what == "partial":
        raw = raw[:-2]
    else:
        raw = batch.audio["hf2" if what == "same_bank" else "ba1"]["zero"]
    batch.audio["hf2"]["last"] = raw
    if what != "changed":
        # Keep even VAD and P12 consistent when duplicating the first wave.
        batch.trace["hf2"]["last"] = dict(batch.trace["hf2"]["zero"], pcm=digest(raw))
        batch.refs["hf2"]["last"] = (digest(raw), 12)
    with pytest.raises(Invalid, match="^ks828_pcm$"):
        check(batch)


def test_matching_trace_and_audio_cannot_replace_the_reference(batch):
    batch.refs["ba1"]["zero"] = ("0" * 64, 12)
    with pytest.raises(Invalid, match="^ks828_pcm$"):
        check(batch)


@pytest.mark.parametrize("p12", [0, 11, 15, 12.0, True])
def test_even_matching_p12_must_be_in_the_recorded_signal(batch, p12):
    pin, _ = batch.refs["hf2"]["zero"]
    batch.refs["hf2"]["zero"] = (pin, p12)
    batch.trace["hf2"]["zero"]["p12"] = p12
    with pytest.raises(Invalid, match="^ks828_p12$"):
        check(batch)


@pytest.mark.parametrize(
    "key,change,reason",
    [
        ("zero", {"extra": 1}, "fields"),
        ("zero", {"pcm": "a" * 64}, "pcm"),
        ("zero", {"p12": 13}, "p12"),
        ("zero", {"p12": 12.0}, "p12"),
        ("absent", {"p12": None}, "p12"),
        ("short", {"p12": 12}, "p12"),
        ("zero", {"vad": False}, "clock"),
        ("last", {"tick": 14.0}, "clock"),
        ("zero", {"vad": 1, "tick": 14}, "clock"),
        ("absent", {"vad": 2}, "clock"),
        ("short", {"vad": None}, "clock"),
        ("last", {"tick": None, "score": None, "features": None}, "clock"),
        ("short", {"tick": 15, "score": 1.5, "features": "a" * 64}, "clock"),
        ("absent", {"score": 0.0}, "absent"),
        ("short", {"features": "a" * 64}, "absent"),
        ("zero", {"score": None}, "score"),
        ("zero", {"score": True}, "score"),
        ("zero", {"score": 1}, "score"),
        ("zero", {"score": float("nan")}, "score"),
        ("zero", {"score": float("inf")}, "score"),
        ("last", {"features": None}, "features"),
        ("last", {"features": "A" * 64}, "features"),
        ("last", {"features": "a" * 63}, "features"),
        ("last", {"features": "z" * 64}, "features"),
        ("last", {"features": "a" * 64 + "\n"}, "features"),
    ],
)
def test_reject_tampering(batch, key, change, reason):
    batch.trace["hf2"][key].update(change)
    with pytest.raises(Invalid, match=f"^ks828_{reason}$"):
        check(batch)


def test_missing_null_field_is_a_protocol_error(batch):
    del batch.trace["wn4"]["absent"]["score"]
    with pytest.raises(Invalid, match="^ks828_fields$"):
        check(batch)
