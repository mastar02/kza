"""VD86-W. Only invented constant arrays and the sealed synthetic assignments."""

from collections import Counter
import io
import warnings
import wave
import weakref

import numpy as np
import pytest

from experiment import Invalid
import fresh_waves as lab
from hybrid_run import encode, sha

PROFILES = ("near", "far", "overlap", "music")
PARTNERS = (1, 0, 3, 2, 5, 4)


def raw(level, frames=2):
    return np.frombuffer(np.full(1920 * frames, level, "<f4").tobytes(), "<f4")


def bank(signals):
    return [(case, signals.get(i)) for i, case in enumerate(lab.matrix.cases())]


def test_matrix_major_with_all_partners_including_both_63s(monkeypatch):
    rows = bank({i: raw((i + 1) / 1024, 1) for i in range(384)})
    calls = []

    def attempt(seed, x, profile, background):
        calls.append((seed, x, profile, background))
        raise ValueError("vd54_saturation")

    monkeypatch.setattr(lab.mixer, "mix", attempt)
    for slot, (case, m, wav) in enumerate(lab.waves(rows)):
        i, j = divmod(slot, 4)
        partner = PARTNERS[i // 64] * 64 + 63
        other, signal = rows[partner]
        assert len(calls) == slot + 1
        seed, x, profile, background = calls[-1]
        assert case is rows[i][0] and x is rows[i][1]
        assert seed == case["seed"] and profile == m["profile"] == PROFILES[j]
        assert m["slot"] == slot and type(m["slot"]) is int
        assert case["split"] == other["split"] and case["voice"] != other["voice"]
        if j == 2:
            assert background is signal and background is not x
            assert m["background_id"] == other["id"]
            assert m["background_sha256"] == sha(signal.tobytes())
        else:
            assert background is m["background_id"] is m["background_sha256"] is None
        assert m["status"] == "vd54_saturation" and wav is None
        assert m["samples"] is m["sha256"] is m["pcm_sha256"] is None
        assert m["raw_sha256"] == sha(x.tobytes())
    assert len(calls) == 1536


def test_real_bytes_identity_cost_and_lifetime(monkeypatch):
    signals = {0: raw(0.125, 1), 63: raw(-0.25, 119), 127: raw(0.5, 2)}
    rows = bank(signals)
    before = encode([c for c, _ in rows]), [x.tobytes() for x in signals.values()]
    mixer, refs = lab.mixer.mix, []

    def watched(*args):
        samples, m = mixer(*args)
        refs.append(weakref.ref(samples))
        return samples, m

    monkeypatch.setattr(lab.mixer, "mix", watched)
    digests = []
    total = 0
    for case, m, data in lab.waves(rows):
        if data is None:
            assert m["status"] == "native_unavailable"
            continue
        assert len(refs) == len(digests) + 1 and refs[-1]() is None
        i, j = divmod(m["slot"], 4)
        x = signals[i]
        bg = signals[63 if i == 127 else 127] if j == 2 else None
        expected, info = mixer(case["seed"], x, PROFILES[j], bg)
        assert info.items() <= m.items()
        assert m["status"] == "ok" and type(data) is bytes
        assert sha(data) == m["sha256"] and len(data) == 44 + 2 * m["samples"]
        with wave.open(io.BytesIO(data), "rb") as stream:
            assert stream.getparams()[:5] == (1, 2, 16000, expected.size, "NONE")
            pcm = stream.readframes(expected.size)
        assert pcm == data[44:] == (expected * 32768).astype("<i2").tobytes()
        assert sha(pcm) == m["pcm_sha256"]
        assert m["onset"] == m["active_onset"] == 38400 + 320 * (case["seed"] % 4)
        assert m["end"] == m["active_end"] == m["onset"] + x.size * 2 // 3
        assert m["tail_shortened"] is (i == 63)
        if bg is not None:
            assert m["interference"]["raw_sha256"] == m["background_sha256"]
        total += len(data)
        digests.append(sha(encode(m)))
    assert len(digests) == 12
    assert total == 4 * (3 * 44 + 2 * 1280 * (97 + 187 + 99))
    assert [sha(encode(m)) for _, m, data in lab.waves(rows) if data] == digests
    assert before == (
        encode([c for c, _ in rows]),
        [x.tobytes() for x in signals.values()],
    )


def test_no_substitute_or_retry_when_partner_is_missing_or_too_weak():
    rows = bank({0: raw(0.5), 64: raw(0.25), 127: raw(0.0001)})
    results = {}
    counts = Counter()
    for _, m, data in lab.waves(rows):
        counts[m["status"]] += 1
        assert (m["status"] == "ok") == (data is not None)
        if data is None:
            assert m["samples"] is m["onset"] is m["end"] is None
            assert m["active_onset"] is m["active_end"] is None
            assert m["sha256"] is m["pcm_sha256"] is None
        if m["profile"] == "overlap":
            results[m["slot"] // 4] = m
    assert counts == dict(
        ok=6,
        native_unavailable=381 * 4,
        background_unavailable=2,
        vd54_no_activity=3,
        vd86_background_no_activity=1,
    )
    assert results[0]["status"] == "vd86_background_no_activity"
    assert results[0]["background_sha256"] == sha(rows[127][1].tobytes())
    assert results[63]["status"] == "native_unavailable"
    assert results[63]["raw_sha256"] is None
    assert results[64]["status"] == results[127]["status"] == "background_unavailable"
    assert results[64]["background_id"] == rows[63][0]["id"]
    assert results[64]["background_sha256"] is None
    assert results[383]["status"] == "native_unavailable"


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "extra",
        "swap",
        "duplicate",
        "bool",
        "text",
        "tuple",
        "list",
        "seal",
        "profiles",
    ],
)
def test_grid_rejected_before_the_first_mix(change, monkeypatch):
    rows = bank({0: raw(0.1)})
    if change == "missing":
        rows.pop()
    elif change == "extra":
        rows.append(rows[-1])
    elif change == "swap":
        rows[-2], rows[-1] = rows[-1], rows[-2]
    elif change == "duplicate":
        rows[-1] = rows[-2]
    elif change == "bool":
        rows[-1][0]["request"] = 0
    elif change == "text":
        rows[-1][0]["text"] += "."
    elif change == "tuple":
        rows = tuple(rows)
    elif change == "list":
        rows[-1] = list(rows[-1])
    elif change == "seal":
        monkeypatch.setattr(lab.synthesis, "MATRIX", "0" * 64)
    else:
        monkeypatch.setattr(lab.mixer, "PROFILES", PROFILES[::-1])
    monkeypatch.setattr(lab.mixer, "mix", lambda *_: pytest.fail("early mix"))
    with pytest.raises(Invalid):
        next(lab.waves(rows))


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        False,
        np.zeros((1, 1920), "<f4"),
        np.zeros(1920, "<f8"),
        np.zeros(1920, ">f4"),
        np.zeros(0, "<f4"),
        np.zeros(1919, "<f4"),
        raw(0.1, 120),
        raw(np.nan),
        raw(np.inf),
    ],
    ids=[
        "bytes",
        "false",
        "rank",
        "f64",
        "endian",
        "empty",
        "partial",
        "too_long",
        "nan",
        "inf",
    ],
)
def test_bad_native_at_end_fails_before_first_result(bad):
    with pytest.raises(Invalid, match="vd86w_native"):
        next(lab.waves(bank({0: raw(0.1), 383: bad})))


def test_identical_other_signal_is_a_contract_error():
    outputs = lab.waves(bank({0: raw(0.1), 127: raw(0.1)}))
    assert next(outputs)[1]["status"] == next(outputs)[1]["status"] == "ok"
    with pytest.raises(Invalid, match="vd86w_unexpected_mix"):
        next(outputs)


@pytest.mark.parametrize("code", lab.mixer.MIX_FAILURES)
def test_closed_acoustic_skips_only(code, monkeypatch):
    def fail(*args):
        raise ValueError(code)

    outputs = lab.waves(bank({0: raw(0.1), 127: raw(-0.1)}))
    next(outputs)
    next(outputs)
    monkeypatch.setattr(lab.mixer, "mix", fail)
    _, m, wav = next(outputs)
    assert m["slot"] == 2 and m["status"] == code and wav is None


@pytest.mark.parametrize(
    "change",
    [
        "profile",
        "samples",
        "raw_sha256",
        "pcm_sha256",
        "onset",
        "active_end",
        "f64",
        "off_grid",
        "background",
    ],
)
def test_broken_mix_is_never_delivered(change, monkeypatch):
    mixer = lab.mixer.mix

    def corrupt(*args):
        samples, info = mixer(*args)
        if change == "f64":
            samples = samples.astype(np.float64)
        elif change == "off_grid":
            samples[0] += np.float32(0.25 / 32768)
        elif change == "background":
            info["interference"]["raw_sha256"] = info["raw_sha256"]
        else:
            info[change] = False
        return samples, info

    outputs = lab.waves(bank({0: raw(0.1), 127: raw(-0.1)}))
    next(outputs)
    next(outputs)
    monkeypatch.setattr(lab.mixer, "mix", corrupt)
    with pytest.raises(Invalid):
        next(outputs)


@pytest.mark.parametrize("index", [0, 4, 24, 28, 32, 40, 44, -1])
def test_unreadable_or_wrong_wave_is_never_delivered(index, monkeypatch):
    original = lab.to_wave

    def corrupt(pcm):
        data = bytearray(original(pcm))
        data[index] ^= 1
        return bytes(data)

    monkeypatch.setattr(lab, "to_wave", corrupt)
    with pytest.raises(Invalid, match="vd86w_wav"):
        next(lab.waves(bank({0: raw(0.1)})))


@pytest.mark.parametrize(
    "change", ["seed", "label_type", "raw", "other_id", "other_raw"]
)
def test_mutation_while_streaming_does_not_change_the_next_playback(change):
    rows = bank({0: raw(0.1).copy(), 127: raw(-0.1).copy()})
    outputs = lab.waves(rows)
    case, _, _ = next(outputs)
    next(outputs)
    if change == "seed":
        case["seed"] += 1
    elif change == "label_type":
        case["request"] = 1
    elif change == "raw":
        rows[0][1].fill(0)
    elif change == "other_id":
        rows[127][0]["id"] = rows[63][0]["id"]
    else:
        rows[127][1].fill(0)
    with pytest.raises(Invalid):
        next(outputs)


@pytest.mark.parametrize("at", [0, 127], ids=["primary", "background"])
@pytest.mark.parametrize("owned", [False, True], ids=["bytes", "writable"])
@pytest.mark.parametrize("change", ["dtype", "shape", "strides", "silent_view"])
def test_recheck_layout_before_mix_even_with_immutable_storage(at, owned, change):
    # A zero stride can leave every value unchanged or turn activity into silence.
    data = raw(0.25).copy()
    if change == "silent_view":
        data[0] = 0
    signal = data if owned else np.frombuffer(data.tobytes(), "<f4")
    outputs = lab.waves(bank({0: raw(0.1), 127: raw(-0.1), at: signal}))
    next(outputs)
    next(outputs)
    # Deliberately change the original ndarray instead of building a new view.
    with warnings.catch_warnings(action="ignore", category=DeprecationWarning):
        if change == "dtype":
            signal.dtype = np.int32
        elif change == "shape":
            signal.shape = (2, 1920)
        else:
            signal.strides = (0,)
    with pytest.raises(Invalid, match="vd86w_changed"):
        next(outputs)


@pytest.mark.parametrize("at", [0, 127], ids=["primary", "background"])
def test_read_only_view_still_detects_overwritten_native_bytes(at):
    storage = bytearray(raw(0.25).tobytes())
    signal = np.frombuffer(storage, "<f4")
    signal.setflags(write=False)
    outputs = lab.waves(bank({0: raw(0.1), 127: raw(-0.1), at: signal}))
    next(outputs)
    next(outputs)
    storage[:] = bytes(len(storage))
    with pytest.raises(Invalid, match="vd86w_changed"):
        next(outputs)


def test_unchanged_strided_views_produce_identical_playbacks():
    grid = {0: raw(0.1), 127: raw(-0.1)}
    strided = {i: np.repeat(x, 2)[::2] for i, x in grid.items()}
    assert all(not x.flags.c_contiguous for x in strided.values())
    for direct, view in zip(
        lab.waves(bank(grid)), lab.waves(bank(strided)), strict=True
    ):
        assert direct == view
