"""VK659. Exercise the streaming contract without Vosk, models or a corpus."""

import json

import numpy as np
import pytest

from experiment import Invalid
import vosk_prefix as vk

FRAME = 1280


def _pcm(frames):
    return np.frombuffer(bytes(4 * FRAME * frames), "<f4")


def _part(words):
    return False, json.dumps({"partial": words})


def _end(words):
    return True, json.dumps({"text": words})


class _Decoder:
    """One scripted observation per accepted frame, with a trace of all reads."""

    def __init__(self, steps):
        self.steps = steps
        self.frames = []
        self.reads = []

    def AcceptWaveform(self, data):
        self.frames.append(data)
        return self.steps[len(self.frames) - 1][0]

    def PartialResult(self):
        self.reads.append(("partial", len(self.frames)))
        return self.steps[len(self.frames) - 1][1]

    def Result(self):
        self.reads.append(("text", len(self.frames)))
        return self.steps[len(self.frames) - 1][1]

    def FinalResult(self):
        pytest.fail("a forced transcript is not a streaming observation")


def _check(mode, steps, tick, *, spare=0):
    # An unused suffix could trigger a later alert if a stop were missed.
    decoder = _Decoder([*steps, *([_part("ne exa")] * spare)])
    got = vk.Observer(lambda: decoder, mode)(_pcm(len(decoder.steps)))
    assert got == tick and type(got) is type(tick)
    assert len(decoder.frames) == len(steps)
    assert decoder.reads == [
        ("text" if final else "partial", i) for i, (final, _) in enumerate(steps, 1)
    ]


@pytest.mark.parametrize("prefix", ["ne exa", "n exa", "anexa", "mexa"])
@pytest.mark.parametrize("mode", ["strict", "broad"])
def test_two_same_prefixes_allow_updated_suffix_and_stop_at_second(mode, prefix):
    tick = 2 if mode == "broad" or prefix in ("ne exa", "n exa") else None
    steps = [_part(prefix), _part(prefix + " apaga la luz")]
    _check(mode, steps, tick, spare=2 if tick else 0)


@pytest.mark.parametrize(
    "words",
    [
        "ne",
        "n",
        "exa",
        "nexo",
        "mensaje anexo esta nena",
        "mesa neta",
        "[unk] ne exa",
        "alexa n exa",
        "no mexa",
        "en esa anexa",
        "prende apaga enciende pone luz luces escritorio cocina living amarilla "
        "hora el la de del cómo qué es no está aire escena por ciento",
    ],
)
def test_only_whole_initial_sequences_count_even_in_broad_mode(words):
    _check("broad", [_part(words), _part(words)], None)


@pytest.mark.parametrize(
    "interrupt",
    [_part(""), _end(""), _part("[unk]"), _part("ne"), _part("n exa"), _part("mexa")],
)
def test_empty_or_changed_prefix_breaks_consecutiveness(interrupt):
    step = _part("ne exa")
    _check("broad", [step, interrupt, step, step], 4)


def test_broad_aliases_do_not_confirm_each_other():
    _check("broad", [_part("anexa"), _part("mexa"), _part("mexa [unk]")], 3)


@pytest.mark.parametrize(
    "steps,tick",
    [
        ([_end("ne exa")], None),
        ([_part("ne exa"), _end("n exa")], None),
        ([_end("[unk]")], None),
        ([_end("alexa ne exa")], None),
        ([_part("ne exa"), _end("ne exa apaga")], 2),
        ([(0, '{"partial":"n exa"}'), (1, '{"text":"n exa"}')], 2),
    ],
)
def test_first_nonempty_final_is_evaluated_then_stops(steps, tick):
    _check("strict", steps, tick, spare=2)


def test_full_signed_range_reaches_decoder_in_exact_little_endian_frames():
    # All S16 codes plus a small suffix to complete the last 80 ms frame.
    codes = np.arange(-32768, 32768, dtype="<i2")
    raw = codes.tobytes() + bytes(2 * (-len(codes) % FRAME))
    floats = np.frombuffer(raw, "<i2").astype("<f4") / np.float32(32768)
    pcm = np.frombuffer(floats.tobytes(), "<f4")
    decoder = _Decoder([_part("")] * (len(pcm) // FRAME))
    assert vk.Observer(lambda: decoder, "strict")(pcm) is None
    assert all(type(piece) is bytes for piece in decoder.frames)
    assert decoder.frames == [
        raw[i : i + 2 * FRAME] for i in range(0, len(raw), 2 * FRAME)
    ]
    assert pcm.tobytes() == floats.tobytes() and not pcm.flags.writeable


def test_no_forced_read_or_prefix_state_carried_between_waves():
    step = _part("ne exa")
    instances = [_Decoder([step]), _Decoder([step]), _Decoder([step, step])]
    observe = vk.Observer(iter(instances).__next__, "strict")
    assert [observe(_pcm(length)) for length in (1, 1, 2)] == [None, None, 2]
    assert [len(d.frames) for d in instances] == [1, 1, 2]
    assert [len(d.reads) for d in instances] == [1, 1, 2]


@pytest.mark.parametrize("mode", ["", "open", "Strict", None, 1, True])
def test_mode_is_closed(mode):
    with pytest.raises(Invalid):
        vk.Observer(lambda: _Decoder([_part("")]), mode)(_pcm(1))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        b"",
        _pcm(0),
        _pcm(1)[:-1],
        _pcm(2)[::2],
        _pcm(1).reshape((1, FRAME)),
        _pcm(1).copy(),
        np.frombuffer(bytes(8 * FRAME), "<f8"),
        np.frombuffer(bytes(4 * FRAME), ">f4"),
    ],
    ids=[
        "none",
        "bytes",
        "empty",
        "short",
        "stride",
        "matrix",
        "writable",
        "f64",
        "be",
    ],
)
def test_requires_an_immutable_contiguous_mono_wave(bad):
    with pytest.raises(Invalid):
        vk.Observer(lambda: _Decoder([_part("")] * 2), "strict")(bad)


@pytest.mark.parametrize("frames", [1, 3], ids=["current", "after-alert"])
@pytest.mark.parametrize(
    "bad",
    [
        np.nan,
        np.inf,
        -np.inf,
        -0.0,
        -32769 / 32768,
        1.0,
        0.5 / 32768,
        np.finfo(np.float32).max,
        -np.finfo(np.float32).max,
    ],
)
def test_entire_wave_must_round_trip_even_after_an_early_match(frames, bad):
    data = _pcm(frames).copy()
    data[-1] = bad
    pcm = np.frombuffer(data.tobytes(), "<f4")
    decoder = _Decoder([_part("ne exa")] * frames)
    with pytest.raises(Invalid):
        vk.Observer(lambda: decoder, "strict")(pcm)
    assert len(decoder.frames) <= min(2, frames - 1)


def test_malformed_tail_after_a_final_must_fail_without_decoding_the_tail():
    data = _pcm(2).copy()
    data[-1] = -0.0
    decoder = _Decoder([_end("alexa"), _part("ne exa")])
    with pytest.raises(Invalid):
        vk.Observer(lambda: decoder, "strict")(np.frombuffer(data.tobytes(), "<f4"))
    assert len(decoder.frames) <= 1


@pytest.mark.parametrize("flag", [-1, 2, 0.0, 1.0, "0", None, np.int64(1)])
def test_accept_waveform_requires_boolean_or_exact_01_integer(flag):
    decoder = _Decoder([(flag, _end("")[1] if flag else _part("")[1])])
    with pytest.raises(Invalid):
        vk.Observer(lambda: decoder, "strict")(_pcm(1))


@pytest.mark.parametrize(
    "bad",
    [
        (False, b'{"partial":"ne exa"}'),
        (True, {"text": "ne exa"}),
        (False, "{"),
        (True, "[]"),
        (False, "null"),
        (True, "{}"),
        (False, '{"text":"ne exa"}'),
        (True, '{"partial":"ne exa"}'),
        (True, '{"text":"ne exa","extra":0}'),
        (False, '{"partial":"ne exa","text":"ne exa"}'),
        (False, '{"partial":"","partial":"ne exa"}'),
        (True, '{"text":"ne exa","text":""}'),
        _part(None),
        _end(0),
        _part(["ne", "exa"]),
        _part("nexa"),
        _end("[rival] ne exa"),
        _part("ne exa forbidden_token"),
    ],
)
def test_malformed_or_out_of_grammar_reply_is_not_a_hit_or_miss(bad):
    decoder = _Decoder([_part("ne exa"), bad])
    with pytest.raises(Invalid) as error:
        vk.Observer(lambda: decoder, "broad")(_pcm(2))
    assert "forbidden_token" not in str(error.value)
