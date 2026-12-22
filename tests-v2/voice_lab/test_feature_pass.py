"""CP223. In-memory features and inert decoders, without models or devices."""

from asyncio import CancelledError
import gc
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from experiment import Invalid
import feature_pass as lab
import resume_cpu


class View:
    pass


def _pcm(n=1280):
    return np.frombuffer(bytes(4 * n), dtype="<f4")


def _mel():
    return np.zeros((128, 3000), dtype="<f4")


def _pair():
    def forbidden(_):
        pytest.fail("candidate encoder ran")

    return NS(side=0, encode=lambda _: View()), NS(side=1, encode=forbidden)


def _same(output):
    return output


def _read(model, _pcm):
    model.encode(_mel())
    return {"text": ""}


def _closed(error):
    assert error.args == ("cp223_pass",)
    assert error.__cause__ is error.__context__ is None
    trace = error.__traceback__
    while trace:
        frame = trace.tb_frame
        if frame.f_globals is vars(lab):
            assert frame.f_code in (lab.run.__code__, lab._Once.__call__.__code__)
            assert not frame.f_locals.keys() or set(frame.f_locals) <= {"self"}
        trace = trace.tb_next


@pytest.mark.parametrize("move", [False, True])
def test_two_exhausted_real_slot_calls_one_encode_and_one_transfer(monkeypatch, move):
    slot = resume_cpu.factor._worker()
    events = []
    pcm = _pcm(112000)
    original, moved = View(), View()

    class Decoder:
        def __init__(self, side):
            self.model = NS(device="cpu", side=side)

        def transcribe(self, audio, *, without_timestamps=False, **kwargs):
            side = self.model.side
            assert self is not models[side] and self.model is models[side].model
            assert audio is pcm and not without_timestamps and not kwargs["vad_filter"]

            def segments():
                events.append(("lazy", side))
                # Same bytes in the logical matrix, different strides and padding.
                features = np.zeros((128, 3000 + side), dtype="<f4")[:, :3000]
                features[-1, -1] = 0.5
                result = self.encode(features)
                assert result is (moved if move and side else original)
                yield NS(
                    text=(" uno ", " dos ")[side],
                    avg_logprob=-0.25,
                    compression_ratio=1.5,
                    no_speech_prob=0.125,
                )
                events.append(("exhausted", side))

            return segments(), NS(
                language="es", transcription_options=NS(without_timestamps=False)
            )

        def encode(self, features):
            assert self.model.side == 0 and features[-1, -1] == 0.5
            events.append("encode")
            return original

    def transfer(output):
        assert output is original and move
        events.append("transfer")
        return moved

    def read(wrapper, x):
        assert x is pcm
        return resume_cpu._decoder(wrapper, slot)(x)

    models = Decoder(0), Decoder(1)
    ticks = iter((100, 110, 140, 180, 190, 210))
    monkeypatch.setattr(lab, "time", NS(perf_counter_ns=ticks.__next__))
    left, right, stats = lab.run(
        *models, read, pcm, transfer=transfer if move else _same
    )
    assert [left["text"], right["text"]] == ["uno", "dos"]
    assert left["avg_logprob"] == right["avg_logprob"] == -0.25
    assert events == [
        ("lazy", 0),
        "encode",
        ("exhausted", 0),
        ("lazy", 1),
        *(["transfer"] if move else []),
        ("exhausted", 1),
    ]
    assert stats == dict(encode_ns=30, transfer_ns=10, pair_ns=110)
    assert all(set(vars(model)) == {"model"} for model in models)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "bad", ["omit", "twice", "retry", "no_arg", "extra", "binding", "none"]
)
def test_each_attempt_counts_even_if_reader_catches_failure(side, bad):
    models = _pair()
    calls = []

    def operation(_):
        calls.append(side)
        if bad == "retry":
            raise RuntimeError("synthetic-sentinel")
        return None if bad == "none" else View()

    if not side:
        models[0].encode = operation

    def read(model, x):
        if model.side != side:
            return _read(model, x)
        mel = _mel()
        if bad == "binding":
            # A malformed keyword must count even before argument binding.
            with pytest.raises((Invalid, TypeError)):
                model.encode(self=mel)
        attempts = {
            "binding": [(mel,)],
            "omit": [],
            "twice": [(mel,), (mel,)],
            "retry": [(mel,), (mel,)],
            "no_arg": [(), (mel,)],
            "extra": [(mel, mel), (mel,)],
            "none": [(mel,)],
        }
        for args in attempts[bad]:
            try:
                model.encode(*args)
            except Invalid as error:
                _closed(error)
        return {"text": ""}

    with pytest.raises(Invalid) as exc:
        lab.run(*models, read, _pcm(), transfer=operation if side else _same)
    _closed(exc.value)
    assert len(calls) == int(bad in ("twice", "retry", "none"))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("bad", ["shape", "dtype", "meta", "nan", "inf", "bytes"])
def test_exact_finite_mel_required_on_both_sides(side, bad):
    def read(model, _):
        mel = _mel()
        if model.side == side:
            if bad == "shape":
                mel = mel.reshape(3000, 128)
            if bad == "dtype":
                mel = mel.astype("<f8")
            if bad == "meta":
                mel.dtype = np.dtype("<f4", metadata={"x": 1})
            if bad in ("nan", "inf"):
                mel[-1, -1] = float(bad)
            if bad == "bytes":
                mel = mel.tobytes()
        model.encode(mel)
        return {"text": ""}

    with pytest.raises(Invalid) as exc:
        lab.run(*_pair(), read, _pcm(), transfer=_same)
    _closed(exc.value)


@pytest.mark.parametrize("value", [-0.0, 0.5])
def test_last_byte_difference_before_transfer_never_borrows_output(value):
    transfers = []

    def read(model, _):
        mel = _mel()
        if model.side:
            mel[-1, -1] = value
        model.encode(mel)
        return {"text": ""}

    with pytest.raises(Invalid):
        lab.run(*_pair(), read, _pcm(), transfer=transfers.append)
    assert not transfers


@pytest.mark.parametrize(
    "bad", ["encode", "transfer", "after_first", "after_second", "pcm", "dtype"]
)
def test_reused_buffer_must_match_the_original_bytes_until_both_reads_finish(bad):
    models = _pair()
    shared = _mel()
    data = bytearray(1280 * 4)
    pcm = np.frombuffer(data, dtype="<f4")
    pcm.flags.writeable = False

    def alter(_):
        shared[0, 0] = -0.0
        return View()

    if bad == "encode":
        models[0].encode = alter

    def read(model, x):
        model.encode(shared)
        if (bad == "after_first" and not model.side) or (
            bad == "after_second" and model.side
        ):
            alter(shared)
        if bad == "pcm":
            data[-1] = 1
        if bad == "dtype":
            x.dtype = np.int32
        return {"text": ""}

    with pytest.raises(Invalid):
        lab.run(*models, read, pcm, transfer=alter if bad == "transfer" else _same)


@pytest.mark.parametrize("bad", ["early", "late", "swap", "replace"])
def test_reject_out_of_order_or_replaced_hooks(monkeypatch, bad):
    models = _pair()
    copies = [lab.copy.copy(model) for model in models]
    monkeypatch.setattr(lab, "copy", NS(copy=lambda m: copies[m.side]))

    def read(model, pcm):
        other = copies[1 - model.side]
        if (bad == "early" and not model.side) or (bad == "late" and model.side):
            with pytest.raises(Invalid):
                other.encode(_mel())
        if bad == "swap":
            model.encode, other.encode = other.encode, model.encode
        row = _read(model, pcm)
        if bad == "replace":
            model.encode = _same
        return row

    with pytest.raises(Invalid):
        lab.run(*models, read, _pcm(), transfer=_same)


@pytest.mark.parametrize("fail", [False, True])
def test_escaped_wrappers_cannot_replay_or_keep_features_or_failed_frames(fail):
    escaped, callbacks, refs = [], [], []

    def track(value):
        refs.append(weakref.ref(value))
        return value

    def read(model, x):
        escaped.append(model)
        callbacks.append(model.encode.operation)
        # A reader can stash transient attributes on its working wrapper.
        model.cached_pcm = track(x)
        model.cached_mel = track(_mel())
        model.cached_output = track(model.encode(model.cached_mel))
        if model.side and fail:
            model.encode = _same
            raise Invalid("synthetic-sentinel")
        return {"text": ""}

    models = _pair()
    for _ in range(2):
        if fail:
            with pytest.raises(Invalid) as exc:
                lab.run(*models, read, _pcm(), transfer=lambda _: View())
            _closed(exc.value)
        else:
            lab.run(*models, read, _pcm(), transfer=lambda _: View())
        gc.collect()
        assert all(ref() is None for ref in refs)
        for callback in callbacks:
            with pytest.raises(Invalid, match="^cp223_pass$"):
                callback(_mel())
        for model in escaped:
            with pytest.raises(Invalid) as late:
                model.encode(_mel())
            _closed(late.value)
    assert len(escaped) == 4 and len(refs) == 12


@pytest.mark.parametrize("alias", ["self", "other", "both", "attributes"])
def test_bad_copies_do_not_mutate_originals(monkeypatch, alias):
    class Wrapper:
        def encode(self, mel):
            return View()

    primary, other = Wrapper(), Wrapper()
    clone = Wrapper()
    if alias == "attributes":
        clone.__dict__ = primary.__dict__
    first = {"self": primary, "other": other}.get(alias, clone)
    copies = iter((first, clone if alias == "both" else Wrapper()))
    monkeypatch.setattr(lab, "copy", NS(copy=lambda _: next(copies)))
    with pytest.raises(Invalid):
        lab.run(primary, other, _read, _pcm(), transfer=_same)
    assert not vars(primary) and not vars(other)


@pytest.mark.parametrize("bad", [None, [], {"score": float("nan")}, {"buffer": _pcm()}])
def test_reject_non_scalar_reader_results(bad):
    def read(model, pcm):
        _read(model, pcm)
        return bad

    with pytest.raises(Invalid):
        lab.run(*_pair(), read, _pcm(), transfer=_same)


@pytest.mark.parametrize("ticks", [(0,) * 6, (0, 3, 2, 4, 5, 6), (0, 2, 3, 2, 4, 8)])
def test_nested_wall_clock_including_zero_ticks(monkeypatch, ticks):
    monkeypatch.setattr(lab, "time", NS(perf_counter_ns=iter(ticks).__next__))
    if any(ticks):
        with pytest.raises(Invalid):
            lab.run(*_pair(), _read, _pcm(), transfer=_same)
    else:
        *_, stats = lab.run(*_pair(), _read, _pcm(), transfer=_same)
        assert stats == dict(encode_ns=0, transfer_ns=0, pair_ns=0)


@pytest.mark.parametrize("bad", ["empty", "large", "dtype", "writable", "outside"])
def test_bad_pcm_fails_before_first_read(bad):
    x = {
        "empty": _pcm(0),
        "large": _pcm(112001),
        "dtype": _pcm().view("<i4"),
        "writable": _pcm().copy(),
        "outside": np.frombuffer(np.float32(1.01).tobytes(), dtype="<f4"),
    }[bad]
    with pytest.raises(Invalid):
        lab.run(*_pair(), pytest.fail, x, transfer=_same)


@pytest.mark.parametrize("stop", [CancelledError, KeyboardInterrupt, GeneratorExit])
def test_interrupts_stay_interrupts_without_untrusted_context(stop):
    def transfer(_):
        raise stop("synthetic-sentinel")

    try:
        raise ValueError("synthetic-sentinel")
    except ValueError:
        with pytest.raises(stop) as exc:
            lab.run(*_pair(), _read, _pcm(), transfer=transfer)
    assert not exc.value.args and exc.value.__context__ is exc.value.__cause__ is None
