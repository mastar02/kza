"""CP291-T. Exercise the synthetic CP289 handoff with no recognizer or assets."""

from functools import partial
from multiprocessing import get_start_method
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import silent_reader as stage
from test_silent_cost import _batch
import test_silent_reader as reader

scene = reader.scene


@pytest.mark.parametrize(
    "bad",
    ["dtype", "axis", "writable", "samples", "short", "long", "relative", "absent"],
)
def test_real_pcm_and_argument_guards_run_before_spawn(scene, monkeypatch, bad):
    (root, pcm, *args), _ = scene
    # Change only the last signal. Shape and dtype changes preserve even its
    # digest. The length probes get valid new digests to reach CP289's limit.
    key, x = pcm.popitem()
    reason = "wt102_pcm"
    if bad == "dtype":
        x = x.view("<i4")
    elif bad == "axis":
        x = x.reshape(2, -1)
    elif bad == "writable":
        x = x.copy()
    elif bad == "samples":
        x = x.copy()
        x[-1] = 0.5
        x.flags.writeable = False
    elif bad in ("short", "long"):
        x = np.zeros(5119 if bad == "short" else 64001, dtype="<f4")
        x.flags.writeable = False
        key = sha(x)
        reason = "cp289_pcm"
    else:
        reason = "cp289_args"
        if bad == "relative":
            root = Path("synthetic")
        else:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    pcm[key] = x

    def stop(*args):
        pytest.fail("invalid plan reached the worker")

    monkeypatch.setattr(stage, "_fresh", stop)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        stage.acquire(root, pcm, *args)


def test_changed_source_at_return_cannot_validate_against_frozen_bytes(
    scene, monkeypatch
):
    args, expected = scene
    key = next(iter(args[1]))
    snapshot = []

    def mutate(root, frozen, *rest):
        x = args[1][key].copy()
        x[0] = 0.5
        x.flags.writeable = False
        args[1][key] = x
        snapshot.append(sha(frozen[0][1]))
        return encode(expected)

    monkeypatch.setattr(stage, "_fresh", mutate)
    with pytest.raises(Invalid, match="^cp289_read$") as exc:
        stage.acquire(*args)
    assert snapshot == [key] and sha(args[1][key]) != key
    assert exc.value.__context__ is exc.value.__cause__ is None


@pytest.mark.parametrize(
    "platform,peak,expected_kib",
    [
        ("darwin", 4096, 4),
        ("darwin", 4097, 5),
        ("linux", 4096, 4096),
        ("linux", 4097, 4097),
    ],
)
@pytest.mark.parametrize("mutate", [False, True])
def test_base_load_and_worker_have_separate_clocks(
    scene, monkeypatch, mutate, platform, peak, expected_kib
):
    (root, pcm, *_), expected = scene
    calls = []
    model = object()
    ticks = iter([13, 413])

    def clock():
        calls.append("clock")
        return next(ticks)

    def load(path, compute, *, threads):
        calls.append((path, compute, threads))
        return model

    def read(engine, signals, order, width):
        assert engine is model and signals is pcm
        calls.append((order, width))
        if mutate:
            key = next(iter(signals))
            x = signals[key].copy()
            x[0] = 0.125
            x.flags.writeable = False
            signals[key] = x
        return expected["rows"]

    monkeypatch.setattr(stage.cpu.cpu, "open_model", load)
    monkeypatch.setattr(stage.encoder, "read", read)
    monkeypatch.setattr(stage, "time", NS(perf_counter_ns=clock))
    self_usage = object()

    def usage(who):
        calls.append(("usage", who))
        return NS(ru_maxrss=peak)

    monkeypatch.setattr(stage, "sys", NS(platform=platform))
    monkeypatch.setattr(stage, "resource", NS(RUSAGE_SELF=self_usage, getrusage=usage))
    args = root, pcm, "base", 500, "forward"
    if mutate:
        with pytest.raises(Invalid, match="^wt102_pcm$"):
            stage._measure(*args)
    else:
        assert stage._measure(*args) == dict(
            rows=expected["rows"],
            load_ns=400,
            rss_kib=expected_kib,
        )
    assert calls == [
        "clock",
        (root / "assets/models/whisper-v3-turbo", "int8_float32", 4),
        "clock",
        ("forward", 500),
        ("usage", self_usage),
    ]


_REAL_CHILD = stage._child


def _isolated(owner, mode, pipe, root, frozen, arm, width, order):
    # Never redirect the test runner's descriptors, even on an inline launch.
    if os.getpid() == owner:
        raise AssertionError("expected a separate process")
    # A fork also has a distinct PID but inherits the parent's partial.
    assert get_start_method() == "spawn" and stage._child is _REAL_CHILD
    if mode in ("aligned", "short", "long"):
        return _recheck(mode, pipe, root, frozen, arm, width, order)
    os.write(1, b"probe-out\n")
    os.write(2, b"probe-err\n")

    def measured(path, pcm, name, columns, direction):
        os.write(1, b"synthetic-hidden-out\n")
        os.write(2, b"synthetic-hidden-err\n")
        if mode == "malformed":
            return "unexpectedly reached measurement"
        if mode == "exception":
            raise RuntimeError("synthetic-hidden-error")
        if mode in ("limit", "oversize"):
            # encode adds two quotes and a terminal newline.
            return "x" * (1024 * 1024 - 3 + int(mode == "oversize"))
        expected, receipts = _batch()
        assert (path, name, columns, direction) == (root, "base", 800, "reverse")
        assert list(pcm) == list(expected)
        for k, x in pcm.items():
            assert x.dtype.str == "<f4" and x.shape == expected[k].shape
            assert not x.flags.writeable and x.tobytes() == expected[k].tobytes()
        return receipts[columns, direction]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage, "_measure", measured)
        _REAL_CHILD(pipe, root, frozen, arm, width, order)


@pytest.mark.parametrize(
    "mode", ["roundtrip", "limit", "oversize", "exception", "malformed"]
)
def test_real_spawn_redirects_both_descriptors_and_bounds_the_receipt(
    scene, monkeypatch, capfdbinary, mode
):
    (root, pcm, *_), _ = scene
    monkeypatch.setattr(stage, "_child", partial(_isolated, os.getpid(), mode))
    if mode == "roundtrip":
        assert (
            stage.acquire(root, pcm, "base", 800, "reverse")
            == _batch()[1][800, "reverse"]
        )
    else:
        frozen = tuple((k, x.tobytes()) for k, x in pcm.items())
        if mode == "malformed":
            frozen = ((frozen[0][0], b"bad"), *frozen[1:])
        args = root, frozen, "base", 800, "reverse"
        if mode == "limit":
            assert stage._fresh(*args) == encode("x" * (1024 * 1024 - 3))
        else:
            with pytest.raises(Invalid, match="^cp289_child$"):
                stage._fresh(*args)
    assert capfdbinary.readouterr() == (b"probe-out\n", b"probe-err\n")


def _recheck(mode, pipe, root, frozen, arm, width, order):
    # Keep the real _measure and _arguments. An empty receipt on its own
    # would not distinguish an argument rejection from a later engine error.
    arguments = stage._arguments
    observed = []

    def verify(*args):
        try:
            arguments(*args)
        except Invalid as error:
            observed.append(error.args)
            raise

    def stop(*args, **kwargs):
        observed.append("load")
        raise AssertionError("unexpected model load")

    # Duplicate the child's stdout only, before the worker redirects both
    # descriptors. The only possible acknowledgement is a fixed literal.
    with os.fdopen(os.dup(1), "wb") as ack, pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage, "_arguments", verify)
        patch.setattr(stage.cpu.cpu, "open_model", stop)
        _REAL_CHILD(pipe, root, frozen, arm, width, order)
        expected = "wt102_pcm" if mode == "aligned" else "cp289_pcm"
        if observed == [(expected,)]:
            ack.write(b"rejected before load\n")


@pytest.mark.parametrize("mode", ["aligned", "short", "long"])
def test_thawed_aligned_bytes_are_rechecked_in_spawn(
    scene, monkeypatch, capfdbinary, mode
):
    (root, pcm, *_), _ = scene
    frozen = tuple((k, x.tobytes()) for k, x in pcm.items())
    key, raw = frozen[-1]
    if mode == "aligned":
        # In range, well formed and still the original size. Only the
        # identity of the last sample is broken.
        raw = raw[:-4] + np.float32(0.5).tobytes()
        assert sha(raw) != key
    else:
        raw = bytes(4 * (5119 if mode == "short" else 64001))
        key = sha(raw)
    frozen = (*frozen[:-1], (key, raw))
    monkeypatch.setattr(stage, "_child", partial(_isolated, os.getpid(), mode))
    with pytest.raises(Invalid, match="^cp289_child$"):
        stage._fresh(root, frozen, "base", 800, "reverse")
    assert capfdbinary.readouterr() == (b"rejected before load\n", b"")
