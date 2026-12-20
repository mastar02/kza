"""RW18: compare the worker against a full reference and a synthetic zero-prefix oracle."""

from dataclasses import dataclass, replace
from typing import Any
from zlib import crc32

import numpy as np
import pytest

from nexa_ml import wake_replay as wr


@dataclass
class _Tensor:
    """Stateless double sensitive to the entire window, including the history of ones."""

    shape: tuple[int, ...]
    calls: int = 0

    def run(self, outputs, inputs):
        self.calls += 1
        (x,) = inputs.values()
        value = (crc32(x) & 0xFFFFFF) / (1 << 24)
        values = np.arange(np.prod(self.shape), dtype=np.float32).reshape(self.shape)
        return [values + np.float32(value)]


@dataclass
class _Prefix:
    """Test one view only. Never match or save any window from the clip or its tail."""

    session: Any
    lead: int
    first: int
    reuse: bool
    frames: int = 0
    calls: int = 0
    seed: np.ndarray | None = None
    value: np.ndarray | None = None

    def run(self, outputs, inputs):
        self.frames += 1
        (x,) = inputs.values()
        if self.first < self.frames <= self.lead:
            # Prove the candidate's precondition even on the full reference path.
            assert self.seed is not None and self.value is not None
            np.testing.assert_array_equal(x.view(np.uint32), self.seed.view(np.uint32))
            if self.reuse:
                return [self.value.copy()]
        self.calls += 1
        (result,) = self.session.run(outputs, inputs)
        if self.frames == self.first:
            if self.first == 1:
                assert not x.view(np.uint32).any()
            self.seed = x.copy()
            self.value = result.copy()
        return [result]

    def clear(self):
        for array in (self.seed, self.value):
            if array is not None:
                array.fill(0)


def _score(lane, pcm, rate, stop):
    with lane._features(pcm, stop, rate) as features:
        peaks = [lane.primary.peak(features, stop, lead=3 * rate)]
        if rate == 10:
            peaks.append(lane.probe.peak(features, stop))
        vectors = features.copy()
    assert not features.any()
    return vectors, peaks, (lane.mel.calls, lane.embedding.calls)


def _measure(models, pcm, rate, *, reuse, stop=lambda: False):
    """Keep the independent oracle on the full path even when testing qualified exports."""
    lead = 3 * rate
    mel = _Prefix(models.mel, lead, 1, reuse)
    # The first nine updates still contain rows from the 76-row history of ones.
    embedding = _Prefix(models.embedding, lead, 10, reuse)
    lane = replace(models, mel=mel, embedding=embedding, _reuse_warmup=False)
    try:
        return _score(lane, pcm, rate, stop)
    finally:
        mel.clear()
        embedding.clear()


def _models():
    return wr._Models(
        _Tensor((1, 1, 8, 32)),
        _Tensor((1, 1, 1, 96)),
        wr._Head(_Tensor((1, 1)), "primary", 16),
        wr._Head(_Tensor((1, 1)), "probe", 12),
    )


@pytest.mark.parametrize(("rate", "saved"), [(10, 49), (11, 55), (12, 61)])
@pytest.mark.parametrize("samples", [1, 1280, 1281, 5120, 12800, 12801, 32000, 112000, 192000])
def test_rw18_silent_prefix_preserves_every_vector_peak_and_first_frame(rate, saved, samples):
    models = _models()
    pcm = np.random.default_rng(samples).uniform(-1, 1, samples).astype(np.float32)
    original = pcm.copy()
    full, expected, before = _measure(models, pcm, rate, reuse=False)
    reduced, actual, after = _measure(models, pcm, rate, reuse=True)
    integrated, peaks, calls = _score(replace(_models(), _reuse_warmup=True), pcm, rate, lambda: False)
    np.testing.assert_array_equal(integrated.view(np.uint32), full.view(np.uint32))
    assert peaks == expected and calls == after
    np.testing.assert_array_equal(reduced.view(np.uint32), full.view(np.uint32))
    np.testing.assert_array_equal(pcm, original)
    assert actual == expected
    count = (40 + (samples + 1279) // 1280) * rate // 10
    assert before == (count, count)
    assert after == (count - 3 * rate + 1, count - 3 * rate + 10)
    assert sum(before) - sum(after) == saved


@pytest.mark.parametrize("rate", [10, 11, 12])
def test_rw18_silent_clip_still_scores_every_frame_and_keeps_first_tie(rate):
    pcm = np.zeros(32000, np.float32)
    full, expected, before = _measure(_models(), pcm, rate, reuse=False)
    reduced, actual, after = _measure(_models(), pcm, rate, reuse=True)
    integrated, peaks, calls = _score(replace(_models(), _reuse_warmup=True), pcm, rate, lambda: False)
    np.testing.assert_array_equal(integrated.view(np.uint32), full.view(np.uint32))
    assert peaks == expected and calls == after
    np.testing.assert_array_equal(reduced.view(np.uint32), full.view(np.uint32))
    assert actual == expected and all(frame == 1 for score, frame in actual)
    assert before[0] - after[0] == 3 * rate - 1
    assert before[1] - after[1] == 3 * rate - 10


def test_rw18_cancellation_during_reused_padding_wipes_scratch(monkeypatch):
    arrays = []
    clear = _Prefix.clear
    checks = 0

    def inspect(self):
        arrays.extend((self.seed, self.value))
        clear(self)

    def stop():
        nonlocal checks
        checks += 1
        return checks == 37  # During the silent prefix, after both seeds and before the first scored frame.

    monkeypatch.setattr(_Prefix, "clear", inspect)
    with pytest.raises(wr._Stopped):
        _measure(_models(), np.ones(1280, np.float32), 10, reuse=True, stop=stop)
    assert checks == 37 and len(arrays) == 4
    assert all(not array.any() for array in arrays)


def test_rw18_stateful_embedding_would_break_parity():
    class Stateful:
        calls = 0

        def run(self, outputs, inputs):
            self.calls += 1
            return [np.full(96, self.calls, np.float32)]

    pcm = np.zeros(1280, np.float32)
    full, _, _ = _measure(replace(_models(), embedding=Stateful()), pcm, 10, reuse=False)
    reduced, _, _ = _measure(replace(_models(), embedding=Stateful()), pcm, 10, reuse=True)
    lane = replace(_models(), embedding=Stateful())
    assert not lane._reuse_warmup
    with lane._features(pcm, lambda: False, 10) as vectors:
        np.testing.assert_array_equal(vectors, full)
    np.testing.assert_array_equal(full[:10], reduced[:10])
    assert not np.array_equal(full[10:], reduced[10:])


@pytest.mark.parametrize(
    ("abort_at", "expected"),
    [(3, (1, 0)), (4, (1, 1)), (21, (1, 9)), (22, (1, 10)), (37, (1, 10)), (62, (1, 10)), (63, (2, 10))],
)
def test_rw18_integrated_stop_keeps_both_checks_and_erases_native_buffers(monkeypatch, abort_at, expected):
    lane = replace(_models(), _reuse_warmup=True)
    arrays = []
    checks = 0
    run = _Tensor.run

    def observe(self, outputs, inputs):
        values = run(self, outputs, inputs)
        arrays.extend((*inputs.values(), *values))
        return values

    def stop():
        nonlocal checks
        checks += 1
        return checks == abort_at

    monkeypatch.setattr(_Tensor, "run", observe)
    with pytest.raises(wr._Stopped), lane._features(np.ones(1280, np.float32), stop, 10):
        pytest.fail("cancellation must stop before the first scored frame")
    assert checks == abort_at and (lane.mel.calls, lane.embedding.calls) == expected
    assert arrays and all(not array.any() for array in arrays)


def test_rw18_each_replay_starts_fresh_even_for_an_identical_silent_clip():
    full = wr.WakeReplay("unused")
    full._models = _models()
    fast = wr.WakeReplay("unused")
    fast._models = replace(_models(), _reuse_warmup=True)
    silent = np.zeros(32000, np.float32)
    ramp = np.linspace(-1, 1, 32000, dtype=np.float32)
    for n, pcm in enumerate((silent, ramp, silent), 1):
        expected = full.evaluate_with_rates(pcm)
        assert all(value is not None for value in expected)
        assert fast.evaluate_with_rates(pcm) == expected
        # 65, 71 and 78 frames. All 115 primary and 35 probe windows must still run.
        assert full._models.mel.calls == full._models.embedding.calls == 214 * n
        assert fast._models.mel.calls == 118 * n
        assert fast._models.embedding.calls == 145 * n
        assert fast._models.primary.session.calls == full._models.primary.session.calls == 115 * n
        assert fast._models.probe.session.calls == full._models.probe.session.calls == 35 * n
