"""RW18-B. Generated tensors and controlled clocks, without ORT or model files."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import wake_warmup_time as w
from experiment import Invalid


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.syspath_prepend(str(w.WORKER))
    from nexa_ml import wake_replay

    return wake_replay


class Tensor:
    def __init__(self, shape, stateful=False):
        self.shape = shape
        self.stateful = stateful
        self.count = 0

    def run(self, outputs, inputs):
        self.count += 1
        return [np.full(self.shape, self.count if self.stateful else 0.5, np.float32)]


def models(wr):
    return wr._Models(
        Tensor((8, 32)),
        Tensor(96),
        wr._Head(Tensor(1), "primary", 16),
        wr._Head(Tensor(1), "probe", 12),
    )


def test_parity_counts_the_actual_frontend_calls(worker):
    full = models(worker)
    result = w.parity(full, replace(full, _reuse_warmup=True))
    assert result["exact"]
    assert (result["views"], result["vectors"], result["heads"]) == (144, 10362, 192)
    assert (result["full_calls"], result["fast_calls"]) == (20724, 12804)
    assert result["max_abs"] == 0


def test_partial_or_stateful_shortcuts_are_visible(worker, monkeypatch):
    monkeypatch.setattr(w, "EDGES", (1281,))
    full = models(worker)
    with pytest.raises(Invalid, match="inference_count"):
        w.parity(full, full)
    fast = replace(full, _reuse_warmup=True, embedding=Tensor(96, stateful=True))
    drift = w.parity(full, fast)
    assert not drift["exact"] and drift["different_vectors"] > 0
    assert not drift["different_peaks"] and not drift["different_frames"]
    other = SimpleNamespace(peak=lambda *args, **kw: (0.25, 2))
    drift = w.parity(full, replace(full, _reuse_warmup=True, primary=other))
    assert not drift["exact"] and not drift["different_vectors"]
    assert drift["different_peaks"] == drift["different_frames"] == 9


def test_paired_schedule_excludes_setup_and_alternates_both_orders(worker, monkeypatch):
    log = []
    ticks = [0, 0]
    clock = SimpleNamespace(
        perf_counter_ns=lambda: ticks[0], process_time_ns=lambda: ticks[1]
    )
    monkeypatch.setattr(w, "time", clock)
    base = worker.Peaks(0.25, 0.75, 1, 1)
    rates = worker.RatePeaks(0.0, 1, 1.0, 1)

    def engine(name, ms):
        def call(x, review):
            assert not x.flags.writeable and x.dtype == np.float32
            log.append((review, name, id(x), len(x)))
            ticks[0] += ms * 1_000_000
            ticks[1] += ms * 500_000
            return (base, rates) if review else base

        return SimpleNamespace(
            evaluate=lambda x: call(x, False),
            evaluate_with_rates=lambda x: call(x, True),
        )

    result = w.timing(worker, {"full": engine("full", 100), "fast": engine("fast", 80)})
    assert all(r[3] == 32768 for r in log[:4])
    assert len(log) == 4 + 1152
    for review, mode in enumerate(("signal", "review")):
        runs = [r for r in log[4:] if r[0] == review]
        for i, (a, b) in enumerate(zip(runs[::2], runs[1::2], strict=True)):
            assert a[1] != b[1] and a[2:] == b[2:]
            assert (a[1] == "fast") == bool((i + i // 72) % 2)
        data = result[mode]
        assert data["pairs"] == 288 and data["fast_first"] == 144
        assert data["passes"] and data["blocks_faster_on_both"] == [True] * 4
        assert data["wall"]["wins"] == 288 and data["cpu"]["saved_pct"] == 20
        assert data["cpu"]["paired_delta_ms"]["p50"] == -10
        assert data["wall"]["fast_sum_ms"] == 288 * 80


def test_discard_on_any_drift_insufficient_gain_tail_or_block_regression():
    def series(costs, mismatch=False):
        return [
            [
                dict(
                    full=dict(cpu=100, wall=100),
                    fast=dict(cpu=cost, wall=cost),
                    fast_first=first,
                    mismatch=mismatch,
                )
                for first in (True, False)
            ]
            for cost in costs
        ]

    assert w.summarize(series([95] * 4))["passes"]
    assert not w.summarize(series([80] * 4, True))["passes"]
    assert not w.summarize(series([96] * 4))["passes"]
    assert not w.summarize(series([80, 80, 80, 101]))["passes"]
    assert not w.summarize(series([80, 80, 100, 100]))["passes"]
    assert w._ms(list(range(1, 101))) == {"p50": 50e-6, "p95": 95e-6, "p99": 99e-6}


def test_invalid_measurements_and_fixed_cli_diagnostics(worker, monkeypatch, capsys):
    with pytest.raises(Invalid, match="base"):
        w._peak_key(worker, None, 16000, "signal")
    with pytest.raises(Invalid, match="rates"):
        w._peak_key(worker, (worker.Peaks(0.2, 0.4, 1, 1), None), 16000, "review")
    assert w.main([]) == w.main(["private-root", "private-destination"]) == 2
    assert w.main(["private-root"]) == 1
    output = capsys.readouterr()
    assert not output.out and "private" not in output.err
    monkeypatch.setattr(w, "run", lambda root: {"passes": False})
    assert w.main(["private-root"]) == 0
    assert json.loads(capsys.readouterr().out) == {"passes": False}


def test_worker_calls_share_the_same_sessions_and_compare_both_modes(worker):
    full = models(worker)
    engines = {"full": worker.WakeReplay("unused"), "fast": worker.WakeReplay("unused")}
    engines["full"]._models = full
    engines["fast"]._models = replace(full, _reuse_warmup=True)
    pcm = w.signal(32000, "modulated", w.SEED)
    assert not w._pair(worker, engines, "signal", pcm, True)["mismatch"]
    assert not w._pair(worker, engines, "review", pcm, False)["mismatch"]
    assert full.mel.count == 65 + 36 + 214 + 118
    assert full.embedding.count == 65 + 45 + 214 + 145


def test_changing_input_or_signed_zero_cannot_pass(worker, monkeypatch):
    ticks = iter(range(100))

    def timer():
        return next(ticks)

    monkeypatch.setattr(
        w, "time", SimpleNamespace(perf_counter_ns=timer, process_time_ns=timer)
    )
    pcm = w.signal(5120, "noise", w.SEED)
    value = worker.Peaks(0.0, 0.5, 1, 1)
    full = SimpleNamespace(evaluate=lambda x: value)
    fast = SimpleNamespace(evaluate=lambda x: replace(value, primary_peak=-0.0))
    engines = dict(full=full, fast=fast)
    assert w._pair(worker, engines, "signal", pcm, False)["mismatch"]

    def overwrite(x):
        x.flags.writeable = True
        x.fill(0)
        return value

    fast.evaluate = overwrite
    with pytest.raises(Invalid, match="rw18_mutation"):
        w._pair(worker, engines, "signal", pcm, True)
