"""The synthetic FA1 runner must fail closed on drift, invalid output or coverage."""

import hashlib
import json
import math
import sys
from types import SimpleNamespace as Item

import pytest

import forced_prefix as fa
from experiment import Invalid


def test_prefixes_and_minibatch_are_bound_to_the_registered_order():
    assert fa.BATCH == 4 and len(fa.PREFIXES) == len(set(fa.PREFIXES)) == 20
    assert fa.FLOOR == 1e-30
    assert hashlib.sha256(fa.encoded(fa.PREFIXES)).hexdigest() == (
        "d2b7c5bb08e6c1b176ab9448f78602ca85951b4eae9157846a0643d215b65193"
    )


def test_sums_log_probabilities_including_the_shared_prefix():
    tokens = [[1], [1, 2], [1, 3], [1, 4, 5]]
    scores = ([0.25], [0.25, 1.0], [0.25, 0.0], [0.25, 0.125, 0.5])
    measured = fa.likelihood(tokens, [Item(text_token_probs=s) for s in scores])
    assert measured == pytest.approx(
        [math.log(p) for p in (0.25, 0.25, 2.5e-31, 0.015625)]
    )


@pytest.mark.parametrize(
    "p", [True, 1, -1e-5, 1.1, None, math.nan, math.inf, -math.inf]
)
def test_probability_type_and_range(p):
    with pytest.raises(Invalid, match="bad_probability"):
        fa.likelihood(
            [[1]] * 4, [Item(text_token_probs=[0.9])] * 3 + [Item(text_token_probs=[p])]
        )


@pytest.mark.parametrize(
    "n,m,k", [(0, 0, 0), (3, 3, 1), (3, 4, 1), (4, 3, 1), (4, 4, 0), (4, 4, 2)]
)
def test_ct2_cannot_omit_or_duplicate_a_score(n, m, k):
    with pytest.raises(Invalid):
        fa.likelihood([[1]] * n, [Item(text_token_probs=[0.5] * k)] * m)


@pytest.fixture
def grid(monkeypatch):
    keys = list(fa.bank.grid())
    waves = {row.key: f"{i % 940:064x}" for i, row in enumerate(keys)}
    state = Item(waves=waves, checked=[], calls=0)

    def read(root, case, manifest):
        assert manifest == waves
        state.checked.append(case.key)
        return bytes.fromhex(waves[case.key])

    def compute(pcm):
        state.calls += 1
        return [-float(int.from_bytes(pcm, "big"))] * 20

    state.compute = compute
    process = Item(memory_info=lambda: Item(rss=135 << 20))
    monkeypatch.setitem(sys.modules, "psutil", Item(Process=lambda: process))
    monkeypatch.setattr(fa.bank, "read", read)
    monkeypatch.setattr(fa.bank, "progress", lambda *args: None)
    monkeypatch.setattr(fa.recognize, "gpu_mib", lambda: 47)
    return state


def test_checks_every_wave_even_if_inference_is_shared(grid, tmp_path):
    stats = {"gpu_sample_max_mib": None, "rss_sample_max_mib": 0}
    out = fa.capture(tmp_path, grid.waves, grid.compute, stats)
    assert grid.checked == list(grid.waves)
    assert grid.calls == 941
    rows = list(map(json.loads, out.splitlines()))
    assert [r["id"] for r in rows] == list(grid.waves)
    assert all(s["logp"] == [-float(i % 940)] * 20 for i, s in enumerate(rows))
    assert all(s["wave"] == grid.waves[s["id"]] for s in rows)
    assert stats["gpu_sample_max_mib"] == 47 and stats["rss_sample_max_mib"] == 135
    assert stats["unique"] == len(stats["wall_ns"]) == len(stats["process_ns"]) == 940


@pytest.mark.parametrize(
    "a,b,reason",
    [
        (-0.0, 0.0, "unstable_warmup"),
        (-1.0, -1.0000001, "unstable_warmup"),
        (True, True, "invalid_scores"),
        (1.0, 1.0, "invalid_scores"),
    ],
)
def test_failed_trial(grid, tmp_path, a, b, reason):
    values = iter([a, b])
    with pytest.raises(Invalid, match=reason):
        fa.capture(tmp_path, grid.waves, lambda _: [next(values)] * 20, {})


def test_grid_cannot_substitute_duplicates(grid, tmp_path):
    grid.waves.update(dict.fromkeys(grid.waves, "0" * 64))
    with pytest.raises(Invalid, match="broken_grid"):
        fa.capture(tmp_path, grid.waves, grid.compute, {})


@pytest.mark.parametrize(
    "dev,order", [("0,1", "PCI_BUS_ID"), ("1", "PCI_BUS_ID"), ("0", "FASTEST_FIRST")]
)
def test_guard_before_loading_models(monkeypatch, tmp_path, dev, order):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", dev)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", order)
    with pytest.raises(Invalid, match="wrong_gpu"):
        fa.run(tmp_path, tmp_path, tmp_path)


def test_run_does_not_write_over_inputs_or_reuse_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    for out in (tmp_path, tmp_path / "bank" / "next", tmp_path / "assets" / "extra"):
        with pytest.raises(Invalid, match="output_in_use"):
            fa.run(tmp_path / "bank", tmp_path / "assets", out)
    with pytest.raises(Invalid, match="path_inside_git"):
        fa.run(tmp_path, tmp_path, fa.exp.LAB / "extra")


def test_drift_produces_no_result_files(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(fa, "version", lambda _: "0.0")
    monkeypatch.setattr(fa, "provenance", lambda: {})
    monkeypatch.setattr(fa, "inputs", lambda root: {})
    stamps = iter([{"model": 1}, {"model": 2}])
    monkeypatch.setattr(fa, "artifacts", lambda root: next(stamps))
    monkeypatch.setattr(fa, "decoder", lambda assets: (None, None))
    monkeypatch.setattr(fa, "capture", lambda *args: b"")
    out = tmp_path / "new"
    with pytest.raises(Invalid, match="input_drift"):
        fa.run(tmp_path / "bank", tmp_path / "assets", out)
    assert out.is_dir() and not list(out.iterdir())
