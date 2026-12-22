"""HF415. Reject a changed calculator and malformed fragments before scoring."""

from types import SimpleNamespace
import sys

import numpy as np
import pytest
from experiment import Invalid
import warm_restart_run as r
import warm_restart_twins as w


@pytest.mark.parametrize(
    "module", ["warm_restart_score", "warm_restart_twins", "continuity_run"]
)
def test_bind_imported_sources(monkeypatch, tmp_path, module):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(key, "1")
    assert r._source()[r.FILES[0]] == r.PLAN
    bad = str(tmp_path / (module + ".py"))
    monkeypatch.setattr(sys.modules[module], "__file__", bad)
    with pytest.raises(Invalid, match="module"):
        r._source()


def _heads():
    return {k: SimpleNamespace(window=w.c.COUNTS[k] + 1) for k in ("primary", "probe")}


@pytest.mark.parametrize(
    "x",
    [
        np.zeros(8 * w.F + 1, dtype="<f4"),
        np.zeros((8, w.F), dtype="<f4"),
        np.zeros(8 * w.F, dtype="<f8"),
        np.full(8 * w.F, np.nan, dtype="<f4"),
    ],
)
def test_short_tail_still_requires_complete_frames(x):
    with pytest.raises(Invalid, match="input"):
        w.observe(x, 0, (None, _heads()))


def test_tail_still_checks_heads():
    x = np.zeros(8 * w.F, dtype="<f4")
    heads = _heads()
    assert w.observe(x, 0, (None, heads)) == dict(primary="", probe="")
    heads["probe"].window = 16
    with pytest.raises(Invalid, match="input"):
        w.observe(x, 0, (None, heads))


@pytest.mark.parametrize(
    "series,pins", [("a", ["x"]), ("../out", []), ("a", ["1" * 64] * 2)]
)
def test_only_one_local_receipt_at_a_time(tmp_path, series, pins):
    with pytest.raises(Invalid, match="args"):
        r.run(tmp_path, series, "forward", pins)


def test_opaque_cli(monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(key, "1")

    def fail(*_):
        raise RuntimeError("ignored-input")

    monkeypatch.setattr(r, "run", fail)
    assert r.main(["/else", "--series", "clean", "--order", "reverse"]) == 2
    out = capsys.readouterr()
    assert not out.out and out.err == "HF415 run failed\n"
