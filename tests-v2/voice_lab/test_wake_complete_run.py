"""WN5 transfer. Reconstruct observations and decisions before comparing."""

from copy import deepcopy
import math

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_wake_complete_score import synthetic_grid
import wake_complete_run as run


def _engine(grouped, monkeypatch):
    engine, torch = object(), object()
    rows, records = [], {}
    for bench, bank in grouped.items():
        for entry in bank:
            raw = len(rows).to_bytes(4, "little")
            records[raw] = entry
            metadata = {
                k: v
                for k, v in entry.items()
                if k not in ("address", "trace", "pcm_sha256", "probs")
            }
            rows.append((bench, metadata, raw))

    def close(session, raw):
        assert session is engine
        return records[raw]["trace"], np.frombuffer(raw, dtype="<i4").astype(np.float32)

    def complete(t, model, params, features):
        assert (t, model, params) == (torch, "full", "scale")
        return records[int(features[0]).to_bytes(4, "little")]["probs"]

    def early(t, net, params, features):
        assert t is torch and params == "scale_" + net
        return records[features]["address"][net]

    def start(session, raw):
        assert session is engine
        return records[raw]["trace"]["first"], raw

    monkeypatch.setattr(run, "inputs", lambda *a: (rows, "stable"))
    monkeypatch.setattr(run.score.window, "window", close)
    monkeypatch.setattr(run.initial.score.front, "engine", lambda *_: engine)
    monkeypatch.setattr(run.initial.score.front, "window", start)
    monkeypatch.setattr(run.initial.score.front, "features", lambda x: x)
    monkeypatch.setattr(run.fit.data, "features", lambda x: x)
    monkeypatch.setattr(run.initial.fit.model, "classify", early)
    monkeypatch.setattr(run.fit.model, "classify", complete)
    monkeypatch.setattr(
        run.fit, "verified", lambda *a, **k: (("full", "scale"), {"base"}, set())
    )
    scales = {a: ("scale_" + a, a) for a in run.initial.score.ARMS}
    monkeypatch.setattr(run.initial.fit, "verified", lambda *a, **k: (scales, {"base"}))
    for mod in (run.fit, run.initial.fit):
        monkeypatch.setattr(mod, "files", lambda *a: {"sealed": True})
    return torch, rows


def test_complete_adapter_preserves_decisions_on_reverse_and_handles_abstention(
    tmp_path, monkeypatch
):
    grouped = synthetic_grid()
    git = "4" * 40
    assert run.source()["plan"] == run.PLAN
    torch, rows = _engine(grouped, monkeypatch)
    monkeypatch.setattr(run.exp, "source", lambda: {"git": git})
    digest = run.exp.digest

    def vad(path):
        return (
            run.initial.score.front.hf.VAD
            if path.name == "silero_vad.onnx"
            else digest(path)
        )

    monkeypatch.setattr(run.exp, "digest", vad)
    monkeypatch.setattr(run.store, "locked", lambda *a: None)
    reports = [run.result(tmp_path, torch, i, "1" * 64, "2" * 64) for i in (1, 2)]
    decision = run.compare(reports)
    assert not decision["changed"] and not decision["production_authorized"]
    assert reports[0]["ready"] == len(rows) == 1536
    assert (
        reports[1]["decisions_sha256"]
        == run.score.summarize(grouped)["decisions_sha256"]
    )
    assert reports[0]["observations"]["ba15"][0]["probs"] == grouped["ba15"][0]["probs"]
    assert reports[0]["wave_results_sha256"] == sha(encode(reports[0]["observations"]))
    reports[1]["observations"]["ba15"][0]["trace"] = None
    d = run.compare(reports)
    assert d["changed"] and all(
        "order_changed" in a["blockers"] for a in d["arms"].values()
    )


def test_already_seen_complete_signal_or_slice_rejected(monkeypatch):
    rows = [("ba15", {}, b"12")]
    x = np.zeros(1280, np.float32)
    monkeypatch.setattr(run.score.window, "window", lambda *a: ({"first": 0}, x))
    for a, b, why in [
        ({sha(b"12")}, set(), "wn5r_overlap"),
        (set(), {sha(x.astype("<f4").tobytes())}, "wn5r_slice"),
    ]:
        with pytest.raises(Invalid, match=why):
            run._measure(None, rows, a, b, None, None, False)


def test_early_score_is_kept_on_failed_guard_and_first_pulse_must_match(monkeypatch):
    rows = [("ba15", {}, b"12")]
    monkeypatch.setattr(run.score.window, "window", lambda *a: ({"first": 0}, None))
    gates = {"original": 0.99, "augmented": 0.1}
    gr, n, cost = run._measure(
        None, rows, set(), set(), None, lambda _: (0, gates), False
    )
    assert n == 0 and cost["complete"]["p99"] is None
    r = gr["ba15"][0]
    assert r["probs"] is None and r["address"] == gates
    with pytest.raises(Invalid, match="wn5r_first"):
        run._measure(None, rows, set(), set(), None, lambda _: (1, gates), False)


def _report(i):
    cost = {k: dict(n=1536, p50=0.1, p95=0.4, p99=0.9) for k in run.COSTS}
    cost["rss_kib"] = 100
    return dict(
        replica=i,
        ready=1536,
        performance=cost,
        arms={k: dict(blockers=[]) for k in run.score.ARMS},
    )


@pytest.mark.parametrize(
    "key,bad", [("n", True), ("n", 1), ("p50", 0.5), ("p99", math.inf), ("p95", -1)]
)
def test_reject_invalid_performance(key, bad):
    cost = _report(1)["performance"]
    cost["address"][key] = bad
    with pytest.raises(Invalid):
        run._cost(cost, 1536)


def test_reload_is_required_in_both_orders(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    reports = [_report(i) for i in (1, 2)]
    pins = []
    for r, name in zip(reports, run.OUTPUTS, strict=True):
        raw = encode(r)
        run.store.publish(root / name, raw)
        pins.append(sha(raw))

    def replay(root, torch, i, bank, weights):
        return deepcopy(reports[i - 1])

    monkeypatch.setattr(run, "result", replay)
    assert not run.verify(root, None, pins, None, None)["changed"]
    with pytest.raises(Invalid):
        run.verify(root, None, pins[::-1], None, None)
    reports[1]["arms"]["alone"]["blockers"].append("mismatch")
    with pytest.raises(Invalid, match="wn5r_rebuild"):
        run.verify(root, None, pins, None, None)


def test_cli_does_not_touch_existing_reports(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    root.chmod(0o700)
    path = root / run.OUTPUTS[1]
    path.write_bytes(b"sealed")
    monkeypatch.setattr(run.fit.base, "runtime", lambda: None)
    args = [str(root), "--bank", "4" * 64, "--weights", "3" * 64, "--replica", "2"]
    assert run.main(args) == 2
    assert capsys.readouterr() == ("", "wn5r_occupied\n")
    assert path.read_bytes() == b"sealed"
