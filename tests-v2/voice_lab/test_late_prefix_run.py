"""End-to-end replay with signed-size mock manifests. No recordings or devices."""

import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import late_prefix_run as run
from test_late_prefix_pair import bank as bank  # re-export its module fixture


def _specs(n):
    return [f"b{i}={sha(encode(i))}" for i in range(n)]


@pytest.mark.parametrize("n", [0, 1, 4, 15, 17])
def test_only_complete_prefixes_of_the_priority_order(n):
    with pytest.raises(Invalid, match="lp5_cohorts"):
        run._specs(_specs(n))


def test_spec_bounds_and_no_path_or_seal_alias():
    a, b = _specs(2)
    assert run._specs([a, b]) == [tuple(s.split("=")) for s in (a, b)]
    for bad in [
        a,
        "../" + b,
        "a" * 49 + b,
        b.upper(),
        b[:-1],
        "b0=" + b.split("=")[1],
        "b1=" + a.split("=")[1],
        None,
    ]:
        with pytest.raises(Invalid):
            run._specs([a, bad])


@pytest.mark.parametrize("count", [2, 3, 16])
def test_four_full_views_wiring_excluded_and_coverage(request, count):
    cases, side = request.getfixturevalue("bank")
    sides = side(full=count > 2, repeat=True)
    data = {k: sides["forward" if k[1] == "f" else "reverse"] for k in run.pool.LANES}
    if count == 3:
        data = {
            k: [t for t in ts if t[1]["case"]["cohort"] != "control"]
            for k, ts in data.items()
        }
    contrast, details = run._analysis(None, cases, data, count)
    assert contrast["complete"] is (count == 16)
    assert contrast["credited_rescues"] == 0 and contrast["discard"]
    assert set(details) == set(run.pool.LANES)
    for lane in details.values():
        assert tuple(lane) == run.ARMS[: run.LENGTHS.index(count) + 1]
        assert lane["variant"]["counts"]["total"]["request_misses"]["success"] == 142
        assert lane["variant"]["residual"]["total"]["lost"] == 0
        if count == 16:
            assert lane["control"]["counts"]["total"]["controls"] == 982


def test_only_pinned_pool_may_produce_rows(monkeypatch):
    source = dict(git=run.PRODUCER)
    idx = dict(source=source)
    monkeypatch.setattr(run, "SOURCE", sha(encode(source)))
    monkeypatch.setattr(run.score, "analyze", lambda *args: [1])
    monkeypatch.setattr(run.onset, "_wave", lambda root, row, item: (row, item))
    assert run._triples(None, None, ["case"], None, idx) == [("case", 1, ("case", 1))]
    for changed in ("git", "some_file"):
        with pytest.raises(Invalid, match="lp5_source"):
            run._triples(
                None, None, ["case"], None, dict(source={**source, changed: "x"})
            )


@pytest.mark.parametrize("problem", ["order", "number", "missing", "wiring", "good"])
def test_bind_the_complete_schedule(problem, tmp_path, monkeypatch):
    specs = run._specs(_specs(3))
    seen = []

    def verify(root, out, pin, cases):
        arm, batch = run.BLOCKS[len(seen)]
        assert out == root / ("lp5-" + specs[len(seen)][0])
        assert pin == specs[len(seen)][1]
        seen.append(out)
        lanes = {
            k: ([k], dict(counts={"ok": 0}, load_ns=1), dict(native=k))
            for k in run.pool.LANES
        }
        if problem == "order":
            arm = "control"
        elif problem == "number":
            batch += 1
        elif problem == "wiring":
            arm = "wiring"
        elif problem == "missing":
            del lanes["bf"]
        meta = dict(
            arm=arm,
            batch=batch,
            samples=[dict(temp_c=54, free_mib=3456, mem_available_mib=12345)],
        )
        return meta, lanes

    monkeypatch.setattr(run.pool, "verified", verify)
    monkeypatch.setattr(run, "_triples", lambda root, cases, rows, calls, index: rows)
    if problem != "good":
        with pytest.raises(Invalid, match="lp5_order"):
            run._collect(tmp_path, {}, specs)
        return
    lanes, runs = run._collect(tmp_path, {}, specs)
    assert lanes == {k: [k] * 3 for k in run.pool.LANES}
    assert [b["pin"] for b in runs] == [p for n, p in specs]
    assert runs[1]["min_gpu_mib"] == 3456


def test_report_requires_external_pin_and_rebuilt_evidence(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    out = root / "lp5-result-unit.json"
    a, b = _specs(2)
    argv = [str(root), str(out), "--block", a, "--block", b]
    d = dict(synthetic_only=True)
    monkeypatch.setattr(run, "build", lambda *args: encode(d))
    assert run.main(argv) == 0 and json.loads(out.read_bytes()) == d
    pin = capsys.readouterr().out.strip()
    assert run.main(argv + ["--verify", pin]) == 0
    assert run.main(argv) == 1
    assert run.main(argv + ["--verify", "b" * 64]) == 1
    d.update(forgery=True)
    assert run.main(argv + ["--verify", pin]) == 1

    def fail(*args):
        raise RuntimeError("private data")

    monkeypatch.setattr(run, "build", fail)
    assert run.main(argv + ["--verify", pin]) == 1
    assert "private" not in capsys.readouterr().err
