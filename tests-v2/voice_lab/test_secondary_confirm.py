"""WK366. Synthetic provenance, counter and replay checks without executing FT63."""

from pathlib import Path
import pytest
import secondary_confirm as d
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    actions = []
    seen = {}
    samples = {
        str(k): {"witnesses": {j: dict(latency_ms=k, text="test") for j in d.SIDES}}
        for k in range(117)
    }
    context = dict(evidence=sha(encode(list(samples.items()))))
    stats = dict(
        primary=d.PRIMARY,
        baseline=d.BASELINE,
        arms={
            a: dict(
                groups={
                    k: dict(n=n, closed=c, measured=m, timely_hit=1, timely_complete=1)
                    for k, (n, c, m) in d.SIZES.items()
                },
                veto={"no_gain": 1},
            )
            for a in d.ARMS
        },
    )
    monkeypatch.setattr(d, "_snapshot", lambda _: 42)
    monkeypatch.setattr(d, "_source", lambda: dict(driver="e" * 40))
    monkeypatch.setattr(d, "_load", lambda *_: (({}, [], {}, {}), samples, context))
    monkeypatch.setattr(d.earlier, "_target", lambda *_: (Path("dummy"), 0))

    def echo(root, binary, stamp, body):
        assert binary == Path("dummy") and stamp == 0
        actions.append(body)
        return b"constant receipt"

    def evaluate(*args):
        *_, evidence, execute, stored = args
        assert evidence is samples and (execute is None) == (stored is not None)
        bodies = {k: k.encode() for k in d.FILES}
        if stored is None:
            files = {k: execute(b) for k, b in bodies.items()}
        else:
            files = dict(stored)
        return files, {k: sha(b) for k, b in bodies.items()}, seen, {}

    monkeypatch.setattr(d.earlier.echo, "execute", echo)
    monkeypatch.setattr(d.wire, "evaluate", evaluate)
    monkeypatch.setattr(
        d.census, "report", lambda *args: stats if args[-1] is seen else {}
    )
    return root, actions, stats, samples


def test_capture_free_playback_and_order_binding(fake, monkeypatch):
    root, actions, _, _ = fake
    seal = d.run(root, wt=root)
    assert len(actions) == 18 and len(set(actions)) == 18
    folder = root / d.FOLDER
    cache = d._stored(folder, seal)
    index = d.store.record(cache[d.INDEX], "test")
    table = d.store.record(cache[d.REPORT], "test")
    for x in index, table:
        assert all(type(x[k]) is type(v) and x[k] == v for k, v in d.STATUS.items())
        assert x["pilot"] is x["production_authorized_by_report"] is False
    assert table["cancelled_without_witness"] == 14
    assert index["order"] == list(d.FILES)
    assert len({k["binding"] for k in index["slots"].values()}) == 18
    assert len({k["receipt"] for k in index["slots"].values()}) == 1
    with pytest.raises(Invalid, match="^wk366_new$"):
        d.run(root, wt=root)
    assert len(actions) == 18
    monkeypatch.setattr(
        d.earlier, "_target", lambda *_: pytest.fail("executed target during audit")
    )
    assert d.run(root, verify=seal) == seal and len(actions) == 18
    with pytest.raises(Invalid):
        d.run(root, verify="a" * 64)
    (folder / d.FILES[-1]).write_bytes(b"replaced")
    with pytest.raises(Invalid):
        d.run(root, verify=seal)


@pytest.mark.parametrize("slot", ["safety", "delay", "pair", "totals", "input"])
def test_rebuilt_manifest_cannot_override_observed_data(fake, slot):
    root, actions, _, _ = fake
    seal = d.run(root, wt=root)
    path = root / d.FOLDER
    cache = d._stored(path, seal)
    index = d.store.record(cache[d.INDEX], "test")
    table = d.store.record(cache[d.REPORT], "test")
    if slot == "safety":
        table["production_authorized_by_report"] = True
    elif slot == "delay":
        table["witness_latency"]["nano"]["p95_ms"] -= 1
    elif slot == "pair":
        a, b = d.FILES[:2]
        index["slots"][a], index["slots"][b] = index["slots"][b], index["slots"][a]
    elif slot == "totals":
        table["arms"][d.PRIMARY]["groups"]["variants"]["timely_hit"] = 2
    else:
        index["inputs"]["evidence"] = "0" * 64
    index["outputs"][d.REPORT] = sha(encode(table))
    (path / d.REPORT).write_bytes(encode(table))
    (path / d.INDEX).write_bytes(encode(index))
    with pytest.raises(Invalid, match="^wk366_replay$"):
        d.run(root, verify=sha(encode(index)))
    assert len(actions) == 18


@pytest.mark.parametrize(
    "field,bad",
    [
        ("n", 117),
        ("closed", 117),
        ("timely_hit", 118),
        ("timely_complete", 2),
        ("measured", True),
        ("n", 1204.0),
        ("closed", -1),
    ],
)
def test_bad_populations_leave_no_receipt(fake, field, bad):
    root, _, stats, _ = fake
    stats["arms"][d.BASELINE]["groups"]["all"][field] = bad
    with pytest.raises(Invalid, match="wk366_(groups|counters)"):
        d.run(root, wt=root)
    assert not (root / d.FOLDER).exists()


def test_evidence_cannot_change_after_validation(fake):
    root, _, _, samples = fake
    samples["0"]["witnesses"]["parakeet"]["text"] = ""
    with pytest.raises(Invalid, match="^wk366_mutation$"):
        d.run(root, wt=root)
    assert not (root / d.FOLDER).exists()


def test_latency_nearest_rank_separate_per_reader(fake):
    *_, samples = fake
    samples["116"]["witnesses"]["cohere"]["latency_ms"] = 1800.01
    samples["115"]["witnesses"]["cohere"]["latency_ms"] = 1800
    result = d._cost(samples)
    assert result["cohere"] == dict(
        n=117, over_1800=1, p50_ms=58, p95_ms=111, p99_ms=1800
    )
    assert (
        result["parakeet"]
        == result["nano"]
        == dict(n=117, over_1800=0, p50_ms=58, p95_ms=111, p99_ms=115)
    )


@pytest.mark.parametrize(
    "value", [True, -1, 1e12, float("inf"), float("nan"), "100", None]
)
def test_invalid_latency(fake, value):
    *_, samples = fake
    samples["0"]["witnesses"]["nano"]["latency_ms"] = value
    with pytest.raises(Invalid, match="^wk366_times$"):
        d._cost(samples)


@pytest.mark.parametrize(
    "argv,usage",
    [
        ([], True),
        (["--wt", "a", "--wt", "b"], False),
        (["--verify", "f" * 64, "--wt", "b"], True),
        (["--verify", "4" * 64, "--verify", "5" * 64], False),
        (["--ver", "4" * 64], True),
        (["--verify", "bad"], False),
    ],
)
def test_reject_ambiguous_modes_and_keep_diagnostics_fixed(
    fake, argv, usage, monkeypatch, capsys
):
    root, actions, _, _ = fake
    monkeypatch.setattr(
        d.earlier, "_target", lambda *_: pytest.fail("attempted launch")
    )
    if usage:
        with pytest.raises(SystemExit) as exc:
            d.main([str(root), *argv])
        assert exc.value.code == 2
        expected = "Opciones inválidas. Consultá --help.\n"
    else:
        assert d.main([str(root), *argv]) == 2
        expected = "WK366 measurement failed\n"
    assert not actions
    output = capsys.readouterr()
    assert output.out == "" and output.err == expected
