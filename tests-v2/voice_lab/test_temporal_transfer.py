"""WK233. Closed aggregates and invented windows. No speech models or device APIs."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import temporal_transfer as ev
from experiment import Invalid
from hybrid_run import encode, sha


def _clock(ns=75000000):
    return dict(
        setup={},
        max_rss_kib=1024,
        groups={
            k: ev._timing(
                [(90_000_000, False), (101_000_000, True), *[(ns, True)] * (n - 2)], n
            )
            for k, n in ev.SIZES.items()
        },
    )


def _groups():
    out = {}
    for k, n in ev.SIZES.items():
        arms = ["p12", *ev.ARMS]
        report = dict(
            synthetic_only=True,
            production_authorized_by_report=False,
            results_sha256="e" * 64,
        )
        if k == "hf2":
            nums = {"p12": 100, "adapt": 51, "union": 105, "intersection": 46}
            report.update(
                cases=n,
                original_sha256="9" * 64,
                manifest_sha256="3" * 64,
                summary=dict(
                    full=dict(
                        arms={a: dict(timely_requests=v) for a, v in nums.items()}
                    )
                ),
            )
            arms = list(nums)
        else:
            metrics = {a: dict(timely=22 + int(a == "union")) for a in arms}
            report.update(
                groups=dict(all=dict(n=n, **metrics), requests=metrics, direct=metrics)
            )
            if k == "wn4":
                report["cases"] = n
            else:
                report.update(profiles={}, bank=dict(cases=n))
        report["blockers"] = {a: [] for a in arms[1:]}
        out[k] = report
    return out


def _old(groups):
    copy = deepcopy(groups)
    del copy["wn4"]
    return copy


@pytest.mark.parametrize(
    "bad", ["none", "dimension", "coefficient", "bias", "cut", "mutable"]
)
def test_no_evaluation_with_invalid_parameters(bad):
    w = ev.np.zeros(ev.temporal_name.WIDTH - int(bad == "dimension"))
    if bad == "coefficient":
        w[-1] = ev.np.inf
    w.flags.writeable = bad == "mutable"
    m = ev.temporal_name.Model(
        w, ev.np.nan if bad == "bias" else 0.0, ev.np.inf if bad == "cut" else 0.5
    )
    if bad == "none":
        ev._check_model(m)
    else:
        with pytest.raises(Invalid):
            ev._check_model(m)


def test_time_excludes_only_first_valid_from_warm_clock():
    sample = ev._timing(
        [(1, False), (2, False), (5, True), (90, True), (14, False), (1, True)], 6
    )
    assert sample["first_ns"] == 1 and sample["first_valid_ns"] == 5
    assert sample["warm_valid_ms"]["n"] == 2 and sample["all_ms"]["n"] == 6
    assert sample["warm_p95_ns"] == 90
    assert ev._budget(_clock(80_000_000)) == []
    assert ev._budget(_clock(80_000_001)) == sorted(ev.SIZES)


@pytest.mark.parametrize(
    "xs,n",
    [
        ([(30, True)], 1),
        ([(1, True), (0, True)], 2),
        ([(2, 1), (2, True)], 2),
        ([(30, True), (40, True)], 3),
        ([(True, True), (5, True)], 2),
    ],
)
def test_clock_requires_coverage_and_two_valid_observations(xs, n):
    with pytest.raises(Invalid):
        ev._timing(xs, n)


def test_all_historical_vetoes_are_preserved_without_editing_the_input():
    g = _groups()
    g["hf2"]["summary"]["full"]["arms"]["union"]["timely_requests"] = 104
    for r in g.values():
        r["blockers"]["union"] = ["earlier"]
    before = deepcopy(g)
    verdict = ev._verdict(g)
    assert g == before
    assert verdict["union"] == {
        k: (["earlier", "fewer_than_five_new"] if k == "hf2" else ["earlier"])
        for k in g
    }
    assert verdict["adapted"]["hf2"] == ["fewer_than_five_new"]
    assert ev._verdict(_groups())["union"] == {}


@pytest.mark.parametrize("bank", ev.sc2.SPLITS)
def test_p12_aggregate_cannot_drift(bank):
    g = _groups()
    prior = _old(g)
    assert ev._reference(g, prior)["hf2"]["p12"] == 100
    if bank == "hf2":
        prior[bank]["summary"]["full"]["arms"]["p12"]["timely_requests"] += 1
    else:
        prior[bank]["groups"]["requests"]["p12"]["timely"] += 1
    with pytest.raises(Invalid):
        ev._reference(g, prior)


def test_only_second_read_can_offer_repeat_with_clocks_kept_separate():
    e = dict(blockers={"union": {}})
    left = ev._summary(e, _clock(), None, None)
    assert left["repeated"] is False
    right = ev._summary(e, _clock(90_000_000), "a" * 64, left)
    assert right["repeated"] and right["union_discard"]
    assert not right["production_authorized_by_report"]
    with pytest.raises(Invalid):
        ev._summary(dict(e, other=True), _clock(), "a" * 64, left)
    with pytest.raises(Invalid):
        ev._summary(e, _clock(), "a" * 64, right)
    left = ev._summary(e, _clock(80_000_001), None, None)
    assert ev._summary(e, _clock(), "a" * 64, left)["union_discard"]


@pytest.fixture
def run(tmp_path, monkeypatch):
    folder = tmp_path.resolve() / "wk"
    folder.mkdir(mode=0o700)
    stamp = dict(protocol={}, source="mock")
    monkeypatch.setattr(ev, "_scope", lambda _: (stamp, dict(encoder={})))
    encoder = SimpleNamespace(verify=lambda: {})
    model = SimpleNamespace(fingerprint=lambda: "5" * 64)

    def fit(*_):
        return encoder, model, dict(report=dict(model=dict(sha256=model.fingerprint())))

    monkeypatch.setattr(ev, "_fit", fit)
    groups = _groups()
    previous = _old(groups)

    def historical(path, pin):
        assert (
            path == folder / "sc2-rc38sc2b1" / "report.json" and pin == ev.SC2_RESULTS
        )
        return dict(evidence=dict(groups=previous, training_sha256=ev.SC2_TRAIN))

    monkeypatch.setattr(ev.sc2, "artifact", historical)
    calls = []

    def evaluate(root, enc, reader, name, reverse):
        assert root == folder and enc is encoder and reader is model
        (tmp,) = root.glob(".ac7-*")
        assert (tmp / "training.json").is_file()
        assert not (tmp / "summary.json").exists()
        calls.append((name, reverse))
        return groups[name], _clock()["groups"][name]

    monkeypatch.setattr(ev, "_evaluate", evaluate)
    return folder, calls, groups, stamp


def test_cli_binds_training_before_observation_and_verifies_without_another_fit(
    run, capsys
):
    folder, calls, _, _ = run
    assert ev.main([str(folder)]) == 0
    a = capsys.readouterr().out.splitlines()[-1]
    assert ev.main([str(folder), "--reverse", a]) == 0
    b = capsys.readouterr().out.splitlines()[-1]
    assert ev.main([str(folder), "--verify", a, b]) == 0
    assert capsys.readouterr().out == b + "\n"
    assert calls == [(k, False) for k in ev.SIZES] + [
        (k, True) for k in reversed(ev.SIZES)
    ]
    doc = json.loads((folder / ev.OUT[1] / "summary.json").read_bytes())
    assert not doc["union_discard"] and doc["repeated"]
    assert not doc["physical_actions_measured"] and not doc["independent_validation"]
    with pytest.raises(Invalid):
        ev.verify(folder, b, a)
    with pytest.raises(Invalid):
        ev.run(folder)


@pytest.mark.parametrize(
    "what", ["wave", "model", "source", "extra", "prior", "training"]
)
def test_partial_runs_never_published(run, what):
    folder, calls, g, stamp = run
    a = ev.run(folder)
    if what == "wave":
        g["hf2"]["results_sha256"] = "0" * 64
    elif what == "model":
        g["wn4"]["groups"]["direct"]["intersection"]["timely"] -= 1
    elif what == "source":
        stamp["source"] = "changed"
    elif what == "extra":
        (folder / ev.OUT[0] / "extra").write_bytes(b"0")
    elif what == "prior":
        a = "4" * 64
    else:
        (folder / ev.OUT[0] / ev.FILES[0]).write_bytes(b"{}")
    with pytest.raises(Invalid):
        ev.run(folder, a)
    assert not (folder / ev.OUT[1]).exists() and not list(folder.glob(".ac7-*"))
    if what not in ("model", "wave"):
        assert len(calls) == 5


def test_resealed_forward_does_not_rebind_reverse_or_hide_changing_time(run):
    folder, _, _, _ = run
    a = ev.run(folder)
    b = ev.run(folder, a)
    p = folder / ev.OUT[0] / ev.FILES[1]
    report = json.loads(p.read_bytes())
    report["cost"]["groups"]["guard"]["warm_p95_ns"] = 120_000_000
    raw = encode(report)
    p.write_bytes(raw)
    with pytest.raises(Invalid):
        ev.verify(folder, sha(raw), b)


def test_duplicate_options_and_no_input_echo(run, capsys):
    folder, calls, _, _ = run
    bad = "private_marker"
    assert ev.main([str(folder), "--reverse", bad, "--reverse", bad]) == 1
    assert not calls
    output = capsys.readouterr()
    assert bad not in output.err and not output.out
