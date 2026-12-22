"""WK233. Closed aggregates and invented windows. No speech models or device APIs."""

from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import pytest
import temporal_transfer as ev
from experiment import Invalid
from hybrid_run import encode, sha
from test_temporal_name import sparse


def _clock(ns=75000000):
    one = ev.measure.percentiles([0.0])
    return dict(
        setup={
            k: dict(wall_ms=one.copy(), cpu_ms=one.copy())
            for k in ("load", "features", "fit")
        },
        max_rss_kib=1024,
        groups={
            k: ev._timing(
                [(90_000_000, False), (101_000_000, True), *[(ns, True)] * (n - 2)], n
            )
            for k, n in ev.SIZES.items()
        },
    )


def _held(*, new=("direct",), baseline=(), single=False):
    held = ev.temporal_held
    cases, rows = {}, {}
    for i, (voice, family, role, profile) in enumerate(
        product(range(4), held.FAMILIES, held.ROLES, held.PROFILES)
    ):
        cases[i] = dict(
            voice=voice,
            family=family,
            role=role,
            profile=profile,
            addressed=role in held.ROLES[:3],
            onset=26 * 1280,
            end=35 * 1280,
            original_samples=130000 if voice == 0 else 12 * 1280,
            pcm_sha256=f"{i:064x}",
        )
        crossing = role in new and (not single or i == 0)
        window = dict(anchor=15, decision=30, margin=1.0 if crossing else -1.0)
        if i == 383:
            window = dict(anchor=None, decision=None, margin=None)
        rows[i] = dict(
            window=window,
            p12=dict(first=31 if role in baseline else None),
            p12_gate_runs=int(role in baseline),
        )
    return held._summarize(cases, rows)


def _groups():
    out = {}
    for k, n in ev.SIZES.items():
        if k == "wn4":
            out[k] = _held()
            continue
        arms = ["p12", *ev.ARMS]
        report = dict(
            **ev.sc2.BASE,
            results_sha256="e" * 64,
        )
        if k == "hf2":
            nums = {"p12": 100, "adapt": 51, "union": 105, "intersection": 46}
            report.update(
                cases=n,
                original_sha256="9" * 64,
                manifest_sha256="3" * 64,
                summary=dict(
                    anchors=dict(
                        decided=n - 1,
                        no_anchor=1,
                        short_tail=0,
                        positive=0,
                        negative=n - 1,
                        zero=0,
                    ),
                    prefix=dict(n=n - 1),
                    full=dict(
                        arms={a: dict(timely_requests=v) for a, v in nums.items()},
                        paired={
                            a: dict(
                                timely_requests=dict(lost=max(0, 100 - nums[a])),
                                unsafe_advance=0,
                                new_phonetic=0,
                                new_mention=0,
                                new_named_nonorder=0,
                                new_timely_off=int(a == "union"),
                            )
                            for a in ev.sc2.adapt_score.CANDIDATES
                        },
                    ),
                ),
            )
            arms = list(nums)
        else:
            metrics = {
                a: dict(
                    timely=22 + int(a == "union"),
                    timely_gained=int(a == "union"),
                    timely_lost=0,
                    any_added=0,
                    premature_added=0,
                    late_added=0,
                )
                for a in arms
            }
            window = dict(decisions=n - 1, no_anchor=1, short_tail=0)
            report.update(
                groups=dict(
                    all=dict(n=n, window=window, **metrics),
                    requests=metrics,
                    off=dict(n=30, **deepcopy(metrics)),
                    unnamed=deepcopy(metrics),
                    named_nonorders=deepcopy(metrics),
                ),
                profiles={},
                bank=dict(cases=n),
            )
        report["blockers"] = {
            a: ev.sc2.adapt_score._blockers(report["summary"]["full"]["paired"][a])
            if k == "hf2"
            else ev.adapt_grid._blockers(k, report["groups"], a)
            for a in arms[1:]
        }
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
    assert ev.check.budget(_clock(80_000_000), _groups()) == []
    assert ev.check.budget(_clock(80_000_001), _groups()) == sorted(ev.SIZES)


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
    for k in ev.sc2.SPLITS:
        if k == "hf2":
            g[k]["summary"]["full"]["paired"]["union"]["new_phonetic"] = 1
            g[k]["blockers"]["union"] = ["new_phonetic"]
        else:
            g[k]["groups"]["unnamed"]["union"]["any_added"] = 1
            g[k]["blockers"]["union"] = ["new_unnamed"]
    g["wn4"] = _held(new=("negated",))
    before = deepcopy(g)
    verdict = ev._verdict(g)
    assert g == before
    assert verdict["union"] == {
        **{k: ["new_unnamed"] for k in ev.sc2.SPLITS},
        "hf2": ["new_phonetic", "fewer_than_five_new"],
        "wn4": ["no_direct_gain"],
    }
    assert verdict["adapted"]["hf2"] == [
        "timely_lost",
        "no_new_timely_off",
        "fewer_than_five_new",
    ]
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
    e = dict(groups=_groups(), blockers={"union": {}})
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


@pytest.fixture(name="trained", scope="module")
def _trained():
    # The actual recipe on invented, sparse numeric windows. SC2 shares
    # these denominators and outer folds, not the fitted coefficients.
    model, report = ev.temporal_name.fit(*sparse())
    prior = dict(
        encoder={},
        training={"sha256": "a" * 64},
        valid=60,
        fit=dict(
            training=deepcopy(report["training"]),
            oof=dict(
                folds=[
                    {k: v for k, v in f.items() if k not in ("cut", "valid_pairs")}
                    for f in report["oof"]["folds"]
                ]
            ),
        ),
    )
    train = dict(
        graph={},
        features=ev.sc2.FEATURES,
        training=prior["training"],
        valid=60,
        report=report,
    )
    return model, train, prior


@pytest.fixture(name="run")
def _run(tmp_path, monkeypatch, trained):
    folder = tmp_path.resolve() / "wk"
    folder.mkdir(mode=0o700)
    stamp = dict(protocol={}, source="mock")
    model, train, prior = trained
    monkeypatch.setattr(ev, "_scope", lambda _: (stamp, prior))
    encoder = SimpleNamespace(verify=lambda: {})

    def fit(root, parent, setup):
        assert parent is prior
        for key in ("load", "features", "fit"):
            setup.pairs[key].append((5.0, 0.0))
        return encoder, model, train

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
