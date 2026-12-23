"""HX913 synthetic controls and probes. No microphones or ASR."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode
import temporal_diagnostics_compare as s
import test_temporal_diagnostics_read as examples
import test_temporal_endpoint_score as labels


def _matrix():
    return {(kind, d): (kind + d, {}) for kind in s.KINDS for d in s.ep.DIRECTIONS}


def _replay(monkeypatch, mutate):
    k = labels.OFF
    cases, base, trial, _ = labels._rows(k)
    labels._publish(trial[k], examples.clip())
    trial[k]["frames"] = 110
    rows = {k: examples.row()}
    ticks = {k: 44}
    unique = []

    def gather(kind, folder, reverse):
        d = "inverse" if reverse else "forward"
        assert folder == kind + d
        copy, p, r = deepcopy((trial, ticks, rows))
        mutate(kind, d, copy[k], p, r[k])
        return copy, p, r, {"cost": int(reverse)}

    def ordinary(folder, inv, stem, split, arm, n, reverse, *args):
        assert (stem, split, arm, n) == ("geometry-tune-g0", "tune", "geometry", 0)
        runs, p, _, cost = gather("baseline", folder, reverse)
        return runs, p, cost

    def diagnostic(folder, inv, split, n, reverse, *args):
        assert (split, n) == ("tune", 0)
        return gather("diagnostic", folder, reverse)

    def schedule(plan, split, arm):
        assert plan == b"tune" and split == "tune"
        assert arm in ("geometry", "budget")
        return None, dict(ticks), None, None

    monkeypatch.setattr(s.ep, "_capture", ordinary)
    monkeypatch.setattr(s.diag, "capture", diagnostic)
    monkeypatch.setattr(s.ep.receipts, "_schedule", schedule)
    monkeypatch.setattr(s.ep.closing_inputs, "unique", lambda *a: unique.append(a))
    panel, proof = s._four(_matrix(), b"tune", "tune", 0, cases, base, {k: b"pcm"})
    assert len(unique) == 4
    assert b"shadow" not in encode(proof)
    return panel, proof


def test_only_the_latency_is_not_a_difference(monkeypatch):
    def timing(kind, d, e, *_):
        e["clips"][0]["shadow_ms"] = len(kind) + int(d == "inverse")

    panel, proof = _replay(monkeypatch, timing)
    assert panel[-1] == proof["disagreements"] == {}
    assert proof["runs"]["forward"]["resources"]["diagnostic"] != {"cost": 1}
    assert proof["runs"]["inverse"]["resources"]["baseline"] == {"cost": 1}
    assert len({p[k] for p in proof["runs"].values() for k in s.KINDS}) == 1


@pytest.mark.parametrize(
    "changed,want",
    [
        (("baselineforward",), {"forward", "baseline_repeat"}),
        (("diagnosticinverse",), {"inverse", "diagnostic_repeat"}),
        (("diagnosticforward", "diagnosticinverse"), {"forward", "inverse"}),
        (
            ("baselineinverse", "diagnosticinverse"),
            {"baseline_repeat", "diagnostic_repeat"},
        ),
    ],
)
@pytest.mark.parametrize("field", ["start", "shadow", "selected"])
def test_all_sources_of_change_remain_visible(monkeypatch, changed, want, field):
    def mutate(kind, d, e, *_):
        if kind + d in changed:
            if field == "selected":
                e[field] += 1
            else:
                e["clips"][0][field] = 0 if field == "start" else "PRIVATE_SIMULATION"

    panel, proof = _replay(monkeypatch, mutate)
    assert set(panel[-1][labels.OFF]) == set(proof["disagreements"][labels.OFF]) == want
    assert b"PRIVATE_SIMULATION" not in encode(proof)


@pytest.mark.parametrize("field", ["handoff", "receipt", "preroll_votes", "revoked_at"])
def test_changed_cause_cannot_be_overruled_by_identical_clips(monkeypatch, field):
    def mutate(kind, d, e, p, r):
        if kind == "diagnostic" and d == "inverse":
            target = r if field in r else r["probe"]
            target[field] = None if target[field] is not None else 97

    panel, proof = _replay(monkeypatch, mutate)
    assert panel[-1] == {labels.OFF: ["stages"]}
    assert proof["disagreements"] == {labels.OFF: dict(stages=[field])}


@pytest.mark.parametrize("kind", ["baseline", "diagnostic", "both"])
def test_shared_clock_drift_is_not_disagreement(monkeypatch, kind):
    def mutate(c, _, event, p, r):
        if c == kind or kind == "both":
            p[labels.OFF] = 45

    with pytest.raises(Invalid, match="^hx913_tick$"):
        _replay(monkeypatch, mutate)


def _index():
    return {k: {d: k + d for d in s.ep.DIRECTIONS} for k in s.KINDS}


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize(
    "bad",
    [
        {},
        None,
        True,
        [],
        {"forward": "x", "inverse": "x"},
        dict(forward="baselineforward", inverse="new"),
    ],
)
def test_four_distinct_external_inputs_before_opening_a_file(tmp_path, which, bad):
    args = [_index(), _index()]
    args[which]["diagnostic"] = bad
    with pytest.raises(Invalid, match="^hx913_schedule$"):
        s._inputs(tmp_path, *args)


def _fake(monkeypatch, tmp_path):
    cases, base, _, _ = labels._rows(labels.OFF)
    snapshots = dict.fromkeys((*s.ep.MODES, "original"), base)
    prepared = SimpleNamespace(
        splits=(("tune", encode([cases, snapshots, {labels.OFF: "sha"}])),)
    )
    monkeypatch.setattr(s.ep, "SPLITS", {"tune": 1})
    monkeypatch.setattr(s.ep, "_waveforms", lambda *a: {labels.OFF: b"foo"})
    monkeypatch.setattr(s.ep, "_prior", lambda *_: ({}, {"tune": b"test"}, ["prior"]))
    monkeypatch.setattr(s.ep.ssl_guard, "prepare", lambda *_: prepared)
    monkeypatch.setattr(s, "_inputs", lambda *a: _matrix())
    monkeypatch.setattr(s.ep, "_origin", dict)
    monkeypatch.setattr(s.exp, "outside", lambda x: x)

    def grid(data, plan, split, n, cases, base, waves):
        k = labels.OFF
        wrong = {k: {"stages": ["endpoint"]}} if n == 9 else {}
        return (
            cases,
            base,
            base,
            {k: {}},
            {k: None},
            {k: None},
            {key: list(v) for key, v in wrong.items()},
        ), dict(disagreements=wrong)

    def aggregate(cases, *parts):
        return dict(n=len(cases), discordant=len(parts[-1]))

    monkeypatch.setattr(s, "_four", grid)
    monkeypatch.setattr(s.counts, "report", aggregate)
    return lambda **kw: s.compare(tmp_path, _index(), _index(), **kw)


def test_aggregate_never_relabels_a_disagreement_or_waives_a_veto(
    monkeypatch, tmp_path
):
    seen = []
    summary = _fake(monkeypatch, tmp_path)(progress=lambda stem, n: seen.append(stem))
    assert len(seen) == len(summary["captures"]) == 3
    assert summary["discordant"] == 1 and summary["disagreements"] == {"stages": 1}
    assert summary["panels"]["cooldown"]["total"] == {"n": 1, "discordant": 1}
    assert (
        not summary["independent_validation"]
        and not summary["physical_actions_measured"]
    )
    assert summary["synthetic_only"] and not summary["production_authorized_by_report"]
    assert (
        summary["external_veto"] == ["prior"] and not summary["supersedes_prior_vetoes"]
    )


@pytest.mark.parametrize("scope", ["source", "inventory", "snapshots"])
def test_revalidation_at_exit(monkeypatch, tmp_path, scope):
    call = _fake(monkeypatch, tmp_path)

    def change(*a):
        if scope == "source":
            monkeypatch.setattr(s, "_source", dict)
        if scope == "inventory":
            monkeypatch.setattr(s, "_inputs", lambda *a: {})
        if scope == "snapshots":
            monkeypatch.setattr(s.ep.ssl_guard, "prepare", lambda *_: None)

    with pytest.raises(Invalid, match="^hx913_drift$"):
        call(progress=change)


def test_internal_exceptions_are_visible(monkeypatch, tmp_path):
    def bug(*_):
        raise ValueError("bug")

    call = _fake(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="^bug$"):
        call(progress=bug)


def test_combine_three_splits_without_counting_repetitions(monkeypatch, tmp_path):
    import test_temporal_diagnostics_counts as data

    keys = {"tune": data.OFF, "guard": data.NEG, "holdout": data.VAR}
    splits = []
    for split, key in keys.items():
        cases, base, *_ = data._grid(key)
        snapshots = dict.fromkeys((*s.ep.MODES, "original"), base)
        splits.append((split, encode([cases, snapshots, {key: "sha"}])))
    monkeypatch.setattr(s.ep, "SPLITS", dict.fromkeys(keys, 1))
    monkeypatch.setattr(s.ep, "_waveforms", lambda *_: {})

    def read(_, plan, split, count, *__):
        block = data._grid(keys[split])
        disputed = split == "guard" and count == 3
        if disputed:
            block[-1][keys[split]] = ["inverse", "stages"]
        return block, dict(
            disagreements={
                keys[split]: dict(inverse=["clips_sha256"], stages=["terminal"])
            }
            if disputed
            else {}
        )

    monkeypatch.setattr(s, "_four", read)
    groups, proof, conflicts = s._panels(
        tmp_path, {}, dict.fromkeys(keys), SimpleNamespace(splits=tuple(splits)), None
    )
    assert len(proof) == 9 and conflicts == {"inverse": 1, "stages": 1}
    for name in s.ep.MODES:
        all_rows = groups[name]["total"]["all"]
        assert all_rows["n"] == all_rows["absent_n"] == 3
        assert all_rows["total"]["receipt"]["n"] == (2 if name == "strict" else 3)
        assert groups[name]["total"]["f02"]["total"]["receipt"]["n"] == 2
        assert groups[name]["total"]["controls"]["discordant"] == int(name == "strict")


@pytest.mark.parametrize("a,b", [({"a": 1}, {"a": 1, "b": 1}), ({"a": 1}, {})])
def test_inconsistent_comparison_schema_fails_in_both_directions(a, b):
    with pytest.raises(Invalid, match="^hx913_fields$"):
        s._changes(a, b)


def test_four_collections_use_their_own_seals_and_verifier(monkeypatch, tmp_path):
    visits = []

    def reader(kind):
        def collect(root, name, pin):
            visits.append((kind, name))
            assert root == tmp_path and name.startswith(kind) and pin == name + "0"
            return {root / name / "commit": pin}

        return collect

    monkeypatch.setattr(s.ep.files, "inventory", reader("baseline"))
    monkeypatch.setattr(s.diag, "inventory", reader("diagnostic"))
    campaigns = _index()
    pins = {k: {j: v + "0" for j, v in c.items()} for k, c in campaigns.items()}
    result = s._inputs(tmp_path, campaigns, pins)
    assert len(visits) == len(set(visits)) == len(result) == 4
    for (kind, d), (folder, inventory) in result.items():
        assert folder == tmp_path / campaigns[kind][d]
        assert inventory == {folder / "commit": pins[kind][d]}


def test_an_empty_comparison_cannot_certify_a_nonempty_schedule(monkeypatch):
    _replay(monkeypatch, lambda *a: None)
    ticks = {labels.OFF: 44}
    monkeypatch.setattr(s.ep, "_capture", lambda *_: ({}, ticks, {}))
    monkeypatch.setattr(s.diag, "capture", lambda *_: ({}, ticks, {}, {}))
    with pytest.raises(Invalid, match="^hx913_schedule_rows$"):
        s._four(_matrix(), b"tune", "tune", 0, ticks, ticks, {})
