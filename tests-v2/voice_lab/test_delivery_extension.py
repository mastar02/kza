"""Ensure the follow-on study reproduces each acquisition before reporting."""

from copy import deepcopy
import json
from unittest.mock import patch

import pytest

import delivery_extension as x
import delivery_project as d
from experiment import Invalid
from hybrid_run import sha
from test_delivery_project import make, scenario


@pytest.fixture
def fixed(tmp_path, monkeypatch):
    return scenario(tmp_path, monkeypatch)


def sample():
    plans = {}
    overlays = {}
    workloads = {}
    counts = dict(n=4, quiet=3, ordinary_quiet=2)
    groups = {
        "request": 222,
        "control": 982,
        "all": 1204,
        "holdout_request": 120,
        "holdout_control": 160,
    }
    for profile in ("short", "pause"):
        plans[profile] = {
            k: {
                t: dict(qualified=n, light_change=n)
                for t, n in (("closed", 4), ("quiet", 3), ("regular", 2))
            }
            for k in x.POP
        }
        overlays[profile] = {
            k: dict(scheduled=n, qualified=counts.copy(), change=counts.copy())
            for k, n in x.POP.items()
        }
        workloads[profile] = {
            k: dict(
                waves=n,
                first={"any": dict(calls=n)},
                later={"any": dict(calls=5)},
                all={"any": dict(calls=n + 5)},
                absent=0,
                conditional=dict.fromkeys(x.p.readers.NAMES, 0),
            )
            for k, n in groups.items()
        }
    base = dict.fromkeys(("ledger", "baseline", "tails", "timing", "outcomes"), 0)

    def arms(template):
        return {
            arm: {side: deepcopy(template) for side in x.SIDES}
            for arm in x.arms(x.p.readers.NAMES)
        }

    a = dict(
        **base,
        arms=arms(plans),
        schema="nexa-synthetic-ft61b-v1",
        repeats_are_independent=False,
        native_outcomes=42,
        cohorts={k: dict(n=n) for k, n in x.POP.items()},
    )
    w = dict(schema="nexa-synthetic-ft61v-v1", rooms=[1, 2, 3, 4], views=workloads)
    return dict(agreement=a, workload=w, projection=dict(outcomes=42)), dict(
        **base, arms=arms(overlays)
    )


@pytest.mark.parametrize(
    "change",
    [
        "population",
        "peer",
        "support",
        "denial",
        "time",
        "work",
        "later",
        "engine",
        "order",
        "agreement",
    ],
)
def test_do_not_borrow_counts_across_views_or_arms(change):
    tables, overlay = sample()
    x.check(tables, overlay)
    a = tables["agreement"]
    workload = tables["workload"]["views"]["pause"]["control"]
    record = a["arms"]["nano+turbo"]
    if change == "population":
        a["cohorts"]["missed"]["n"] += 1
    if change == "peer":
        a["native_outcomes"] = 0
    if change == "time":
        a["timing"] = None
    if change == "work":
        workload["absent"] = 1
    if change == "later":
        workload["later"]["any"]["calls"] = 4
    if change == "engine":
        del workload["conditional"]["nano"]
    if change == "support":
        record["reverse"]["short"]["request"]["regular"]["qualified"] += 1
    if change == "denial":
        record["forward"]["pause"]["control"]["quiet"]["light_change"] += 1
    if change == "order":
        del record["reverse"]
    if change == "agreement":
        del a["arms"]["nano+turbo"]
    with pytest.raises(Invalid):
        x.check(tables, overlay)


def supplement(*args, extend=False):
    m = make(args[-1])
    if extend:
        m.update(workload=dict(**x.p.POLICY), agreement=dict(**x.p.POLICY))
    return m


def test_studies_are_independently_immutable(fixed):
    root, binary, parent, readers = fixed
    old = d.run(*fixed)
    base = root / "ft59-projection"
    body = (base / "index.json").read_bytes()
    m = x.previous(root, old, parent, readers)
    assert m["inputs"]
    with patch.object(d, "_score", side_effect=supplement):
        pin = d.run(*fixed, extend=old)
        assert pin != old and d.run(*fixed, extend=old, verify=pin) == pin
        out = root / "ft61-projection"
        current = json.loads((out / "index.json").read_bytes())
        assert current["previous"] == old and current["parent"] == parent
        assert len(current["files"]) == 5
        assert (base / "index.json").read_bytes() == body
        with pytest.raises(Invalid):
            d.run(*fixed, extend=old)
        with pytest.raises(Invalid):
            d.run(*fixed, extend=old, verify=old)
        with pytest.raises(Invalid):
            d.run(*fixed, verify=pin)


@pytest.mark.parametrize(
    "bad", ["parent", "pin", "readers", "bad_file", "extra", "flag", "type", "previous"]
)
def test_mixed_prior_report_is_never_scored(fixed, bad):
    root, binary, parent, readers = fixed
    old = d.run(*fixed)
    out = root / "ft59-projection"
    if bad == "parent":
        parent = "b" * 64
    if bad == "pin":
        old = "3" * 64
    if bad == "readers":
        readers["q17"] = "c" * 64
    if bad == "bad_file":
        (out / "words.json").write_bytes(b"{}")
    if bad == "extra":
        (out / "other").touch()
    if bad == "type":
        old = 0
    if bad == "previous":
        old = "0" * 63
    if bad == "flag":
        f = out / "index.json"
        m = json.loads(f.read_bytes())
        m["independent_validation"] = 0
        f.write_bytes(d.encode(m))
        old = sha(f.read_bytes())
    with patch.object(d.p.router, "_target") as target, pytest.raises(Invalid):
        d.run(root, binary, parent, readers, extend=old)
    target.assert_not_called()
    assert not (root / "ft61-projection").exists()


@pytest.mark.parametrize("bad", ["words", "fence", "projection", "inputs"])
def test_recompute_prior_tables_even_for_pinned_directory(fixed, bad):
    old = d.run(*fixed)

    def altered(*args, extend):
        t = supplement(*args, extend=extend)
        if bad != "inputs":
            t[bad]["extra"] = 0
        return t

    with patch.object(d, "_score", side_effect=altered):
        if bad == "inputs":
            m = d._parent(fixed[0], fixed[2])
            assert m["files"]
            with (
                patch.object(
                    d,
                    "_schedule",
                    return_value=([3], dict.fromkeys(x.p.readers.NAMES, None)),
                ),
                pytest.raises(Invalid, match="ft61_reproduction"),
            ):
                d.run(*fixed, extend=old)
        else:
            with pytest.raises(Invalid, match="ft61_reproduction"):
                d.run(*fixed, extend=old)
    assert not (fixed[0] / "ft61-projection").exists()
