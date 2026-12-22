"""WK265. Reverse order, input guards and post-measurement replay."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import segmental_name as model
import segmental_transfer as t
from test_segmental_name import MISTYPED_HOLDS


def evidence():
    groups = {}
    for name, n in t.ev.SIZES.items():
        row = dict(
            cases=n,
            synthetic_only=True,
            production_authorized_by_report=False,
            results_sha256="a" * 64,
            blockers={arm: [] for arm in t.ARMS},
        )
        groups[name] = row
        if name == "reserve":
            row["blockers"] = []
        elif name == "ba1":
            row["splits"] = {
                k: dict(requests=dict(p12=dict(timely=v)))
                for k, v in (("tune", 98), ("holdout", 90))
            }
        else:
            row["summary"] = dict(
                arms=dict(p12=dict(timely_requests=100 if name == "hf2" else 38))
            )
    return dict(
        training={"threshold": 4},
        margins={k: "b" * 64 for k in t.ev.SIZES},
        groups=groups,
        overlap=dict(veto=False),
    )


def costs():
    return {
        o: dict(
            fit_ns=12,
            process_peak_kib=50,
            groups={
                k: dict(
                    wave=t.ev._clock([500_000_000, 80_000_000, 1]),
                    first_block=t.ev._clock([6, 7]),
                    slow=False,
                )
                for k in t.ev.SIZES
            },
        )
        for o in t.ORDERS
    }


@pytest.mark.parametrize("source", [t.alignment.fit.model, model, t.ev])
@pytest.mark.parametrize("bad", MISTYPED_HOLDS)
def test_fit_refuses_equal_but_mistyped_reserve_before_loading(
    monkeypatch, source, bad
):
    assert bad == source.HOLD
    monkeypatch.setattr(source, "HOLD", bad)
    loads = []

    def load(*args):
        loads.append(args)
        return (), [], dict(aligned=3240)

    monkeypatch.setattr(t.alignment, "load", load)
    monkeypatch.setattr(t.ev, "partition", lambda *_: pytest.fail("partitioned"))
    monkeypatch.setattr(model, "fit", lambda *_: pytest.fail("trained"))
    with pytest.raises(Invalid, match="^wk265_origin$"):
        t._fit(None)
    assert not loads


def test_only_the_original_groups_reach_partition(monkeypatch):
    monkeypatch.setattr(t.alignment, "load", lambda *_: ((), [], dict(aligned=3240)))
    # The correct split reaches the real partition guard on the empty fixture.
    with pytest.raises(Invalid, match="^wk265_alignment$"):
        t._fit(None)
    for source in (t.alignment.fit.model, model, t.ev):
        monkeypatch.setattr(source, "HOLD", (1, 7, 14, 21, 28, 35))
    with pytest.raises(Invalid, match="^wk265_origin$"):
        t._fit(None)


def test_force_all_reserves_and_only_first_pass_controls():
    e = evidence()

    def verdict():
        return t._summary({}, e, deepcopy(e), costs())

    assert not any(verdict()["discard"].values())
    assert verdict()["production_authorized_by_report"] is False
    e["groups"]["ba1"]["blockers"]["union"].append("new_control")
    assert verdict()["discard"] == dict(segmental=False, union=True)
    e["overlap"]["veto"] = True
    assert all(verdict()["discard"].values())
    e["overlap"]["veto"] = False
    e["groups"]["reserve"]["blockers"].append("control")
    assert all(verdict()["discard"].values())


@pytest.mark.parametrize("order", t.ORDERS)
@pytest.mark.parametrize("clock", ["wave", "first_block"])
def test_one_ns_over_budget_even_in_reverse(order, clock):
    c = costs()
    row = c[order]["groups"]["wn4"]
    row[clock] = t.ev._clock([1, 80_000_001])
    with pytest.raises(Invalid, match="wk265_slow"):
        t._summary({}, evidence(), evidence(), c)
    row["slow"] = True
    summary = t._summary({}, evidence(), evidence(), c)
    assert summary["slow"][order] == ["wn4"]
    assert all(summary["discard"].values())


@pytest.mark.parametrize("bad", [True, 0, -1, 0.1, 2**63])
def test_strict_clock_order_and_types(bad):
    c = costs()
    c["forward"]["groups"]["ba1"]["wave"]["warm_ns"]["50"] = bad
    with pytest.raises(Invalid, match="wk265_times"):
        t._summary({}, evidence(), evidence(), c)


@pytest.mark.parametrize("which", ["training", "margins", "groups", "overlap"])
def test_identical_totals_cannot_hide_drift(which):
    a, b = evidence(), evidence()
    b[which]["different"] = 1
    with pytest.raises(Invalid, match="wk265_reversal"):
        t._summary({}, a, b, costs())


@pytest.mark.parametrize(
    "bad",
    [
        lambda x: x["groups"]["wn4"].update(cases=383),
        lambda x: x["groups"]["hf2"]["summary"]["arms"]["p12"].update(
            timely_requests=101
        ),
        lambda x: x["groups"]["ba1"]["splits"]["holdout"]["requests"]["p12"].update(
            timely=91
        ),
        lambda x: x["groups"]["hf2"].update(synthetic_only=1),
        lambda x: x["groups"]["reserve"].update(production_authorized_by_report=True),
        lambda x: x["groups"]["ba1"].update(results_sha256="wrong"),
        lambda x: x["groups"]["wn4"]["blockers"].pop("union"),
        lambda x: x["groups"]["reserve"].update(blockers=["new", "new"]),
        lambda x: x["margins"].pop("wn4"),
    ],
)
def test_same_bad_inventory_in_both_directions(bad):
    a = evidence()
    bad(a)
    with pytest.raises(Invalid):
        t._summary({}, a, deepcopy(a), costs())


def test_replay_reconstructs_both_traversals_and_preserves_measured_cost(
    tmp_path, monkeypatch
):
    tmp_path.chmod(0o700)
    monkeypatch.setattr(t, "_scope", lambda root: {"fixed": True})
    seen = []

    def run(root, reverse):
        seen.append(reverse)
        stamp = costs()["reverse" if reverse else "forward"]
        stamp["fit_ns"] = len(seen)
        return evidence(), stamp

    monkeypatch.setattr(t, "_pass", run)
    pin = t.run(tmp_path)
    assert t.run(tmp_path, pin) == pin and seen == [False, True] * 2
    with pytest.raises(Invalid, match="wk265_exists"):
        t.run(tmp_path)
    file = tmp_path / t.OUT / t.FILE
    doc = t.stage.record(file.read_bytes(), "test")
    doc["evidence"]["training"]["threshold"] = 3
    body = encode(doc)
    file.write_bytes(body)
    with pytest.raises(Invalid, match="wk265_replay"):
        t.run(tmp_path, sha(body))
    assert file.read_bytes() == body
    (tmp_path / t.OUT / "extra").touch()
    with pytest.raises(Invalid, match="wk265_path"):
        t.run(tmp_path, sha(body))


def test_broken_prefix_does_not_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "_scope", lambda root: {"fixed": True})

    def compute(root, reverse):
        e = evidence()
        if reverse:
            e["margins"]["hf2"] = "c" * 64
        return e, costs()["forward"]

    monkeypatch.setattr(t, "_pass", compute)
    with pytest.raises(Invalid, match="wk265_reversal"):
        t.run(tmp_path)
    assert not (tmp_path / t.OUT).exists()
