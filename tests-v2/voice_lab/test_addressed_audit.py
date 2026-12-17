"""Independent BA15-F audit, disposable simulated receipts only."""

from copy import deepcopy
import json
import pytest

import addressed_audit as audit
from experiment import Invalid
from hybrid_run import encode, sha
from test_addressed_matrix import example as example, house as house


def test_both_observations_of_every_condition_are_rechecked(house, monkeypatch):  # noqa: F811
    monkeypatch.setattr(audit.matrix.effects, "summarize", house.real_score)
    pin = house.run()
    data = house.index.read_bytes()
    assert sha(data) == pin
    report = json.loads(data)
    for i in (1, 2):
        assert len(house.calls) == 72
        if i == 1:
            output = audit._columns(house.index.parent, report, house.batch)
            assert sum(len(g) for g in output.values()) == 12
            assert all(
                p["reverse"] is None for g in output.values() for p in g.values()
            )
            rows = output["on_off"]["silent"]["forward"]["arms"]
            assert rows["current"]["local_off"]["stages"]["first_full_hit"] == 1
            assert rows["veto"]["local_off"]["stages"]["first_full_hit"] == 2
            assert b"synthetic-canary" not in encode(output)
            assert b"blind-" not in encode(output)
            assert b"Nexa" not in encode(output)
        else:
            *_, tail = report["schedule"]
            with (house.index.parent / tail).open("ab") as dest:
                dest.write(b" ")
            with pytest.raises(Invalid):
                audit._columns(house.index.parent, report, house.batch)
    assert len(house.calls) == 72


def test_reconciliation_covers_every_common_group_and_strict_counts():
    whole = dict(
        waves=1152,
        profile="silent",
        initial="on_off",
        arms={
            a: dict(actions=dict(n=160, first_full_hit=1), controls=dict(n=960, post=0))
            for a in audit.matrix.ARMS
        },
    )
    separate = deepcopy(whole)
    separate["arms"] = {
        a: {
            k: dict(
                n=v["n"],
                observed={field: n for field, n in v.items() if field != "n"}
                | {"extra": 0},
            )
            for k, v in groups.items()
        }
        for a, groups in whole["arms"].items()
    }
    audit.reconcile(separate, whole)
    for key, x in (("post", False), ("post", 1), ("n", 959)):
        replica = deepcopy(whole)
        replica["arms"]["veto"]["controls"][key] = x
        with pytest.raises(Invalid, match="ba15f_counts"):
            audit.reconcile(separate, replica)
    whole["profile"] = "other"
    with pytest.raises(Invalid, match="ba15f_condition"):
        audit.reconcile(separate, whole)


@pytest.mark.parametrize(
    "bad",
    [
        ["51", "a" * 64, "b" * 64],
        ["50", "a" * 64, "c" * 63],
        ["49", "A" * 64, "a" * 64],
        ["50", "a" * 64, "b" * 64, "--verify", "c" * 64, "--verify", "d" * 64],
    ],
)
def test_no_alternative_inputs(bad):
    with pytest.raises((Invalid, SystemExit)):
        audit.options(["/tmp", *bad])


def test_audit_never_overwrites_or_uses_existing_output_without_an_external_pin(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve() / "test"
    root.mkdir(mode=0o700)
    values = [str(root), "49", "a" * 64, "b" * 64]
    data = encode(dict(measurements={"example": 1}))
    monkeypatch.setattr(audit, "build", lambda args: data)
    pin = audit.execute(audit.options(values))
    assert pin == sha(data)
    with pytest.raises(Invalid, match="ba15f_exists"):
        audit.execute(audit.options(values))
    args = audit.options([*values, "--verify", pin])
    assert audit.execute(args) == pin
    with pytest.raises(Invalid, match="ba15f_pin"):
        audit.execute(audit.options([*values, "--verify", "0" * 64]))
    index = root / "ba15-audit-49" / "index.json"
    index.write_bytes(data + b" ")
    with pytest.raises(Invalid):
        audit.execute(args)
    index.write_bytes(data)
    (index.parent / "other").touch()
    with pytest.raises(Invalid):
        audit.execute(args)
