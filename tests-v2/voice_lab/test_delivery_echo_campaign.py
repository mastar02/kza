"""Exercise all six FJ2 batches using synthetic wire fixtures and the real scoring path."""

from copy import deepcopy

import pytest

import delivery_echo_run as run
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_echo as source
import test_delivery_echo_receipts as judge

archive, campaign, sealed = source.archive, source.campaign, source.sealed


def test_complete_duplicate_order_and_input_seals(monkeypatch, sealed):
    data = run.inputs.load(source.ROOT)
    cases, _, baseline, items = data
    monkeypatch.setattr(run, "CASES", sha(encode(cases)))
    monkeypatch.setattr(run, "INVENTORY", sha(encode(list(items.items()))))
    monkeypatch.setattr(run.inputs, "load", lambda _: data)
    assert run._load(source.ROOT) == data
    deliveries = [k for k in items if items[k]]
    assert len(deliveries) == 312
    key = deliveries[0]
    monkeypatch.setattr(run, "_target", lambda *_: ({"git": "x"}, 27))
    expected = {}
    for model in run.MODELS:
        for k in deliveries:
            p = run.payload(cases[k], baseline[k], items[k], model)
            _, _, row = judge._attempt(
                {0: cases[k]}, cases[k]["goal"], cases[k]["initial"], p["kind"], model
            )
            row["command_tail"] = p["command_tail"]
            judge._seal(cases[k], p, row)
            expected[p["key"]] = (k, row)
    schedules = []

    def fake(root, binary, stamp, body):
        assert root == source.ROOT and stamp == 27
        batch = [run.stage.record(line, "wire") for line in body.splitlines()]
        schedules.append([(p["model"], expected[p["key"]][0]) for p in batch])
        return b"".join(encode(expected[p["key"]][1]) for p in batch)

    monkeypatch.setattr(run, "execute", fake)
    args = source.ROOT, "binary", "pin", False
    full = run._files(*args, None)
    assert schedules == [
        [(m, k) for k in seq]
        for m in run.MODELS
        for seq in (deliveries, deliveries[::-1])
    ]
    assert run._files(*args, full) == full and len(schedules) == 6
    tables = run.stage.record(full[run.TABLE], "report")
    assert len(tables["models"]) == 3
    for m in tables["models"].values():
        assert m["discordance"]["all"]["different"] == 0
        assert m["forward"]["all"]["absent"] == 892
        assert m["forward"]["all"]["delivered"] == 312
    swapped = full | {"turn_on-forward.jsonl": full["turn_off-forward.jsonl"]}
    with pytest.raises(Invalid, match="ft63_row"):
        run._files(*args, swapped)
    # The second inventory must bind all content, even fields not used
    # in the POSIX runner. Try a score, a label and a missing delivery.
    for index in range(4):
        other = list(data)
        other[index] = dict(data[index])
        other[index][key] = dict(deepcopy(data[index][key]), changed=True)
        copies = iter([data, tuple(other)])
        monkeypatch.setattr(run.inputs, "load", lambda _, it=copies: next(it))
        assert run._load(source.ROOT) == data
        with pytest.raises(Invalid, match="ft63_inventory"):
            run._load(source.ROOT)
    before = iter([({"git": "x"}, 27), ({"git": "y"}, 27)])
    monkeypatch.setattr(run.inputs, "load", lambda _: data)
    monkeypatch.setattr(run, "_target", lambda *_: next(before))
    with pytest.raises(Invalid, match="ft63_drift"):
        run._files(*args, full)
