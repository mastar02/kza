"""Inert runner tests. No worker, real recording or network."""

import pytest

import ct2_delivery_run as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_delivery_effects as synthetic

campaign, archive, sealed = synthetic.campaign, synthetic.archive, synthetic.sealed
distinct_waves, recorded = synthetic.distinct_waves, synthetic.recorded
samples, prepared = synthetic.samples, synthetic.prepared
experiment, report = synthetic.experiment, synthetic.report


def test_new_batches_reproduce_all_ten_witnesses(experiment):
    data, joined, _ = experiment
    keys = data[0]
    _, earlier = lab.reference._batches(data)
    before = sha(encode((data, joined)))
    for order in lab.ORDERS:
        sequence = keys if order == "forward" else keys[::-1]
        controls = {}
        for view in lab.VIEWS:
            payloads, body = lab._batch(data, joined, order, view)
            assert list(payloads) == sequence
            if view in lab.NATIVE:
                assert (payloads, body) == earlier[order, view][1:]
            for k, payload in payloads.items():
                if view == "original":
                    controls[k] = payload
                else:
                    assert payload == controls[k] | dict(
                        key=payload["key"],
                        command_tail=data[4][order][k],
                        reads=[joined[order][k][view]],
                    )
                assert len(payload["reads"]) == 1
                assert payload["model"] == "silent"
        with pytest.raises(Invalid, match="wt127_view"):
            lab._batch(data, joined, order, "left165")
    assert before == sha(encode((data, joined)))


def test_refuse_drift_before_execution_or_scoring(experiment, monkeypatch):
    data, joined, _ = experiment
    o, v = "forward", "base"
    key = o, v
    _, body = lab._batch(data, joined, o, v)
    called = []

    def execute(*args):
        assert args[-1] == body
        called.append("run")
        return b"receipt"

    def evaluate(*args):
        assert args[0] == b"receipt"
        called.append("score")
        return "ok"

    monkeypatch.setattr(lab.echo, "execute", execute)
    monkeypatch.setattr(lab.echo, "evaluate", evaluate)

    def run(a, b):
        return lab._witness(None, None, None, data, joined, {key: (a, b)}, o, v)

    with pytest.raises(Invalid, match="wt127_input"):
        run(body + b" ", b"receipt")
    assert called == []
    with pytest.raises(Invalid, match="wt127_output"):
        run(body, b"receiptX")
    assert called == ["run"]
    assert run(body, b"receipt") == (
        {"input": sha(body), "output": sha(b"receipt")},
        "ok",
    )
    assert called == ["run", "run", "score"]


def test_recheck_every_population_and_scope(report, monkeypatch):
    lab._totals(report)
    for flag in (
        "production_authorized_by_report",
        "physical_actions_measured",
        "independent_validation",
        "ct2_eos_measured",
        "greedy_scores_measured",
    ):
        with pytest.raises(Invalid, match="wt127_scope"):
            lab._totals(report | {flag: True})
    with pytest.raises(Invalid, match="wt127_scope"):
        lab._totals(report | {"schema": "other"})
    with pytest.raises(Invalid, match="wt127_counts"):
        lab._totals(report | {"waves": 1204.0})
    with monkeypatch.context() as patch:
        patch.delitem(report["groups"], "request_partial")
        with pytest.raises(Invalid, match="wt127_counts"):
            lab._totals(report)
    for key in (
        "off_literal",
        "request",
        "control",
        "all",
        "request_partial",
        "holdout_control",
    ):
        cell = report["groups"][key]
        for obj, field in (
            (cell, "absent"),
            (cell, "partial"),
            (cell["views"]["wla2_full"]["reverse"]["score"], "n"),
            (cell["views"]["wla2_full"]["across_orders"]["score"], "n"),
        ):
            with monkeypatch.context() as patch:
                patch.setitem(obj, field, obj[field] + 1)
                with pytest.raises(Invalid, match="wt127_counts"):
                    lab._totals(report)


def _virtual_grid(experiment, monkeypatch):
    data, joined, results = experiment
    inputs, batches = lab.reference._batches(data)
    target = {"git": lab.PRODUCER, "binary": lab.BINARY, "test": lab.echo.TEST}
    docs = {}
    for (order, v), (name, _, _) in batches.items():
        docs[name] = encode(dict(view=[order, v]))
    docs[lab.reference.INDEX] = encode(
        dict(
            source=target,
            inputs=inputs,
            model="silent",
            synthetic_only=True,
            probes=lab.reference.TAILS,
            n=len(data[0]),
        )
    )
    docs[lab.reference.control.TABLE] = encode({"rows": len(docs)})
    monkeypatch.setattr(lab, "GOLD_TABLE", sha(docs[lab.reference.control.TABLE]))
    monkeypatch.setattr(
        lab.reference, "_stored", lambda p, s: docs if s == lab.GOLD else None
    )
    monkeypatch.setattr(lab.reference, "_load", lambda root: data)
    monkeypatch.setattr(lab.reference, "_score", lambda d, s: {"rows": len(s) + 1})

    def evaluate(raw, cases, payloads):
        o, v = lab.store.record(raw, "mock")["view"]
        assert list(payloads) == list(results[o, "native"])
        return results.get((o, v), results[o, "native"])

    monkeypatch.setattr(lab.echo, "evaluate", evaluate)
    return target, docs


def test_authenticate_all_sixteen_stored_batches_and_scores(
    experiment, tmp_path, monkeypatch
):
    target, docs = _virtual_grid(experiment, monkeypatch)
    data, anchors = lab._grid(tmp_path, target)
    assert data is experiment[0] and len(anchors) == 10
    for (o, v), (_, raw) in anchors.items():
        assert raw == encode(dict(view=[o, v]))
    with pytest.raises(Invalid, match="wt127_anchor"):
        lab._grid(tmp_path, target | dict(test="other"))
    old = docs[lab.reference.INDEX]
    index = lab.store.record(old, "mock")
    index["inputs"]["reverse-wla1.jsonl"] = "e" * 64
    docs[lab.reference.INDEX] = encode(index)
    with pytest.raises(Invalid, match="wt127_anchor"):
        lab._grid(tmp_path, target)
    docs[lab.reference.INDEX] = old
    docs[lab.reference.control.TABLE] += b" "
    with pytest.raises(Invalid, match="wt127_gold_table"):
        lab._grid(tmp_path, target)


def test_measure_all_arms_and_fail_closed_after_input_swaps(
    experiment, sealed, tmp_path, monkeypatch
):
    data, joined, results = experiment
    target, docs = _virtual_grid(experiment, monkeypatch)
    stamp = object()
    source = {"echo": target}
    monkeypatch.setattr(lab, "_source", lambda *args: (source, (1, 2), stamp))
    keys, (cases, ledger, *_), *_ = data
    slots = [(case, None, None) for case in cases.values()]
    layout = [
        dict(
            native=None
            if e is None
            else dict(start=e["begin"], end=e["end"], key=e["key"], closed=None)
        )
        for e in ledger.values()
    ]
    pcm = sealed.pcm
    inventory = slots, pcm, layout, {}
    scope = 1, {"suite": "ba1"}
    columns = {"slots": 1204}
    monkeypatch.setattr(lab, "_inventory", lambda root: (scope, columns, inventory))
    monkeypatch.setattr(lab.reader, "_columns", lambda *args: columns)
    monkeypatch.setattr(lab.reader, "_scope", lambda *args: scope)
    # Only FT82's miniature geometry is below the WT102 frame minimum.
    # Exercise the actual position binding, six tape validators and join.
    monkeypatch.setattr(lab.binding.outcome, "_grid", lambda *args: [])
    pins = lab.report._pins([sha(encode(i)) for i in range(6)])
    tapes = {o: {} for o in lab.ORDERS}
    assert list(pcm) == [ledger[k]["key"] for k in keys]
    for o, a in pins:
        tapes[o][a] = [
            dict(
                key=ledger[k]["key"],
                samples=pcm[ledger[k]["key"]].size,
                worker_ms=0,
                wall_ns=1,
                cpu_ns=0,
                **joined[o][k][a + "_full"],
            )
            for k in (keys if o == "forward" else keys[::-1])
        ]
    stamps = list(pins.values())
    monkeypatch.setattr(lab.report, "_tapes", lambda *args: (stamps, tapes, tapes))
    monkeypatch.setattr(lab.evidence, "_sealed", lambda folder, pin: (pin, b""))
    binary = tmp_path / "test"

    def run(pins, sequence):
        order = iter(sequence)

        def execute(root, b, s, body):
            assert b == binary and stamp is s and root == tmp_path
            o, v = next(order)
            assert lab._batch(data, joined, o, v)[1] == body
            return encode(dict(view=[o, v]))

        monkeypatch.setattr(lab.echo, "execute", execute)
        summary = lab._exercise(tmp_path, None, binary, pins)
        assert next(order, None) is None
        return summary

    check = run(None, [("forward", "native")])
    assert check["preflight"] and "results" not in check
    actual = run(pins, list(results))
    assert len(actual["inputs"]) == 6 and len(actual["receipts"]) == 22
    assert actual["results"]["delivered"] == 312
    assert synthetic.CANARY.encode() not in encode(actual)
    with monkeypatch.context() as patch:
        patch.setitem(tapes, "reverse", dict(reversed(tapes["reverse"].items())))
        with pytest.raises(Invalid, match="wt127i_arms"):
            run(pins, [])
    with monkeypatch.context() as patch:
        second = tapes["forward"]["base"][1]
        patch.setitem(second, "key", tapes["forward"]["base"][0]["key"])
        with pytest.raises(Invalid, match="wt102_row"):
            run(pins, [])
    with monkeypatch.context() as patch:
        pair = iter([(source, (1, 2), stamp), (source, (1, 3), stamp)])
        patch.setattr(lab, "_source", lambda *args: next(pair))
        with pytest.raises(Invalid, match="wt127_drift"):
            run(None, [("forward", "native")])
    with monkeypatch.context() as patch:
        patch.setattr(lab.reader, "_scope", lambda *args: (2, scope[1]))
        with pytest.raises(Invalid, match="wt127_drift"):
            run(None, [("forward", "native")])
    # Replacing a tape must be fatal even if all counts happen to match.
    stamps[2] = None
    with pytest.raises(Invalid, match="wt127_tape_drift"):
        run(pins, list(results))
