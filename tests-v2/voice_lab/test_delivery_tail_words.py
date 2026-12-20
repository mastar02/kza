"""FT82 tests with generated inputs, fake receipts and no ASR backend."""

import pytest
import delivery_tail_words as lab
from experiment import Invalid
from hybrid_run import sha, encode
import test_phase_effects as fx

campaign, archive, sealed = fx.campaign, fx.archive, fx.sealed
distinct_waves, recorded, samples = fx.distinct_waves, fx.recorded, fx.samples


def _probe(word):
    return dict(
        eligible=True, exact=True, first=word, first_error=None, delayed_poll=False
    )


@pytest.mark.parametrize("name", ("quiet", "continued", "unspecified"))
def test_observation_not_an_assumption(name):
    expected = "unknown" if name == "unspecified" else name
    assert lab._one_probe(_probe(name), dict(command_tail="unknown")) == expected
    assert lab._one_probe(_probe(name), dict(command_tail=expected)) == expected
    for prior in ("quiet", "continued"):
        if prior != expected:
            with pytest.raises(Invalid, match="ft82_known"):
                lab._one_probe(_probe(name), dict(command_tail=prior))


@pytest.mark.parametrize(
    "bad",
    [
        dict(eligible=False),
        dict(exact=False),
        dict(eligible=1),
        dict(first="failed"),
        dict(first=None),
        dict(first_error="timeout"),
        dict(delayed_poll=True),
        dict(delayed_poll=0),
    ],
)
def test_untrusted_probe_fails(bad):
    with pytest.raises(Invalid, match="ft82_probe"):
        lab._one_probe(_probe("quiet") | bad, dict(command_tail="unknown"))


def test_edits_preserve_recorded_scores_and_drop_truncation():
    read = fx.lab.source._read("original")
    reads = {a: [("nuevo", True), ("truncado", False)] for a in lab.ARMS}
    assert lab._edits(read, reads, 0) == {a: dict(read, text="nuevo") for a in lab.ARMS}
    assert lab._edits(read, reads, 1) == {a: dict(read, text="") for a in lab.ARMS}
    assert read == fx.lab.source._read("original")
    for bad in ((None, False), ("", 1), (False, True), ("x", None)):
        with pytest.raises(Invalid, match="ft82_truncation"):
            lab._edits(read, {**reads, "wla1": [bad]}, 0)


@pytest.fixture(scope="module")
def prepared(samples):
    cases, ledger, baseline, items, passes = samples[:5]
    keys, source, goals = lab.effects._inventory(*samples[:4])
    passes = {
        o: {k: group | dict(native=items[k]["reads"][0]) for k, group in rows.items()}
        for o, rows in passes.items()
    }
    grid = cases, ledger, baseline, items, passes
    labels = {"ba1": list(cases.values())}
    layout = {
        "ba1": [
            {
                "native": dict(
                    start=x["begin"], end=x["end"], key=x["key"], closed=None
                )
                if x
                else None
            }
            for x in ledger.values()
        ]
    }
    known = list(dict.fromkeys(ledger[k]["key"] for k in keys))
    bank = known + [sha(encode(i)) for i in range(3388 - len(known))]
    assert len(set(bank)) == 3388
    arms = {o: {a: [(a + " " + o, True)] * 3388 for a in lab.ARMS} for o in lab.TAILS}
    material = labels, layout, None, bank, arms
    joined = lab._join(grid, material)
    states = {
        o: {
            k: (
                "quiet"
                if items[k]["command_tail"] == "unknown"
                else items[k]["command_tail"]
            )
            for k in keys
        }
        for o in lab.TAILS
    }
    refs = {}
    for o in lab.TAILS:
        order = keys if o == "forward" else keys[::-1]
        for v in lab.effects.VIEWS:
            rows = []
            for k in order:
                old = (
                    items[k]
                    if v == "original"
                    else dict(items[k], reads=[passes[o][k][v]])
                )
                rows.append(
                    lab.echo.payload(cases[k], baseline[k], old, lab.control.MODEL)
                )
            refs[f"{o}-{v}.jsonl"] = sha(lab.echo._batch(rows))
    return (keys, grid, source, goals, states, joined, {}, refs), material


@pytest.mark.parametrize(
    "mode",
    [
        "position",
        "keys",
        "absent",
        "start",
        "end",
        "wave",
        "close",
        "arm",
        "order",
        "native",
    ],
)
def test_cross_ledger_joins_fail_closed(prepared, mode):
    data, material = prepared
    keys, grid = data[:2]
    labels, layout, unused, bank, arms = material
    rows = list(layout["ba1"])
    grid = list(grid)
    i = list(grid[0]).index(keys[0])
    err = "ft82_order"
    if mode == "position":
        labels = {"ba1": labels["ba1"][::-1]}
    if mode == "keys":
        bank = [*bank[1:], bank[-1]]
    if mode == "absent":
        rows[next(j for j, row in enumerate(rows) if row["native"] is None)] = rows[i]
        err = "ft82_missing"
    if mode in ("start", "end", "wave", "close"):
        field = {"wave": "key", "close": "closed"}.get(mode, mode)
        rows[i] = dict(native=rows[i]["native"] | {field: False})
        err = "ft82_pcm"
    if mode == "arm":
        arms = arms | dict(reverse={})
    if mode == "order":
        arms = dict(reversed(arms.items()))
    if mode == "native":
        p = grid[4]
        grid[4] = p | dict(
            forward=p["forward"] | {keys[0]: p["forward"][keys[0]] | dict(native={})}
        )
        err = "ft82_native"
    with pytest.raises(Invalid, match=err):
        lab._join(grid, (labels, {"ba1": rows}, unused, bank, arms))


def test_batches_are_paired_and_reject_another_reference(prepared):
    data, _ = prepared
    keys, grid, _, _, states, joined, _, refs = data
    prior = sha(encode(data))
    hashes, batches = lab._batches(data)
    assert len(hashes) == len(batches) == 2 * len(lab.VIEWS)
    for (order, view), (name, payloads, body) in batches.items():
        assert list(payloads) == (keys if order == "forward" else keys[::-1])
        assert name == f"{order}-{view}.jsonl" and hashes[name] == sha(body)
        originals = batches[order, "original"][1]
        for k, p in payloads.items():
            if view == "original":
                assert p["command_tail"] == grid[3][k]["command_tail"]
                assert hashes[name] == refs[name]
            else:
                assert p["command_tail"] == states[order][k]
                assert p["reads"] == [joined[order][k][view]]
                assert p == originals[k] | dict(
                    key=p["key"], command_tail=states[order][k], reads=p["reads"]
                )
                if view in lab.ARMS:
                    assert p["reads"] == [
                        dict(originals[k]["reads"][0], text=view + " " + order)
                    ]
    assert prior == sha(encode(data))
    with pytest.raises(Invalid, match="ft82_anchor"):
        lab._batches((*data[:-1], refs | {"forward-left5.jsonl": "0" * 64}))


def test_scoring_does_not_rescue_absent_or_hide_exposure(prepared):
    data, _ = prepared
    keys, grid, _, _, states, joined, _, _ = data
    cases, ledger, baseline, items, _ = grid
    observed = {}
    for order in lab.TAILS:
        for view in lab.VIEWS:
            rows = {}
            for k in keys:
                item = items[k]
                if view != "original":
                    item = dict(
                        item,
                        command_tail=states[order][k],
                        reads=[joined[order][k][view]],
                    )
                rows[k] = fx.lab._trial(cases[k], baseline[k], item, item["reads"][0])
            observed[order, view] = rows
    result = lab._score(data, observed)
    assert result["synthetic_only"] and not result["independent_validation"]
    assert (
        not result["physical_actions_measured"]
        and not result["production_authorized_by_report"]
    )
    assert not result["greedy_scores_measured"] and result["text_only"] == list(
        lab.ARMS
    )
    groups = result["groups"]
    assert groups["all"]["scheduled"] == 1204
    assert groups["all"]["absent"] == 892
    assert groups["all"]["delivered"] == 312
    assert groups["request"]["delivered"] + groups["control"]["delivered"] == 312
    assert (
        groups["request"]["delivered"]
        == groups["action"]["delivered"] + groups["query_or_clarification"]["delivered"]
    )
    assert groups["all"]["coverage"] == sum(ledger[k]["complete"] for k in keys)
    for o in lab.TAILS:
        assert groups["all"]["added_observations"][o] == sum(
            items[k]["command_tail"] != states[o][k] for k in keys
        )
    for view, report in groups["all"]["views"].items():
        score = report["across_orders"]["score"]
        assert score["n"] == 312
        assert score["both_success"] <= min(
            report[o]["score"]["success"] for o in lab.TAILS
        )
        for k in (
            "exposure",
            "duplicate",
            "accidental",
            "unsafe_tail",
            "false_confirmation",
        ):
            assert score["any_" + k] >= max(report[o]["score"][k] for o in lab.TAILS)
    assert b"wla1 forward" not in encode(result)
    assert b"wla2 reverse" not in encode(result)


def test_load_proof_tape_as_ordered_pairs_not_an_index_object():
    ids = ["first", "other"]
    items = dict.fromkeys(ids, {"command_tail": "unknown"})
    tape = [["first", _probe("quiet")], ["other", _probe("unspecified")]]
    assert lab._probes(encode(tape), ids, items) == {
        "first": "quiet",
        "other": "unknown",
    }
    for raw in (
        encode(dict(tape)),
        encode(tape[::-1]),
        encode(tape[:1]),
        encode(tape[:1] * 2),
        encode([{"first": 1}, tape[1]]),
        encode([tape[0] + [0], tape[1]]),
        encode([["first", True], tape[1]]),
        b'[["first",{"a":1,"a":2}]]',
        b'[["first",{"a":1e999}]]',
        b'[],"extra":[]',
        encode(tape) + b" ",
        encode(tape).rstrip(),
        b"\xff",
    ):
        with pytest.raises(Invalid):
            lab._probes(raw, ids, items)
