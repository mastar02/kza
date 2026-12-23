"""HX940. Synthetic four-cell FT63 replay and attestation without a binary."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from temporal_reads_house import run
from temporal_reads_scripts import build
import test_temporal_reads_scripts as fixtures
from test_temporal_reads_simulator import _entry

population = fixtures.population
CALL = fixtures.CALL


@pytest.fixture
def inputs(population):
    bank, wla, nano = deepcopy(population)
    other = deepcopy((wla, nano))
    key = bank.rows[0][0]
    other[0][key]["text"] = "Invented reverse reading."
    other[1][key] = CALL
    return bank, dict(forward=(wla, nano), reverse=other)


def _executor(bank, columns):
    """Prepare valid FT63 wire rows before the caller can change the bank."""
    receipts = {}
    for pair in columns.values():
        plans, _, _ = build(bank, *pair)
        for plan in plans.values():
            for k, p in plan.values():
                _, row = _entry(bank.cases[k], p["kind"])
                line = encode(p)[:-1]
                receipts[line] = encode(dict(row, key=p["key"], input_sha256=sha(line)))

    def execute(body):
        return b"".join(receipts[line] for line in body.splitlines())

    return execute


def test_canonical_arms_and_orders_bind_every_batch_and_original_position(inputs):
    bank, columns = inputs
    before = deepcopy(inputs)
    execute = _executor(*inputs)
    sent = []

    def collect(body):
        sent.append(body)
        return execute(body)

    files, proof, results = run(*inputs, collect)
    assert inputs == before
    assert list(results) == list(proof["runs"]) == ["forward", "reverse"]
    assert proof["binding"] == bank.binding()
    assert proof["schema"] == "nexa-synthetic-hx940-v1"
    expected_names = []
    for order, pair in columns.items():
        assert proof["columns"][order] == {
            k: sha(encode(list(column.items())))
            for k, column in zip(("wla_sha256", "nano_sha256"), pair, strict=True)
        }
        plans, expected_reasons, expected_literals = build(bank, *pair)
        reasons, literals, outcomes = results[order]
        assert (reasons, literals) == (expected_reasons, expected_literals)
        assert list(reasons) == list(literals) == list(bank.deliveries)
        assert list(outcomes) == list(proof["runs"][order]) == ["parakeet", "nano"]
        for reader, plan in plans.items():
            scores, rows = outcomes[reader]
            assert list(scores) == list(rows) == list(plan)
            arm = proof["runs"][order][reader]
            assert arm["n"] == len(plan)
            assert arm["scripts_sha256"] == sha(
                encode([[r, *v] for r, v in plan.items()])
            )
            # The same wave repeats until the last pair of distinct waves.
            assert [b["n"] for b in arm["batches"]] == [1] * (len(plan) - 2) + [2]
            cursor = 0
            for i, batch in enumerate(arm["batches"]):
                name = f"{order}-{reader}-batch-{i:04d}.jsonl"
                refs = list(plan)[cursor : cursor + batch["n"]]
                body = b"".join(encode(plan[ref][1]) for ref in refs)
                assert sent[len(expected_names)] == body
                assert files[name] == b"".join(encode(rows[ref]) for ref in refs)
                assert batch == dict(
                    file=name,
                    n=len(refs),
                    refs_sha256=sha(encode(refs)),
                    input_sha256=sha(body),
                    output_sha256=sha(files[name]),
                )
                expected_names.append(name)
                cursor += len(refs)
            assert cursor == len(plan)
    assert len(sent) == len(files) == 22 and list(files) == expected_names
    assert results["forward"][1] != results["reverse"][1]
    raw = json.dumps(proof, ensure_ascii=False, allow_nan=False)
    assert proof == json.loads(raw)
    assert not any(
        s in raw for s in (*bank.cases, *bank.deliveries, CALL, "Invented reverse")
    )
    reversed_files = dict(reversed(files.items()))
    assert run(*inputs, pytest.fail, stored=reversed_files) == (files, proof, results)


def test_identical_bodies_keep_distinct_occurrences_and_valid_alternate_outputs(inputs):
    files, proof, results = run(*inputs, _executor(*inputs))
    first, second = list(files)[:2]
    assert files[first] == files[second]
    a, b = proof["runs"]["forward"]["parakeet"]["batches"][:2]
    assert a["input_sha256"] == b["input_sha256"]
    assert a["output_sha256"] == b["output_sha256"]
    assert a["refs_sha256"] != b["refs_sha256"]
    scores, rows = results["forward"][2]["parakeet"]
    x, y = list(scores)[:2]
    assert rows[x] == rows[y] and rows[x] is not rows[y]
    assert scores[x]["complete"] and scores[y]["complete"]

    # Both outcomes are valid for this same script. The external proof seal
    # is what detects replacement of one with the other on reopening.
    changed = encode(dict(rows[y], reads_requested=2, missing_read=True))
    _, other, observed = run(*inputs, None, stored=files | {second: changed})
    assert other != proof
    assert other["runs"]["forward"]["parakeet"]["batches"][1] == dict(
        b, output_sha256=sha(changed)
    )
    replayed = observed["forward"][2]["parakeet"][0]
    assert replayed[x]["complete"] and not replayed[y]["complete"]


@pytest.mark.parametrize("field", ["clock", "unused_nano", "bank"])
def test_identity_covers_data_excluded_from_scripts(inputs, field):
    bank, columns = inputs
    files, proof, results = run(*inputs, _executor(*inputs))
    wla, nano = columns["reverse"]
    if field == "clock":
        next(iter(wla.values()))["wall_ns"] += 1
    elif field == "unused_nano":
        # A full-frame primary cannot use the witness, even if Nano read it.
        nano[next(reversed(nano))] = CALL + " "
    else:
        bank.evidence["synthetic"] = True
    saved, other, reopened = run(*inputs, None, stored=files)
    assert saved == files and reopened == results
    assert proof != other and proof["runs"] == other["runs"]
    assert (proof["binding"] != other["binding"]) is (field == "bank")
    assert (proof["columns"] != other["columns"]) is (field != "bank")


@pytest.mark.parametrize(
    "change,reason",
    [
        ("orders", "hx940_columns"),
        ("direction", "hx940_columns"),
        ("list", "hx940_columns"),
        ("width", "hx940_columns"),
        ("wla", "hx936_columns"),
        ("nano", "hx936_columns"),
        ("last", "wt102_row"),
    ],
)
def test_both_passes_checked_before_first_callback(inputs, change, reason):
    bank, columns = inputs
    pair = columns["reverse"]
    if change == "orders":
        columns = dict(reversed(columns.items()))
    elif change == "direction":
        columns["inverse"] = columns.pop("reverse")
    elif change == "list":
        columns["reverse"] = list(pair)
    elif change == "width":
        columns["reverse"] = pair[:1]
    elif change == "last":
        next(reversed(pair[0].values()))["samples"] += 1
    else:
        d = pair[int(change == "nano")]
        key = next(iter(d))
        d[key] = d.pop(key)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run(bank, columns, pytest.fail)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("missing", "hx923_source"),
        ("extra", "hx940_files"),
        ("renamed", "hx923_source"),
        ("type", "hx940_files"),
        ("corrupt", "ft63_row"),
        ("direction", "ft63_row"),
        ("reader", "ft63_row"),
    ],
)
def test_reopen_requires_exact_files_and_never_executes(inputs, change, reason):
    files = run(*inputs, _executor(*inputs))[0]
    last = next(reversed(files))
    if change == "missing":
        del files[last]
    elif change == "extra":
        files["unbound.jsonl"] = files[last]
    elif change == "renamed":
        files[last + ".extra"] = files.pop(last)
    elif change == "type":
        files[last] = bytearray(files[last])
    elif change == "corrupt":
        first, second = files[last].splitlines()
        files[last] = (
            first + b"\n" + encode(dict(json.loads(second), input_sha256="0" * 64))
        )
    else:
        a = "forward-parakeet-batch-0000.jsonl"
        b = (
            a.replace("forward", "reverse")
            if change == "direction"
            else a.replace("parakeet", "nano")
        )
        files[a], files[b] = files[b], files[a]
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run(*inputs, pytest.fail, stored=files)


@pytest.mark.parametrize("change", ["bank", "columns", "shape"])
@pytest.mark.parametrize("restore", [True, False])
def test_callback_cannot_change_future_arms_or_hide_persistent_drift(
    inputs, change, restore
):
    bank, columns = inputs
    execute = _executor(*inputs)
    expected = run(*inputs, execute)
    if change == "shape":
        # Lists and tuples have the same canonical JSON but HX936 requires lists.
        target, field = bank.positions[0], "clips"
    elif change == "bank":
        target, field = next(iter(bank.cases.values())), "id"
    else:
        target, field = next(iter(columns["reverse"][0].values())), "text"
    original = target[field]
    count = 0

    def mutate(body):
        nonlocal count
        count += 1
        if count == 1:
            target[field] = (
                tuple(original)
                if change == "shape"
                else "Transient synthetic replacement."
            )
        if restore and count == len(expected[0]):
            target[field] = original
        return execute(body)

    if restore:
        assert run(*inputs, mutate) == expected
    else:
        with pytest.raises(Invalid, match="^hx940_changed$"):
            run(*inputs, mutate)
    assert count == len(expected[0])


def test_evidence_must_also_be_native(inputs):
    bank, columns = inputs
    bank.evidence["proof"] = (0, 1)
    with pytest.raises(Invalid, match="^hx940_columns$"):
        run(bank, columns, pytest.fail)


def test_copied_snapshot_matches_the_bound_input(inputs, monkeypatch):
    import temporal_reads_house as h

    def altered(pair):
        bank, cols = deepcopy(pair)
        bank.evidence["prior"] = True
        return bank, cols

    monkeypatch.setattr(h, "deepcopy", altered)
    with pytest.raises(Invalid, match="^hx940_changed$"):
        run(*inputs, pytest.fail)


def test_reader_order_is_checked_before_invoking_ft63(inputs, monkeypatch):
    import temporal_reads_house as h

    def reordered(*args):
        plans, reasons, literals = build(*args)
        return dict(reversed(plans.items())), reasons, literals

    monkeypatch.setattr(h, "build", reordered)
    with pytest.raises(Invalid, match="^hx940_readers$"):
        run(*inputs, pytest.fail)
