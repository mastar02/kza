"""SF-W2-B. In-memory synthetic input orders, publications and TR1 receipts."""

from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import pytest

import boundary_proof as proof
import dual_phase_bind as bind
import dual_phase_reads as reader
import test_dual_phase_events as synthetic
import transition_score as tr
from experiment import Invalid
from hybrid_run import encode, sha
from test_transition_score import trial

cases = synthetic.cases
FIRST = "off_off-single-silent.jsonl"


def _rows(rows):
    return b"".join(map(encode, rows))


def _column(cases, arm, order, initial, mode):
    # Two occurrences of the same interval, a third different clip, an
    # unpublished wave, then one request and one control. The second
    # occurrence shares its reads, not its delivery metadata.
    events = {k: synthetic.idle(c) for k, c in cases.items()}
    reads, receipts = {}, {}
    data = cases, events, reads, receipts
    ids = list(cases)
    for k, options in (
        (ids[0], dict(label="none", end=46 * 1280)),
        (ids[0], dict(label="none", end=46 * 1280, secondary=True)),
        (ids[0], dict(label="none", start=33 * 1280)),
        (ids[2], dict(secondary=arm == "dual")),
        (ids[80], {}),
    ):
        trial(data, k, initial, **options)
    if order == "reverse":
        for row in reads.values():
            row["cpu_ms"] += 1
    canonical = _rows(reads.values())
    pin = list(bytes.fromhex(sha(canonical)))
    for i, row in enumerate(receipts.values()):
        row.update(
            input_sha256=pin,
            suggestion=proof.MODES[mode],
            decision_ms=10 + i,
            observation_ms=20 + i,
        )
    native = _rows(
        reads[k, i]
        for k in (reversed(ids) if order == "reverse" else ids)
        for i in range(len(events[k]["clips"]))
    )
    return list(events.values()), canonical, native, _rows(receipts.values())


@pytest.fixture(scope="module")
def fixture(cases):
    inputs, raw, bodies = {}, {}, {}
    for order in ("forward", "reverse"):
        streams, columns, native = {}, {}, {}
        inventory = bodies[order] = {}
        for arm, initial, mode in product(("single", "dual"), tr.INITIALS, proof.MODES):
            events, col, actual, body = _column(cases, arm, order, initial, mode)
            streams.setdefault(arm, events)
            assert columns.setdefault(arm, col) == col
            assert native.setdefault(arm, actual) == actual
            inventory[f"{initial}-{arm}-{mode}.jsonl"] = body
        inputs[order] = (cases, streams, columns)
        manifest, acquired = reader._layout(cases, streams, order)
        raw[order] = (manifest, acquired, {a: native[a] for a in acquired})
    return SimpleNamespace(inputs=inputs, raw=raw, bodies=bodies)


@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_canonical_normalizes_waves_but_never_clips(fixture, order):
    source = fixture.raw[order]
    before = deepcopy(source)
    manifest, events, columns = bind.canonical(order, *source)
    assert source == before
    assert (manifest, events, columns) == fixture.inputs[order]
    ids = list(fixture.inputs[order][0])
    assert list(manifest) == ids
    assert tuple(events) == tuple(columns) == ("single", "dual")
    for arm, raw in columns.items():
        assert [e["id"] for e in events[arm]] == ids
        assert events[arm][1]["clips"] == []
        assert [(r["id"], r["clip"]) for r in map(json.loads, raw.splitlines())] == [
            (ids[0], 0),
            (ids[0], 1),
            (ids[0], 2),
            (ids[2], 0),
            (ids[80], 0),
        ]


def test_all_48_conditions_use_the_canonical_hash_and_separate_clocks(fixture):
    inputs = {
        order: bind.canonical(order, *source) for order, source in fixture.raw.items()
    }
    result = bind.summarize(inputs, fixture.bodies)
    assert result["blockers"] == []
    assert result["production_authorized_by_report"] is False
    assert result["physical_actions_measured"] is False
    assert result["per_condition"]["requests"] == 320
    assert len(result["timing"]) == 2
    for order, times in result["timing"].items():
        assert len(times) == 24 and times.keys() == fixture.bodies[order].keys()
        for cost in times.values():
            assert cost == dict(
                decision_ms=dict(n=5, p50=12, p95=14, p99=14),
                observation_ms=dict(n=5, p50=22, p95=24, p99=24),
                max_in_flight=4,
            )
        group = result["passes"][order]["initials"]["on_off"]["modes"]["silent"][
            "groups"
        ]["all"]
        assert group["requests"]["paired"]["published"]["both"] == 2
        assert group["requests"]["paired"]["first_full_hit"]["both"] == 1
        assert group["controls"]["paired"]["published"]["both"] == 1
    payload = encode(result)
    assert (
        b"blind-" not in payload and b"Nexa" not in payload and b"light." not in payload
    )


@pytest.mark.parametrize(
    "fault",
    [
        "case_order",
        "event_order",
        "arm_order",
        "wrong_direction",
        "missing_wave",
        "all_rows_reversed",
        "clip_order",
        "duplicate",
        "missing",
        "phantom",
        "foreign_arm",
        "unknown",
        "checksum",
        "duplicate_key",
        "noncanonical",
        "unterminated",
        "same_interval_in_arm",
        "same_interval_between_arms",
        "metadata",
        "clip_bool",
    ],
)
def test_cannot_repair_the_wrong_acquisition_order_or_inference(fixture, fault):
    cases, source, original = fixture.raw["reverse"]
    events = {arm: rows.copy() for arm, rows in source.items()}
    columns = original.copy()
    direction = "reverse"
    raw = columns["single"]
    lines = raw.splitlines(keepends=True)
    if fault == "case_order":
        cases = dict(reversed(cases.items()))
    elif fault == "event_order":
        events["single"].reverse()
    elif fault == "arm_order":
        events = dict(reversed(events.items()))
        columns = dict(reversed(columns.items()))
    elif fault == "wrong_direction":
        direction = "forward"
    elif fault == "missing_wave":
        del events["single"][-2]  # No clip to remove from the read column.
    elif fault == "all_rows_reversed":
        columns["single"] = b"".join(reversed(lines))
    elif fault == "clip_order":
        lines[-2], lines[-1] = lines[-1], lines[-2]
        columns["single"] = b"".join(lines)
    elif fault == "duplicate":
        columns["single"] = b"".join(lines[:-1] + lines[-2:-1])
    elif fault == "missing":
        columns["single"] = b"".join(lines[:-1])
    elif fault == "phantom":
        columns["single"] = raw + lines[-1]
    elif fault == "foreign_arm":
        columns["single"] = columns["dual"]
    elif fault == "unknown":
        columns["extra"] = raw
    elif fault == "duplicate_key":
        columns["single"] = b'{"clip":0,' + raw[1:]
    elif fault == "noncanonical":
        columns["single"] = b"{ " + raw[1:]
    elif fault == "unterminated":
        columns["single"] = raw[:-1]
    else:
        rows = [json.loads(line) for line in lines]
        if fault == "same_interval_in_arm":
            rows[-2]["reads"][0]["text"] = "sentinel"
        elif fault == "same_interval_between_arms":
            rows[1]["reads"][1]["latency_ms"] += 1
        elif fault == "metadata":
            rows[-2]["shadow_ms"] += 1
        elif fault == "checksum":
            rows[0]["sha256"] = "f" * 64
        else:
            rows[0]["clip"] = False
        columns["single"] = _rows(rows)
    with pytest.raises(Invalid) as error:
        bind.canonical(direction, cases, events, columns)
    assert "blind-" not in str(error.value) and "sentinel" not in str(error.value)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_order",
        "missing_input",
        "missing_file",
        "extra_file",
        "foreign_arm",
        "other_pass",
        "wrong_input",
        "wrong_mode",
        "wrong_state",
        "wrong_wave",
        "reorder",
        "bad_seal",
        "bad_clock",
        "slow",
        "bool_clock",
        "wrong_peak",
        "decreasing",
        "not_confirmed",
        "bad_tail",
        "metadata",
        "missing_line",
        "unterminated",
        "duplicate_key",
    ],
)
def test_every_receipt_bound_to_exact_slot_column_and_dispatch(fixture, fault):
    inputs = fixture.inputs.copy()
    bodies = {k: v.copy() for k, v in fixture.bodies.items()}
    files = bodies["forward"]
    raw = files[FIRST]
    if fault == "missing_order":
        del bodies["reverse"]
    elif fault == "missing_input":
        del inputs["forward"]
    elif fault == "missing_file":
        del bodies["reverse"]["on_on-dual-turn_off.jsonl"]
    elif fault == "extra_file":
        files["output.pins"] = b""
    elif fault == "foreign_arm":
        files[FIRST] = files["off_off-dual-silent.jsonl"]
    elif fault == "other_pass":
        files[FIRST] = bodies["reverse"][FIRST]
    elif fault == "wrong_input":
        inputs["forward"] = fixture.raw["reverse"]
    elif fault == "wrong_mode":
        files[FIRST] = files["off_off-single-turn_off.jsonl"]
    elif fault == "wrong_state":
        files[FIRST] = files["on_off-single-silent.jsonl"]
    elif fault == "unterminated":
        files[FIRST] = raw[:-1]
    elif fault == "duplicate_key":
        files[FIRST] = b'{"clip":0,' + raw[1:]
    else:
        rows = list(map(json.loads, raw.splitlines()))
        if fault == "wrong_wave":
            rows[0]["id"] = list(inputs["forward"][0])[1]
        elif fault == "reorder":
            rows[0], rows[1] = rows[1], rows[0]
        elif fault == "bad_seal":
            rows[-1]["input_sha256"][-1] ^= 1
        elif fault == "bad_clock":
            rows[0]["observation_ms"] = 9
        elif fault == "slow":
            rows[0]["observation_ms"] = 30001
        elif fault == "bool_clock":
            rows[0]["decision_ms"] = True
        elif fault == "wrong_peak":
            for row in rows:
                row["max_in_flight"] = 1
        elif fault == "decreasing":
            rows[-1]["max_in_flight"] = 3
        elif fault == "not_confirmed":
            rows[3]["confirmed"] = False
        elif fault == "bad_tail":
            rows[0]["command_tail"] = "continued"
        elif fault == "metadata":
            rows[0]["unexpected"] = "sentinel"
        else:
            rows.pop()
        files[FIRST] = _rows(rows)
    with pytest.raises(Invalid) as error:
        bind.summarize(inputs, bodies)
    assert "blind-" not in str(error.value) and "sentinel" not in str(error.value)


def test_receipt_clock_envelope_has_no_legacy_510_slot_limit(fixture):
    # Exercise just the input hash, ordinal and clock checks on >510 slots.
    # TR1 house evidence and manifest binding are separate in the matrix test.
    event = fixture.inputs["forward"][2]["single"].splitlines()[0]
    example = json.loads(fixture.bodies["forward"][FIRST].splitlines()[0])
    ids = list(fixture.inputs["forward"][0])[:511]
    keys = [(k, 0) for k in ids]
    column = _rows(dict(json.loads(event), id=k) for k in ids)
    pin = list(bytes.fromhex(sha(column)))
    raw = _rows(
        dict(example, id=k, input_sha256=pin, decision_ms=0, observation_ms=30000)
        for k in ids
    )
    assert list(bind._receipts(column, keys, raw, "silent")) == keys


def test_false_cannot_replace_an_equal_zero_byte_in_the_input_digest(fixture):
    row = json.loads(fixture.inputs["forward"][2]["single"].splitlines()[0])
    receipt = json.loads(fixture.bodies["forward"][FIRST].splitlines()[0])
    # This synthetic timing gives the one-slot digest a zero byte. Only its
    # type changes, so a comparison by Python numeric equality would miss it.
    column = encode(dict(row, latency_ms=3))
    pin = list(bytes.fromhex(sha(column)))
    keys = [(row["id"], row["clip"])]
    receipt["input_sha256"] = pin.copy()
    assert list(bind._receipts(column, keys, encode(receipt), "silent")) == keys
    receipt["input_sha256"][pin.index(0)] = False
    assert pin == receipt["input_sha256"]
    with pytest.raises(Invalid):
        bind._receipts(column, keys, encode(receipt), "silent")
