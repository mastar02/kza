"""BA14-R. Synthetic BA1 columns and two in-memory TR1 receipt streams."""

from copy import deepcopy
import json

import pytest

import live_consistency as lab
import test_bridge_admission as ba1
from experiment import Invalid
from hybrid_run import encode, sha
from test_paired_brain import marker


def _lines(items):
    return b"".join(map(encode, items))


def _fixture(n=4, split="tune", initial="off_off", mode="silent"):
    # The real manifest may have gaps from unpublished waves.
    cases = list(ba1.manifest(split))[::2][:n]
    assert len(cases) == n
    reads = []
    for i, case in enumerate(cases):
        clip = ba1.clip()
        if i % 2 == 0:
            clip.update(kind=1, shadow="", shadow_ms=0)
        reads.append(ba1.turbo(case, clip))
    light, cosmos = initial.split("_")
    before = dict(
        light_on=light == "on", cosmos=cosmos == "on", brightness=255, rgb=[0, 0, 255]
    )
    rows = [
        marker(
            "room_on",
            id=read["id"],
            reads_requested=1 + i % 2,
            reads_used=1 + i % 2,
            multi_rate_gate="matched" if i % 2 else None,
            suggestion=lab.proof.MODES[mode],
            max_in_flight=min(i + 1, 2),
            reply="synthetic canary á",
            decision_ms=i,
            observation_ms=i + 1,
            transition=dict(
                before=deepcopy(before), after=dict(before, light_on=True, cosmos=True)
            ),
        )
        for i, read in enumerate(reads)
    ]
    return reads, rows


def _bind(reads, rows):
    column = _lines(reads)
    pin = list(bytes.fromhex(sha(column)))
    return column, [row | dict(input_sha256=pin.copy()) for row in rows]


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
@pytest.mark.parametrize("initial", lab.tr.INITIALS)
@pytest.mark.parametrize("mode", lab.proof.MODES)
def test_checked_returns_intact_ordered_transitions_with_actual_overlap(
    split, initial, mode
):
    column, rows = _bind(*_fixture(split=split, initial=initial, mode=mode))
    raw = _lines(rows)
    assert lab.checked(column, raw, initial, mode) == rows
    assert max(row["max_in_flight"] for row in rows) == 2


def test_repetition_is_in_memory_and_counts_only_nonvolatile_changes(monkeypatch):
    column, rows = _bind(*_fixture(100))
    first = _lines(rows)
    for i, row in enumerate(rows):
        row.update(
            decision_ms=2,
            observation_ms=30000 if i == 99 else 7,
            max_in_flight=min(i + 1, 4),
        )
    # Rust output need not use the input column's canonical JSON spelling.
    second = b"".join(
        json.dumps(dict(reversed(row.items())), ensure_ascii=False).encode() + b"\n"
        for row in rows
    )

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected file access")

    with monkeypatch.context() as m:
        for target in ("builtins.open", "io.open", "os.open", "pathlib.Path.open"):
            m.setattr(target, forbidden)
        result = lab.compare(column, first, second, "off_off", "silent")
    assert result == dict(
        n=100,
        divergent=0,
        forward=dict(
            decision_ms=dict(n=100, p50=49, p95=94, p99=98),
            observation_ms=dict(n=100, p50=50, p95=95, p99=99),
            max_in_flight=2,
        ),
        reverse=dict(
            decision_ms=dict(n=100, p50=2, p95=2, p99=2),
            observation_ms=dict(n=100, p50=7, p95=7, p99=7),
            max_in_flight=4,
        ),
    )
    assert lab.checked(column, second, "off_off", "silent") == rows


def test_distinct_semantic_rows_include_nested_clocks_typed_numbers_and_post_order():
    column, rows = _bind(*_fixture(7))
    for row in rows:
        row["posts"][0]["body"]["decision_ms"] = 1
    first = _lines(rows)
    rows[0].update(reply="another private canary", reason="different")
    rows[1]["posts"][0]["body"]["decision_ms"] = True
    rows[2]["posts"].reverse()
    rows[3]["transition"]["after"]["cosmos"] = False
    rows[4]["receipts"][0]["effects"].reverse()
    rows[5].update(reads_used=1, reads_requested=1)
    second = _lines(rows)
    for a, b in ((first, second), (second, first)):
        result = lab.compare(column, a, b, "off_off", "silent")
        assert result["divergent"] == 6 and result["n"] == 7
        assert result.keys() == {"n", "divergent", "forward", "reverse"}
        assert all(
            x not in encode(result)
            for x in [b"canary", b"light.", b"tune-", b"reply", b"input_sha256"]
        )


def _reject(column, raw, initial="off_off", mode="silent"):
    with pytest.raises(Invalid, match="^live_receipt$"):
        lab.checked(column, raw, initial, mode)
    with pytest.raises(Invalid, match="^live_consistency$"):
        lab.compare(column, raw, raw, initial, mode)


@pytest.mark.parametrize(
    "patch",
    [
        dict(clip=False),
        dict(clip=1),
        dict(id="tune-0-001-1"),
        dict(concurrency=2),
        dict(concurrency=4.0),
        dict(suggestion="turn_off"),
        dict(max_in_flight=True),
        dict(max_in_flight=0),
        dict(max_in_flight=5),
        dict(decision_ms=-1),
        dict(decision_ms=True),
        dict(decision_ms=3),
        dict(observation_ms=30001),
        dict(observation_ms=1.0),
        dict(command_tail="unknown"),
        dict(multi_rate_gate="matched"),
        dict(reads_used=True),
        dict(reads_used=2),
        dict(reads_requested=3, reads_used=2, missing_read=True),
        dict(path="PATH_TYPE_REJECTED"),
        dict(confirmed=False),
        dict(playback="unknown"),
        dict(unexpected="secret"),
        dict(input_sha256=[0] * 32),
    ],
)
def test_rejects_invalid_receipts_even_if_repeated(patch):
    column, rows = _bind(*_fixture())
    rows[0].update(patch)
    _reject(column, _lines(rows))


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_initial",
        "extra_state",
        "wrong_state_type",
        "missing_initial",
        "missing_gate",
        "post",
        "decrease",
        "serial",
        "mismatched_pin",
        "typed_pin",
        "swapped",
        "missing",
        "duplicate",
    ],
)
def test_rejects_invalid_observations_and_inconsistent_batches(fault):
    column, rows = _bind(*_fixture())
    last = rows[-1]
    if fault == "wrong_initial":
        last["transition"]["before"]["brightness"] = 254
    elif fault == "extra_state":
        last["transition"]["after"]["unknown"] = True
    elif fault == "wrong_state_type":
        last["transition"]["after"]["rgb"][0] = False
    elif fault == "missing_initial":
        del last["transition"]["before"]
    elif fault == "missing_gate":
        del last["multi_rate_gate"]
    elif fault == "post":
        del last["posts"][0]["body"]["entity_id"]
    elif fault == "decrease":
        last["max_in_flight"] = 1
    elif fault == "serial":
        for row in rows:
            row["max_in_flight"] = 1
    elif fault == "typed_pin":
        last["input_sha256"][0] = float(last["input_sha256"][0])
    elif fault == "mismatched_pin":
        last["input_sha256"][0] ^= 1
    elif fault == "swapped":
        rows[-2], rows[-1] = rows[-1], rows[-2]
    elif fault == "missing":
        rows.pop()
    else:
        rows[-1] = rows[-2]
    _reject(column, _lines(rows))


@pytest.mark.parametrize(
    "fault",
    [
        "blind",
        "other_bank",
        "wrong_index",
        "duplicate",
        "swapped",
        "nonzero",
        "bool",
        "receipt_bool",
        "truncated",
        "wrong_kind",
        "other_column",
    ],
)
def test_matching_hashes_alone_do_not_prove_a_ba1_column(fault):
    reads, rows = _fixture()
    if fault in ("blind", "other_bank", "wrong_index"):
        key = {
            "blind": "blind-0-000-0",
            "other_bank": "guard-0-000-0",
            "wrong_index": "tune-0-058-0",
        }[fault]
        reads[0]["id"] = rows[0]["id"] = key
    elif fault == "duplicate":
        reads[1]["id"] = rows[1]["id"] = rows[0]["id"]
    elif fault == "swapped":
        for group in (reads, rows):
            group[-2], group[-1] = group[-1], group[-2]
    elif fault == "nonzero":
        reads[0]["clip"] = rows[0]["clip"] = 1
    elif fault == "bool":
        reads[0]["clip"] = False
    elif fault == "receipt_bool":
        rows[0]["clip"] = False
    elif fault == "truncated":
        reads[0]["reads"].pop()
    elif fault == "wrong_kind":
        reads[0]["kind"] = True
    column, rows = _bind(reads, rows)
    if fault == "other_column":
        reads[0]["shadow_ms"] += 1
        column = _lines(reads)
    _reject(column, _lines(rows))


def test_singleton_parser_bounds_and_profile_are_closed(monkeypatch):
    column, rows = _bind(*_fixture(n=1))
    raw = _lines(rows)
    assert (
        lab.compare(column, raw, bytes(bytearray(raw)), "off_off", "silent")[
            "divergent"
        ]
        == 0
    )
    for init, mode in (
        ("mixed", "silent"),
        ("off_off", None),
        ("on_off", "silent"),
        ("off_off", "bad"),
    ):
        _reject(column, raw, init, mode)
    _reject(b"", b"")
    for bad in (
        raw[:-1],
        raw + b"\n",
        bytearray(raw),
        raw.replace(b'{"', b'{"clip":0,"', 1),
        raw.decode().encode("utf-16"),
        raw.replace(b'"decision_ms":0', b'"decision_ms":NaN'),
    ):
        _reject(column, bad)
    for bad in (column[:-1], b" " + column, bytearray(column), column + b"\n"):
        _reject(
            bad, _lines([dict(rows[0], input_sha256=list(bytes.fromhex(sha(bad))))])
        )
    monkeypatch.setattr(lab.proof, "MAX", max(len(raw), len(column)) - 1)
    _reject(column, raw)
