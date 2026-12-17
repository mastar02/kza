"""HF19 native witness tests. Only synthetic bit patterns, no audio or VAD."""

import json

import numpy as np
import pytest

import peer_context_ledger as ledger
from experiment import Invalid
from hybrid_run import encode, sha

ARMS = (
    "cold",
    "phase",
    "zero24",
    "zero25",
    "white24",
    "white25",
    "main24",
    "main25",
    "edge24",
    "edge25",
)
PINS = tuple(sha(f"fixture-{i}".encode()) for i in range(184))
HALF, ONE = 0x3F000000, 0x3F800000


def _peaks(i):
    # The other arms all indicate activity, irrespective of the worker.
    peaks = {
        arm: [HALF + 25 * (184 * j + i) + k for k in range(25)]
        for j, arm in enumerate(ARMS)
    }
    cold = [HALF - 1] * 25
    if i % 4 == 0:
        cold[:3] = [HALF] * 3
        cold[-1] = 0
    elif i % 4 == 1:
        cold[-3:] = [ONE] * 3
    elif i % 4 == 2:
        cold[:5] = [HALF, HALF, HALF - 1, HALF, HALF]
    else:
        cold[:5] = [ONE, 0, ONE, 0x80000000, ONE]
    peaks["cold"] = cold
    return peaks


@pytest.fixture(scope="module")
def lines():
    # Opposite JSON key orders are legal. Window traversal is binding.
    return tuple(
        (
            json.dumps(
                dict(
                    order=order,
                    index=i,
                    pcm_sha256=PINS[i],
                    peer=i % 4 < 2,
                    peaks=_peaks(i),
                ),
                sort_keys=order == "reverse",
            )
            + "\n"
        ).encode()
        for order, indices in (("forward", range(184)), ("reverse", range(183, -1, -1)))
        for i in indices
    )


def _reject(raw, reason):
    with pytest.raises(Invalid, match=f"^hf19_{reason}$"):
        ledger.load(raw, sha(raw), PINS)


def test_full_grid_and_cold_worker_at_both_edges(lines, capsys):
    raw = b"".join(lines)
    assert len(raw) > 2**20
    actual = ledger.load(raw, sha(raw), PINS)
    assert tuple(actual) == ledger.ARMS == ARMS
    expected = [_peaks(i) for i in range(184)]
    for arm in ARMS:
        assert actual[arm].shape == (184, 25)
        assert actual[arm].dtype == np.dtype("<f4")
        np.testing.assert_array_equal(
            actual[arm].view("<u4"), [row[arm] for row in expected]
        )
    assert capsys.readouterr() == ("", "")


def test_hash_types_and_canonical_unique_inventory(lines):
    raw = b"".join(lines)
    digest = sha(raw)
    for data, pin in (
        (raw, digest.upper()),
        (raw + b" ", digest),
        (bytearray(raw), digest),
        (raw, digest.encode()),
        (b"", sha(b"")),
    ):
        with pytest.raises(Invalid, match="^hf19_digest$"):
            ledger.load(data, pin, PINS)
    for pins in (
        PINS[:-1],
        PINS + (PINS[0],),
        list(PINS),
        PINS[:-1] + (PINS[0],),
        PINS[:-1] + ([],),
        PINS[:-1] + ("g" * 64,),
        PINS[:-1] + ("F" * 64,),
    ):
        with pytest.raises(Invalid, match="^hf19_pins$"):
            ledger.load(raw, digest, pins)
    with pytest.raises(Invalid, match="^hf19_row$"):
        ledger.load(raw, digest, PINS[::-1])


def test_all_lines_required_in_both_orders(lines):
    raw = b"".join(lines)
    for data in (
        raw[:-1],
        raw + lines[0],
        raw[len(lines[0]) :],
        raw.replace(b"\n", b"\r\n", 1),
    ):
        _reject(data, "lines")
    for pos in (0, 183, 184, 366):
        changed = list(lines)
        changed[pos], changed[pos + 1] = changed[pos + 1], changed[pos]
        _reject(b"".join(changed), "row")
    _reject(lines[1] + b"".join(lines[1:]), "row")


def test_json_must_be_an_unprefixed_utf8_object_with_unique_keys(lines):
    first = lines[0]
    for bad in (
        b"\n",
        b"HF19 " + first,
        b"[]\n",
        b"\xff\n",
        first.decode().encode("utf-16-le").rstrip(b"\x00"),
        b'{"order":"CANARY",' + first[1:],
        first.replace(b'"peaks": {', b'"peaks": {"cold": [],'),
        first.replace(b'"index": 0', b'"index": 1e999'),
        first.replace(b'"index": 0', b'"index": NaN'),
    ):
        assert bad != first
        _reject(bad + b"".join(lines[1:]), "json")


@pytest.mark.parametrize(
    "field,value",
    [
        ("index", False),
        ("index", 0.0),
        ("index", -1),
        ("order", "reverse"),
        ("peer", 1),
        ("pcm_sha256", PINS[1]),
        ("extra", "CANARY"),
    ],
)
def test_row_types_and_binding(lines, field, value):
    row = json.loads(lines[0])
    row[field] = value
    _reject(encode(row) + b"".join(lines[1:]), "row")


@pytest.mark.parametrize("fault", ["absent", "list", "added", "renamed", "missing"])
def test_strict_schema_and_all_ten_arms(lines, fault):
    row = json.loads(lines[0])
    peaks = row["peaks"]
    if fault == "absent":
        del row["peer"]
    elif fault == "list":
        row["peaks"] = list(peaks.values())
    elif fault == "added":
        peaks["new"] = peaks["cold"]
    elif fault == "renamed":
        peaks["wrong"] = peaks.pop("phase")
    else:
        del peaks["main25"]
    _reject(encode(row) + b"".join(lines[1:]), "row" if fault == "absent" else "arms")


@pytest.mark.parametrize(
    "values",
    [
        None,
        [0] * 24,
        [0] * 26,
        *([0] * 24 + [v] for v in (True, 0.0, None, "0", -1, 2**32)),
    ],
)
def test_arms_are_exact_u32_vectors(lines, values):
    row = json.loads(lines[0])
    row["peaks"]["edge25"] = values
    _reject(encode(row) + b"".join(lines[1:]), "bits")


@pytest.mark.parametrize(
    "bad",
    [ONE + 1, 0x80000001, 0xBF000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFFFFFFF],
)
def test_even_non_cold_probabilities_are_bounded_and_finite(lines, bad):
    row = json.loads(lines[0])
    row["peaks"]["zero25"][24] = bad
    _reject(encode(row) + b"".join(lines[1:]), "probability")


@pytest.mark.parametrize("pos", [0, 2, 184, 367])
def test_peer_must_agree_with_cold_in_both_orders(lines, pos):
    changed = list(lines)
    row = json.loads(changed[pos])
    row["peer"] = not row["peer"]
    changed[pos] = encode(row)
    _reject(b"".join(changed), "peer")


@pytest.mark.parametrize("arm,mask", [("cold", 0x80000000), ("white24", 1)])
def test_reverse_must_reproduce_even_signed_zero_or_a_single_non_decisional_bit(
    lines, arm, mask
):
    row = json.loads(lines[-1])
    row["peaks"][arm][-1] ^= mask
    _reject(b"".join(lines[:-1]) + encode(row), "repeat")
