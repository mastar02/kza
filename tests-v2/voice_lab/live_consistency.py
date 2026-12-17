"""BA14-R. Bind TR1 receipts to one authenticated column, entirely in memory.

The caller proves the acquisition, crop identity, complete publication list
and independent executions. Each BA1 wave has at most one publication. A gap
in the sequence of wave IDs is legitimate, a gap in the supplied column is not.
"""

import boundary_proof as proof
import bridge_admission_inputs as ba1
import corpus
import experiment as exp
import measure
import paired_brain_io as io
import transition_score as tr
from experiment import Invalid, require
from hybrid_run import encode, sha
from ma1_score import ERRORS
from phase_repeat_inputs import parse

TIMES = ("decision_ms", "observation_ms")
VOLATILE = {*TIMES, "max_in_flight"}
FIELDS = io.RECEIPT | {"transition"}
BANKS = {
    split: exp.expected_grid(
        split, corpus.phrases(split), range(2 if split == "tune" else 4)
    )
    for split in ("tune", "guard", "holdout")
}


def _column(column):
    require(
        type(column) is bytes
        and len(column) <= proof.MAX
        and 0 < column.count(b"\n") <= max(map(len, BANKS.values())),
        "live_column",
    )
    reads = proof.records(column, canonical=True)
    allowed = BANKS[reads[0]["id"].partition("-")[0]]
    previous = ""
    for read in reads:
        key = read["id"]
        require(
            key in allowed
            and previous < key
            and type(read["clip"]) is int
            and read["clip"] == 0
            and read["schema"] == "nexa-synthetic-v1"
            and type(read["kind"]) is int
            and read["kind"] in (1, 5)
            and read["command_tail"] in measure.TAIL_STATES
            and type(read["reads"]) is list
            and len(read["reads"]) == 2,
            "live_column_order",
        )
        previous = key
    return reads


def _checked(column, reads, raw, initial, mode):
    require(
        type(mode) is str
        and mode in proof.MODES
        and type(raw) is bytes
        and len(raw) <= proof.MAX
        and raw.endswith(b"\n")
        and raw.count(b"\n") == len(reads),
        "live_receipt_count",
    )
    rows = {}
    for read, line in zip(reads, raw[:-1].split(b"\n"), strict=True):
        # The Rust harness emits UTF-8 in input order, not necessarily
        # canonical key order. The 30 s timeout covers both observations.
        row = parse(line.decode("utf-8"))
        require(
            row.keys() == FIELDS
            and row["id"] == read["id"]
            and type(row["clip"]) is int
            and row["clip"] == read["clip"]
            and all(type(row[k]) is int for k in TIMES)
            and 0 <= row["decision_ms"] <= row["observation_ms"] <= 30_000,
            "live_receipt_slot",
        )
        rows[row["id"], row["clip"]] = row
    suggestion = proof.MODES[mode]
    proof.bind_receipts(column, rows.values(), suggestion)
    profile = (4, suggestion)
    measure.mock_load(rows, profile, require_peak=True)
    _, projected = tr._project(rows, initial, profile)
    expected = list(bytes.fromhex(sha(column)))
    for read, row in zip(reads, projected.values(), strict=True):
        ba1._receipt(row, read, expected)
        require(
            all(type(post["body"].get("entity_id")) is str for post in row["posts"])
            and not (row["admitted"] and row["path"] == "PATH_TYPE_REJECTED"),
            "live_receipt_evidence",
        )
    return list(rows.values())


def checked(column: bytes, raw: bytes, initial: str, mode: str) -> list[dict]:
    """Return intact validated TR1 observations, including both house states."""
    try:
        return _checked(column, _column(column), raw, initial, mode)
    except ERRORS:
        raise Invalid("live_receipt") from None


def _timing(rows):
    return {
        **{field: proof.latencies(rows, field) for field in TIMES},
        "max_in_flight": rows[-1]["max_in_flight"],
    }


def _semantic(row):
    # Exclude only AC7's three top-level volatile fields. Keep nested clocks,
    # typed JSON values, order of effects, replies and observed after-state.
    return encode({key: value for key, value in row.items() if key not in VOLATILE})


def compare(
    column: bytes, forward: bytes, reverse: bytes, initial: str, mode: str
) -> dict:
    """Count differing slots once each. Only counts and latencies leave here."""
    try:
        reads = _column(column)
        a = _checked(column, reads, forward, initial, mode)
        b = _checked(column, reads, reverse, initial, mode)
        return dict(
            n=len(reads),
            divergent=sum(
                _semantic(x) != _semantic(y) for x, y in zip(a, b, strict=True)
            ),
            forward=_timing(a),
            reverse=_timing(b),
        )
    except ERRORS:
        raise Invalid("live_consistency") from None
