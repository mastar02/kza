"""SF-W2-B. Bind MA1's two synthetic reading orders to independent TR1 runs.

The caller authenticates the original streams and the launch seals. Only the
order of whole waves is normalized. TR1 receives the resulting bytes and must
echo their exact digest in every receipt, including on the reverse pass.
"""

from itertools import product

import boundary_proof as proof
import dual_phase_events as phase
import dual_phase_score as score
import endpoint_report as ep
import ma1_reserve as bank
import ma1_score as ma
import pair_safety_inputs as pair
import transition_diff as diff
import transition_score as tr
from experiment import Invalid, require
from hybrid_run import encode

FILES = {
    f"{initial}-{arm}-{mode}.jsonl"
    for initial, arm, mode in product(tr.INITIALS, phase.ARMS, proof.MODES)
}
_TIMES = ("decision_ms", "observation_ms")
_SHARED = ("reads", "latency_ms", "cpu_ms", "reread_ms", "reread_padding_ms")


def _keys(events):
    return [(event["id"], i) for event in events for i in range(len(event["clips"]))]


def _slots(raw, keys):
    # Size is determined by the actual publications, not by AC7's historical
    # maximum. A case without any delivery contributes no receipt or read.
    require(
        type(raw) is bytes
        and 0 < len(raw) <= proof.MAX
        and raw.count(b"\n") == len(keys)
        and b"\x00" not in raw
        and all(
            line.startswith(b"{") and line.endswith(b"}")
            for line in raw[:-1].split(b"\n")
        ),
        "sfw2_records",
    )
    return ep._slots(raw, keys)


def _bind(order, cases, events, columns):
    require(type(order) is str and order in phase.ORDERS, "sfw2_direction")
    reverse = order == "reverse"
    arms = phase.ARMS[::-1] if reverse else phase.ARMS
    require(
        type(cases) is dict
        and type(events) is dict
        and type(columns) is dict
        and tuple(events) == tuple(columns) == arms,
        "sfw2_layout",
    )
    grid = dict(reversed(cases.items())) if reverse else dict(cases)
    bank.validate_grid(grid)
    native, normalized, reads, shared = {}, {}, {}, {}
    for arm in phase.ARMS:
        stream, raw = events[arm], columns[arm]
        require(type(stream) is list, "sfw2_events")
        direct = native[arm] = stream[::-1] if reverse else stream.copy()
        phase._capture(grid, direct)
        # Verify the input order before projecting it. Sorting first could
        # conceal an already transposed stream or a swapped pair of clips.
        rows = _slots(raw, _keys(stream))
        require(raw == b"".join(map(encode, rows.values())), "sfw2_encoding")
        ordered = reads[arm] = {}
        for event in direct:
            key = event["id"]
            for i, clip in enumerate(event["clips"]):
                row = ordered[key, i] = rows[key, i]
                pair._read(event, i, row)
                for read in row["reads"]:
                    read["text"].encode("utf-8")
                # endpoint_reads.batch shares the full inference (timers
                # included) for an interval, not its delivery metadata.
                interval = (key, clip["start"], clip["end"])
                inference = encode([row[k] for k in _SHARED])
                require(
                    shared.setdefault(interval, inference) == inference, "sfw2_shared"
                )
        normalized[arm] = b"".join(map(encode, ordered.values()))
    return (grid, native, normalized), reads


def canonical(order, cases, events, columns):
    """Return a new manifest-ordered view without editing any source rows."""
    try:
        return _bind(order, cases, events, columns)[0]
    except ma.ERRORS:
        raise Invalid("sfw2_binding") from None


def _receipts(column, reads, body, mode):
    rows = _slots(body, reads)
    proof.bind_receipts(column, rows.values(), proof.MODES[mode])
    # The TR1 Rust harness reports integer ms within its per-slot 30 s budget.
    require(
        all(
            all(type(r[k]) is int for k in _TIMES)
            and 0 <= r["decision_ms"] <= r["observation_ms"] <= 30_000
            for r in rows.values()
        ),
        "sfw2_clock",
    )
    return rows


def _run(inputs, bodies):
    require(type(inputs) is tuple and len(inputs) == 3, "sfw2_inputs")
    (grid, events, columns), reads = _bind("forward", *inputs)
    reports, timing = {}, {}
    for arm in phase.ARMS:
        capture = {r["id"]: r for r in events[arm]}
        states = reports[arm] = {}
        for initial in tr.INITIALS:
            modes = states[initial] = {}
            for mode, suggestion in proof.MODES.items():
                filename = f"{initial}-{arm}-{mode}.jsonl"
                rows = _receipts(columns[arm], reads[arm], bodies[filename], mode)
                # MA1 checks TR1's initial state, slot identities, overlap,
                # confirmation and publication bindings before scoring.
                modes[mode] = ma.summarize(
                    grid,
                    capture,
                    reads[arm],
                    rows,
                    initial=initial,
                    profile=(4, suggestion),
                )
                timing[filename] = {
                    **{k: proof.latencies(rows.values(), k) for k in _TIMES},
                    "max_in_flight": max(r["max_in_flight"] for r in rows.values()),
                }
    return reports, timing


def summarize(inputs, bodies):
    """Score all 48 conditions. Latencies are per mock condition, never pooled."""
    try:
        diff._keys(inputs, phase.ORDERS)
        diff._keys(bodies, phase.ORDERS)
        for inventory in bodies.values():
            diff._keys(inventory, FILES)
        reports, timing = {}, {}
        for order in phase.ORDERS:
            reports[order], timing[order] = _run(inputs[order], bodies[order])
        return score.summarize(reports) | dict(timing=timing)
    except ma.ERRORS:
        raise Invalid("sfw2_house_binding") from None
