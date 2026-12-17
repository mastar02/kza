"""VT2. Four synthetic rooms sharing a single verifier, without publication.

Resolution includes queueing and all timeouts. Worker time is available only
on success. These intervals exclude the quiet horizon and final worker drain.
The input events must already be authenticated as MA1 forward-single.
"""

import verifier_cpu as cpu
from experiment import Invalid, require
from phase_repeat_inputs import parse

FIELDS = cpu.FIELDS | {"batch", "slot", "filler", "outcome", "worker_ms"}
INTEGERS = ("clip", "start", "end", "threads", "batch", "slot", "elapsed_ns")
TIMEOUTS = ("permit_timeout", "worker_timeout")


def _read(raw, slots, order, threads):
    require(type(raw) is bytes and raw.endswith(b"\n") and b"\r" not in raw, "ledger")
    reverse = order == "reverse"
    # Reverse *after* appending copies. Batch and slot count from the first
    # call as submitted, even when the first three are the copies.
    sequence = range(len(slots) + 3)
    if reverse:
        sequence = reversed(sequence)
    rows = []
    for pos, (line, index) in enumerate(
        zip(raw[:-1].split(b"\n"), sequence, strict=True)
    ):
        row = parse(line.decode("utf-8"))
        key, j, start, end, text, _ = slots[index % len(slots)]
        require(
            row.keys() == FIELDS
            and all(type(row[k]) is int for k in INTEGERS)
            and row["id"] == key
            and (row["clip"], row["start"], row["end"]) == (j, start, end)
            and row["threads"] == threads
            and row["reverse"] is reverse
            and (row["batch"], row["slot"]) == divmod(pos, 4)
            and row["filler"] is (index >= len(slots))
            and 0 < row["elapsed_ns"] < 2**64
            and type(row["text"]) is str,
            "slot",
        )
        observed = row.pop("text")
        worker = row["worker_ms"]
        if row["outcome"] == "ok":
            observed.encode("utf-8")
            require(
                observed.strip()
                and type(worker) is int
                and 0 <= worker < 2**32
                and worker * cpu.MS <= row["elapsed_ns"],
                "ok",
            )
        else:
            require(
                row["outcome"] in TIMEOUTS and worker is None and observed == "",
                "timeout",
            )
        row["changed"] = row["outcome"] == "ok" and observed != text
        rows.append(row)
    if reverse:
        rows.reverse()
    return rows


def _metrics(rows):
    workers = [r["worker_ms"] for r in rows if r["outcome"] == "ok"]
    return dict(
        **cpu._timings([r["elapsed_ns"] for r in rows]),
        n_filler=sum(r["filler"] for r in rows),
        ok=len(workers),
        worker_p95_ms=cpu._ranks(workers, (95,))[95] if workers else None,
        text_vs_original=sum(r["changed"] for r in rows),
        ok_ge_1800ms=sum(
            r["outcome"] == "ok" and r["elapsed_ns"] >= 1800 * cpu.MS for r in rows
        ),
        **{k: sum(r["outcome"] == k for r in rows) for k in TIMEOUTS},
    )


def _cell(rows, groups):
    return {
        **{
            name: _metrics([rows[i] for i in indices])
            for name, indices in groups.items()
        },
        "filler": _metrics(rows[-3:]),
        "by_slot": {
            str(i): _metrics([r for r in rows if r["slot"] == i]) for i in range(4)
        },
    }


def _blockers(cells, threads):
    reasons = []
    for order, runs in cells.items():
        run = runs[threads]
        for key in (*TIMEOUTS, "text_vs_original", "ok_ge_1800ms"):
            if run["all"][key] or run["filler"][key]:
                reasons.append(f"{order}_{key}")
        # The same 129 original calls, including timeouts, in this order.
        candidate, one = run["all"], runs["1"]["all"]
        if 100 * candidate["p95_ns"] > 85 * one["p95_ns"]:
            reasons.append(f"{order}_p95_ns_insufficient_gain")
        if candidate["p99_ns"] > one["p99_ns"]:
            reasons.append(f"{order}_p99_ns_regression")
    return reasons


def summarize(events, ledgers):
    """Aggregate the six sealed JSONL byte streams keyed by (order, threads).

    The 33 observations per slot include fillers. The all, sf2_losses and
    other groups contain only the original clips (129, 4 and 125). A changed
    successful text is a veto, not a reason to drop a timing or a pass.
    """
    try:
        slots, groups = cpu._original(events)
        require(
            type(ledgers) is dict
            and all(
                type(k) is tuple
                and len(k) == 2
                and type(k[0]) is str
                and type(k[1]) is int
                for k in ledgers
            )
            and ledgers.keys() == {(o, t) for o in cpu.ORDERS for t in cpu.THREADS},
            "grid",
        )
        cells = {
            o: {
                str(t): _cell(_read(ledgers[o, t], slots, o, t), groups)
                for t in cpu.THREADS
            }
            for o in cpu.ORDERS
        }
        return dict(
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            cells=cells,
            blocked_by={key: _blockers(cells, key) for key in ("2", "4")},
        )
    except (Invalid, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise Invalid("verifier_bursts") from None
