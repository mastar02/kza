"""HP1043. Bind two Parakeet passes and replay all nine pairs in FT63.

The caller supplies two sealed native receipts. No acoustic parameters are
re-estimated. A different quality tuple counts as drift even if the transcript
does not change. The two clock readings are independent observations.
"""

from itertools import product

import delivery_echo_run as echo
import delivery_signal_effects as effects
from experiment import require
import function_journey as fj
from hybrid_run import encode, sha
import paired_verifier_bank as bank
import paired_verifier_cpu as cpu
from paired_verifier_source import ORDERS, VIEWS


def readings(root, source, receipts):
    require(type(receipts) is dict and set(receipts) == set(ORDERS), "hp1043_receipts")
    rows, jobs = bank.prepare(root, source, "forward")
    again, reversed_jobs = bank.prepare(root, source, "reverse")
    require(
        encode(again) == encode(rows)
        and len(jobs) == len(reversed_jobs)
        and all(
            k == z and len(wave) == len(other) and sha(wave) == sha(other)
            for (k, wave), (z, other) in zip(jobs, reversed(reversed_jobs), strict=True)
        ),
        "hp1043_inputs",
    )
    answers = {}
    for order, seq in zip(ORDERS, (jobs, reversed_jobs), strict=True):
        values = cpu.verify(receipts[order], seq)
        require(list(values) == [k for k, _ in seq], "hp1043_order")
        answers[order] = values
    return rows, answers


def drift(rows, answers):
    """Report discrepancies without choosing a pass or disclosing any words."""

    def reference(o):
        return sum(answers[o][bank._id(r, 0)][0] != r["item"]["shadow"] for r in rows)

    def original(o):
        return sum(
            encode(r["primary"][o]["native"]) != encode(r["item"]["reads"][0])
            for r in rows
        )

    return dict(
        native_forward=reference("forward"),
        native_reverse=reference("reverse"),
        original_forward=original("forward"),
        original_reverse=original("reverse"),
        primary=sum(
            encode(r["primary"]["forward"][v]) != encode(r["primary"]["reverse"][v])
            for r in rows
            for v in VIEWS
        ),
        secondary=sum(
            answers["forward"][k][0] != answers["reverse"][k][0]
            for k in answers["forward"]
        ),
    )


def _item(row, answers, order, a, b):
    shadow, _ = answers[order][bank._id(row, VIEWS.index(b))]
    return dict(row["item"], reads=[row["primary"][order][a]], shadow=shadow)


def _trials(root, binary, stamp, rows, answers, stored):
    require(not any(drift(rows, answers).values()), "hp1043_drift")
    index = {r["case"]["id"]: r for r in rows}
    require(len(index) == len(rows) > 0, "hp1043_ids")
    cases = {k: r["case"] for k, r in index.items()}
    baseline = {k: r["baseline"] for k, r in index.items()}
    expected = {k: fj.oracle(c) for k, c in cases.items()}
    series = {pair: "-".join(pair) + ".jsonl" for pair in product(ORDERS, VIEWS, VIEWS)}
    require(
        stored is None or type(stored) is dict and set(stored) == set(series.values()),
        "hp1043_files",
    )
    files, inputs, results = {}, {}, {}
    for (order, a, b), name in series.items():
        keys = tuple(index) if order == "forward" else tuple(reversed(index))
        items = {k: _item(r, answers, order, a, b) for k, r in index.items()}
        payloads = {
            k: echo.payload(cases[k], baseline[k], items[k], "silent") for k in keys
        }
        batch = echo._batch(list(payloads.values()))
        raw = (
            echo.execute(root, binary, stamp, batch) if stored is None else stored[name]
        )
        scored = echo.evaluate(raw, cases, payloads)
        require(tuple(scored) == keys, "hp1043_rows")
        sources = {
            k: {f: v for f, v in item.items() if f != "trace"}
            for k, item in items.items()
        }
        column = effects._column(
            cases,
            baseline,
            sources,
            expected,
            {},
            "original",
            {k: scored[k] for k in index},
        )
        results[order, a, b] = column
        inputs[name] = sha(batch)
        files[name] = raw
    return files, inputs, results


def replay(root, binary, pin, source, receipts, *, stored=None):
    """Validate a sealed batch or produce it once. Only FT63 can run here."""
    rows, answers = readings(root, source, receipts)
    require(not any(drift(rows, answers).values()), "hp1043_drift")
    target, stamp = echo._target(binary, pin)
    files, inputs, columns = _trials(root, binary, stamp, rows, answers, stored)
    require(echo._target(binary, pin) == (target, stamp), "hp1043_target")
    return rows, answers, files, inputs, columns
