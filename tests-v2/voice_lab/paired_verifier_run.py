"""HP1043. Bind two Parakeet passes and replay all nine pairs in FT63.

The external launcher checks the pinned binary SHA, inputs, outputs, source,
both WE4 receipts, inventory and protocol before and after the run. It also
authenticates the index and verifies dependency origins by Git revision.
These functions validate the FT63 replay against those trusted inputs.
A change in Turbo quality counts as drift even for identical text. Parakeet
timings are independent observations. No acoustic parameters are re-estimated.
"""

from itertools import product
import sys

import delivery_echo_run as echo
import delivery_signal_effects as effects
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
import paired_verifier_bank as bank
import paired_verifier_cpu as cpu
from paired_verifier_source import ORDERS, VIEWS


def _keys(mapping, names):
    return type(mapping) is dict and mapping.keys() == set(names)


def _coverage(rows, answers):
    # The bank authenticates the population. Bind its actual observations to
    # both passes so a shared omission cannot look like perfect agreement.
    require(
        type(rows) is list
        and rows
        and all(
            type(r) is dict
            and type(r.get("case")) is dict
            and type(r["case"].get("id")) is str
            and type(r["case"].get("split")) is str
            and type(r.get("position")) is int
            for r in rows
        )
        and len({r["case"]["id"] for r in rows}) == len(rows),
        "hp1043_ids",
    )
    ids = {bank._id(r, i) for r in rows for i in range(len(VIEWS))}
    require(
        len(ids) == len(rows) * len(VIEWS)
        and _keys(answers, ORDERS)
        and all(_keys(arm, ids) for arm in answers.values()),
        "hp1043_grid",
    )


def readings(root, source, receipts):
    require(_keys(receipts, ORDERS), "hp1043_receipts")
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
    for order, seq in (("forward", jobs), ("reverse", reversed_jobs)):
        values = cpu.verify(receipts[order], seq)
        require(list(values) == [k for k, _ in seq], "hp1043_order")
        answers[order] = values
    _coverage(rows, answers)
    return rows, answers


def _complete(row):
    # Require observations, not a particular outcome or quality threshold.
    item, primary = row.get("item"), row.get("primary")
    fields = {"text", *bank.words._QUALITY}
    return (
        type(item) is dict
        and type(item.get("shadow")) is str
        and type(item.get("reads")) is list
        and len(item["reads"]) == 1
        and _keys(item["reads"][0], fields)
        and _keys(primary, ORDERS)
        and all(
            _keys(arm, VIEWS) and all(_keys(read, fields) for read in arm.values())
            for arm in primary.values()
        )
    )


def drift(rows, answers):
    """Report discrepancies without choosing a pass or disclosing any words."""

    _coverage(rows, answers)
    require(
        all(_complete(r) for r in rows)
        and all(
            type(pair) is tuple
            and len(pair) == 2
            and type(pair[0]) is str
            and type(pair[1]) in (int, float)
            and 0 < pair[1] <= sys.float_info.max
            for arm in answers.values()
            for pair in arm.values()
        ),
        "hp1043_grid",
    )
    try:
        for r in rows:
            bank.words._read(r["item"]["reads"][0])
            for arm in r["primary"].values():
                for read in arm.values():
                    bank.words._read(read)
    except (OverflowError, ValueError, TypeError):
        raise Invalid("hp1043_values") from None
    native = VIEWS.index("native")

    def reference(o):
        return sum(
            answers[o][bank._id(r, native)][0] != r["item"]["shadow"] for r in rows
        )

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
    cases = {k: r["case"] for k, r in index.items()}
    baseline = {k: r["baseline"] for k, r in index.items()}
    expected = {k: fj.oracle(c) for k, c in cases.items()}
    series = {pair: "-".join(pair) + ".jsonl" for pair in product(ORDERS, VIEWS, VIEWS)}
    require(
        stored is None
        or (
            _keys(stored, series.values())
            and all(type(v) is bytes for v in stored.values())
        ),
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
        # "original" keeps the pair already installed in sources.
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
    """Run FT63 or verify the supplied batches without executing the binary."""
    rows, answers = readings(root, source, receipts)
    require(not any(drift(rows, answers).values()), "hp1043_drift")
    target, stamp = echo._target(binary, pin)
    files, inputs, columns = _trials(root, binary, stamp, rows, answers, stored)
    require(echo._target(binary, pin) == (target, stamp), "hp1043_target")
    return rows, answers, files, inputs, columns
