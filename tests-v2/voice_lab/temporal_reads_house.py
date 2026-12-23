"""HX940. In-memory FT63 replay of two synthetic HX904 reading passes.

The caller authenticates HX927, the readers, code and executable, then seals
and compares the entire proof externally. A valid receipt for identical input
bytes cannot on its own identify the attempt that produced it. Neither a
literal match nor a simulated result grants permission for any action.
"""

from copy import deepcopy

from experiment import Invalid, require
from hybrid_run import encode, sha
from temporal_reads_bank import Bank
from temporal_reads_scripts import build
from temporal_reads_simulator import evaluate
from verifier_pass import _native
from voice_design_capture import BAD

_ORDERS = ("forward", "reverse")


def _identity(bank, columns):
    require(
        type(bank) is Bank
        # A tuple could otherwise replace a required list without changing
        # the encoded binding, making the same bank impossible to reopen.
        and all(
            map(
                _native,
                (bank.cases, bank.positions, bank.deliveries, bank.rows, bank.evidence),
            )
        )
        and type(columns) is dict
        and tuple(columns) == _ORDERS
        and all(
            type(order) is str
            and type(pair) is tuple
            and len(pair) == 2
            and all(type(d) is dict and _native(d) for d in pair)
            for order, pair in columns.items()
        ),
        "hx940_columns",
    )
    return dict(
        binding=bank.binding(),
        columns={
            order: dict(
                wla_sha256=sha(encode(list(wla.items()))),
                nano_sha256=sha(encode(list(nano.items()))),
            )
            for order, (wla, nano) in columns.items()
        },
    )


def _saved(stored):
    require(
        type(stored) is dict
        and all(type(k) is str and type(v) is bytes for k, v in stored.items()),
        "hx940_files",
    )
    return stored.copy()


def _arm(cases, plan, prefix, execute, saved, files):
    prior = (
        None
        if saved is None
        else {
            name.removeprefix(prefix): raw
            for name, raw in saved.items()
            if name.startswith(prefix)
        }
    )
    raw_files, inputs, scores, rows = evaluate(
        cases, plan, execute if saved is None else None, stored=prior
    )
    refs = list(plan)
    require(
        list(scores) == list(rows) == refs and list(raw_files) == list(inputs),
        "hx940_order",
    )
    # FT63 has verified one LF-terminated output per input in batch order.
    # Partition by count: script keys and even entire batch bodies can repeat.
    cursor, batches = 0, []
    for name, raw in raw_files.items():
        n = raw.count(b"\n")
        batch = refs[cursor : cursor + n]
        body = b"".join(encode(plan[ref][1]) for ref in batch)
        require(len(batch) == n > 0 and sha(body) == inputs[name], "hx940_batch")
        cursor += n
        require(prefix + name not in files, "hx940_files")
        files[prefix + name] = raw
        batches.append(
            dict(
                file=prefix + name,
                n=n,
                refs_sha256=sha(encode(batch)),
                input_sha256=inputs[name],
                output_sha256=sha(raw),
            )
        )
    require(cursor == len(refs), "hx940_count")
    proof = dict(
        n=cursor,
        scripts_sha256=sha(encode([[ref, key, p] for ref, (key, p) in plan.items()])),
        batches=batches,
    )
    return proof, (scores, rows)


def run(bank, columns, execute, *, stored=None):
    """Return flat files, text-free proof and private in-memory results.

    Forward/reverse identify the input readings. Both passes keep the HX936
    publication order and evaluate Parakeet first, Nano second. Stored files
    are looked up by exact name regardless of insertion order. No execution
    is possible in that mode.
    """
    saved = None if stored is None else _saved(stored)
    require(saved is not None or callable(execute), "hx940_execute")
    try:
        before = _identity(bank, columns)
        # Bind both passes before the first callback, including future arms.
        snapshot, readings = deepcopy((bank, columns))
        require(_identity(snapshot, readings) == before, "hx940_changed")
        prepared = {order: build(snapshot, *readings[order]) for order in _ORDERS}
    except BAD:
        raise Invalid("hx940_input") from None

    require(
        all(tuple(plans) == ("parakeet", "nano") for plans, _, _ in prepared.values()),
        "hx940_readers",
    )
    files, runs, results = {}, {}, {}
    for order, (plans, reasons, literals) in prepared.items():
        runs[order], outcomes = {}, {}
        for reader, plan in plans.items():
            runs[order][reader], outcomes[reader] = _arm(
                snapshot.cases, plan, f"{order}-{reader}-", execute, saved, files
            )
        results[order] = reasons, literals, outcomes

    require(saved is None or files == saved, "hx940_files")
    try:
        unchanged = before == _identity(bank, columns) and (
            saved is None or _saved(stored) == saved
        )
    except (Invalid, *BAD):
        unchanged = False
    require(unchanged, "hx940_changed")
    return files, dict(schema="nexa-synthetic-hx940-v1", **before, runs=runs), results
