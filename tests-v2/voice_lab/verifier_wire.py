"""WT455-W. Replay the representable type-5 requests of one sealed WT453 bank.

The caller binds cases, sources, the complete ordered digest inventory, reader
passes, binary and named receipts to external seals. Identical FT63 scripts
cannot identify a reader or order by themselves. No verifier time is added to
the source clock. No missing primary, tail or permission is synthesized.
"""

import math

import delivery_echo_run as echo
from experiment import Invalid, require
from hybrid_run import encode, sha
from journey_identity import digest
from lost_prompt_wire import _score81
from secondary_wire import ARMS, ORDERS, PRIMARY, RECEIPTS, WITNESSES
import verifier_effects as effects
from voice_design_capture import BAD

_ALTERNATES = WITNESSES[1:]


def _stamp(cases, positions, alternates):
    # encode sorts object members. Include both the case and PCM orders.
    columns = [list(alternates[a][o]) for a in _ALTERNATES for o in ORDERS]
    return sha(
        encode([list(cases.items()), list(positions.items()), alternates, columns])
    )


def _alternates(alternates):
    require(effects._keys(alternates, _ALTERNATES), "wt455w_alternates")
    keys = None
    for engine in _ALTERNATES:
        require(effects._keys(alternates[engine], ORDERS), "wt455w_orders")
        for order in ORDERS:
            d = alternates[engine][order]
            require(type(d) is dict and d, "wt455w_pcm")
            if keys is None:
                keys = tuple(d)
                require(all(map(digest, keys)), "wt455w_digest")
            require(tuple(d) == keys, "wt455w_pcm")
            for item in d.values():
                require(
                    effects._keys(item, ("text", "latency_ms"))
                    and type(item["text"]) is str
                    and type(item["latency_ms"]) is float
                    and math.isfinite(item["latency_ms"])
                    and 0 < item["latency_ms"] < 2**64 / 1_000_000,
                    "wt455w_alternate",
                )
                require(echo.receipts._text(item["text"], 8192), "ft63j_input")
    return set(keys)


def _binding(case, pos, keys):
    require(
        effects._keys(pos, ("id", "kind", "representable", "readings"))
        and pos["id"] == case["id"]
        and pos["kind"] == "secondary"
        and pos["representable"] is True
        and effects._keys(pos["readings"], PRIMARY)
        and all(effects._keys(block, ORDERS) for block in pos["readings"].values()),
        "wt455w_position",
    )
    for block in pos["readings"].values():
        for r in block.values():
            require(
                effects._keys(r, ("bits", "condition", "clip"))
                and effects._keys(r["clip"], ("entry", "item", "shadow_ms")),
                "wt455w_reading",
            )
    first = pos["readings"]["base"]["forward"]
    entry = first["clip"]["entry"]
    require(
        effects._keys(
            entry,
            ("key", "kind", "begin", "end", "complete", "leading_cut", "ambiguous"),
        )
        and entry["key"] in keys
        and digest(entry["key"])
        and type(entry["kind"]) is int
        and entry["kind"] == 5
        and entry["complete"] is True
        and type(entry["begin"]) is type(entry["end"]) is int
        and 0 <= entry["begin"] < entry["end"] <= case["samples"]
        and first["condition"]
        == dict(
            id=case["id"],
            initial=case["initial"],
            scene="solo",
            model="silent",
            fault="none",
        ),
        "wt455w_interval",
    )
    for block in pos["readings"].values():
        for r in block.values():
            clip = r["clip"]
            item = clip["item"]
            require(
                encode(r["condition"]) == encode(first["condition"])
                and encode(clip["entry"]) == encode(entry)
                and type(clip["shadow_ms"]) is int
                and 0 <= clip["shadow_ms"] < 2**32
                and item["kind"] == 5
                and item["samples"] == entry["end"] - entry["begin"]
                and item["leading_speech_cut"] is entry["leading_cut"]
                and item["ambiguous"] is entry["ambiguous"] is r["bits"]["ambiguous"]
                and r["bits"]["coverage"] is True,
                "wt455w_reading",
            )


def _cell(case, row, witness, alternates, order):
    clip = row["clip"]
    item = clip["item"]
    ms = clip["shadow_ms"]
    if witness != "parakeet":
        reading = alternates[witness][order][clip["entry"]["key"]]
        item = dict(item, shadow=reading["text"])
        ms = reading["latency_ms"]
    return dict(payload=echo.payload(case, row, item, "silent"), latency_ms=ms)


def _plan(cases, positions, alternates):
    require(
        type(cases) is dict
        and 0 < len(cases) <= echo.BATCH
        and type(positions) is dict
        and tuple(cases) == tuple(positions),
        "wt455w_cases",
    )
    keys = _alternates(alternates)
    for k, c in cases.items():
        _binding(c, positions[k], keys)
    baseline, arms = {}, {}
    for primary in PRIMARY:
        rows = {
            o: {k: p["readings"][primary][o] for k, p in positions.items()}
            for o in ORDERS
        }
        baseline[primary] = {
            o: {k: r["bits"] for k, r in column.items()} for o, column in rows.items()
        }
        arms[primary] = {
            w: {
                o: {k: _cell(cases[k], r, w, alternates, o) for k, r in column.items()}
                for o, column in rows.items()
            }
            for w in WITNESSES
        }
        effects._inventory(cases, baseline[primary], arms[primary])

    batches = {}
    for order in ORDERS:
        reverse = order == "reverse"
        for arm in reversed(ARMS) if reverse else ARMS:
            primary, witness = arm.split("-")
            column = arms[primary][witness][order]
            payloads = {
                k: column[k]["payload"] for k in (reversed(cases) if reverse else cases)
            }
            batches[f"{order}-{arm}.jsonl"] = (
                column,
                payloads,
                echo._batch(list(payloads.values())),
            )
    return baseline, arms, batches


def evaluate(cases, positions, alternates, execute, stored=None):
    """Preflight 18 batches, then acquire or verify immutable receipts in memory."""
    require(
        callable(execute) if stored is None else effects._keys(stored, RECEIPTS),
        "wt455w_source",
    )
    saved = None if stored is None else stored.copy()
    try:
        baseline, arms, batches = _plan(cases, positions, alternates)
        stamp = _stamp(cases, positions, alternates)
    except BAD:
        raise Invalid("wt455w_inputs") from None

    files, inputs = {}, {}
    for name, (column, payloads, body) in batches.items():
        raw = execute(body) if saved is None else saved[name]
        try:
            if saved is None:
                require(stamp == _stamp(cases, positions, alternates), "wt455w_changed")
            prior = echo.evaluate(raw, cases, payloads)
            for k, line in zip(payloads, raw[:-1].split(b"\n"), strict=True):
                row = echo.stage.record(line, "ft63_record")
                column[k]["score"] = _score81(cases[k], payloads[k], row, prior[k])
        except BAD:
            raise Invalid("wt455w_output") from None
        files[name], inputs[name] = raw, sha(body)
    try:
        require(
            stored == saved and stamp == _stamp(cases, positions, alternates),
            "wt455w_changed",
        )
    except BAD:
        raise Invalid("wt455w_changed") from None
    return (
        {name: files[name] for name in RECEIPTS},
        {name: inputs[name] for name in RECEIPTS},
        {p: effects.report(cases, baseline[p], arms[p]) for p in PRIMARY},
    )
