"""WK366-W. Synthetic secondary FT63 deliveries under the fixed PJ87 oracle.

The caller authenticates H90, BA1 and the readers, and seals the binary,
each named batch and its output. Identical scripts alone cannot identify a
reader. Verifier latencies stay in the evidence, never in the modeled ages.
The simulated replies and device receipts confer no real authority.
"""

from bridge_proof_inputs import CLIP
import delivery_echo_run as echo
from experiment import Invalid, require
from hybrid_run import encode, sha
import lost_delivery as wk
import lost_prompt_wire as pj
from rebind_reads import timing
import transfer_score
from voice_design_capture import BAD

ORDERS = ("forward", "reverse")
PRIMARY = ("base", "wla1", "wla2")
WITNESSES = ("parakeet", "cohere", "nano")
ARMS = tuple(f"{a}-{b}" for a in PRIMARY for b in WITNESSES)
RECEIPTS = tuple(f"{order}-{arm}.jsonl" for order in ORDERS for arm in ARMS)
_TRIGGER_MS = 2000  # 24 pre-roll frames plus the trigger.
_DELIVERY_MS = 240  # After the end of the clip.


def _stamp(cases, entries, pcm, reads, evidence):
    return wk._stamp(cases, entries, pcm, reads), sha(encode(list(evidence.items())))


def _check(entry, item):
    require(type(item) is dict and item.keys() == {"clip", "witnesses"}, "wk366w_item")
    c, witnesses = item["clip"], item["witnesses"]
    require(
        type(c) is dict
        and c.keys() == CLIP
        and all(type(c[k]) is int for k in ("start", "end", "kind", "shadow_ms"))
        and (c["start"], c["end"]) == (entry["start"], entry["end"])
        and c["end"] - c["start"] >= _TRIGGER_MS * 16
        and c["kind"] == 5
        and 0 <= c["shadow_ms"] < 2**32
        and all(timing(c[k]) and c[k] <= 1 for k in ("rms", "score")),
        "wk366w_clip",
    )
    # VP2 and H90 measured the same Parakeet text on different clocks.
    require(
        type(witnesses) is dict
        and witnesses.keys() == set(WITNESSES)
        and all(
            type(w) is dict
            and w.keys() == {"text", "latency_ms"}
            and timing(w["latency_ms"])
            and (name == "parakeet" or w["latency_ms"] > 0)
            for name, w in witnesses.items()
        )
        and witnesses["parakeet"]["text"] == c["shadow"],
        "wk366w_witness",
    )


def _payload(case, item, reading, witness):
    c = item["clip"]
    samples = c["end"] - c["start"]
    bound_age = samples // 16 + _DELIVERY_MS
    p = dict(
        schema=echo.SCHEMA,
        initial=case["initial"],
        model="silent",
        kind=c["kind"],
        score=echo.inputs._f32(float(c["score"]), 0, 1),
        solo=c["solo"],
        ambiguous=False,
        leading_speech_cut=c["leading_speech_cut"],
        rms=echo.inputs._f32(float(c["rms"]), 0, 1),
        samples=samples,
        shadow=item["witnesses"][witness]["text"],
        command_tail=c["command_tail"],
        age_ms=bound_age - _TRIGGER_MS,
        bound_age_ms=bound_age,
        reads=[reading],
    )
    p["key"] = sha(encode([case["id"], p]))
    echo.receipts._payload(case, p)
    return p


def _plan(cases, entries, pcm, reads, evidence):
    bound = {c["id"]: c for c in transfer_score._cases(cases)}
    closed = wk._closures(bound, entries)
    # Validate all 131 WK314 closures. The 14 cancellations have no H90 pair.
    selected = {e["key"]: e for e in entries if e["origin"] == "new"}
    require(type(evidence) is dict and list(evidence) == list(selected), "wk366w_order")
    for k, entry in selected.items():
        _check(entry, evidence[k])
    before = _stamp(cases, entries, pcm, reads, evidence)
    require(type(reads) is dict and reads.keys() == set(ORDERS), "wk366w_orders")
    batches = {}
    for order in ORDERS:
        columns = reads[order]
        require(
            type(columns) is dict
            and columns.keys() == set(PRIMARY)
            and all(
                type(d) is dict and d.keys() == pcm.keys() for d in columns.values()
            ),
            "wk366w_columns",
        )
        checked = {
            a: {pin: wk._read(r) for pin, r in d.items()} for a, d in columns.items()
        }
        reverse = order == "reverse"
        keys = list(reversed(selected)) if reverse else list(selected)
        for arm in reversed(ARMS) if reverse else ARMS:
            primary, witness = arm.split("-")
            payloads = {
                k: _payload(bound[k], evidence[k], checked[primary][closed[k]], witness)
                for k in keys
            }
            batches[order, arm] = payloads, echo._batch(list(payloads.values()))
    return bound, list(selected), before, batches


def evaluate(cases, entries, pcm, reads, evidence, execute, stored=None):
    """Preflight all 18 batches. A stored run never calls execute."""
    try:
        bound, keys, before, batches = _plan(cases, entries, pcm, reads, evidence)
    except BAD:
        raise Invalid("wk366w_inputs") from None
    require(
        callable(execute)
        if stored is None
        else type(stored) is dict and stored.keys() == set(RECEIPTS),
        "wk366w_source",
    )
    saved = None if stored is None else stored.copy()
    files, inputs = {}, {}
    scores, rows = ({o: dict.fromkeys(ARMS) for o in ORDERS} for _ in range(2))
    for (order, arm), (payloads, body) in batches.items():
        name = f"{order}-{arm}.jsonl"
        raw = execute(body) if saved is None else saved[name]
        try:
            original = echo.evaluate(raw, bound, payloads)
            parsed = {
                k: echo.stage.record(line, "ft63_record")
                for k, line in zip(payloads, raw[:-1].split(b"\n"), strict=True)
            }
            rows[order][arm] = {k: parsed[k] for k in keys}
            scores[order][arm] = {
                k: pj._score81(bound[k], payloads[k], parsed[k], original[k])
                for k in keys
            }
        except BAD:
            raise Invalid("wk366w_output") from None
        files[name], inputs[name] = raw, sha(body)
    try:
        require(
            saved == stored and _stamp(cases, entries, pcm, reads, evidence) == before,
            "wk366w_changed",
        )
    except BAD:
        raise Invalid("wk366w_changed") from None
    return (
        {n: files[n] for n in RECEIPTS},
        {n: inputs[n] for n in RECEIPTS},
        scores,
        rows,
    )
