"""WK340-W. Read complete, externally sealed WK334 synthetic receipts in memory.

The caller binds the binary revision and every file to its order and arm.
A reply never selects the version. Parsed rows remain private to the caller.
Only two expected clarification replies change under PJ87. All observations
still come from FT63, including the no-credit time probe and control effects.
"""

import delivery_echo_run as echo
from experiment import Invalid, require
from hybrid_run import encode
import lost_delivery as wk
import prompt_reference
from voice_design_capture import BAD

_CLARIFICATIONS = ("ask_climate", "ask_scene")
_CREDIT = ("correct_reply", "hit", "complete")


def _score81(case, payload, row, original):
    prior = echo.receipts._payload(case, payload)
    current = prompt_reference.oracle(case, payload["initial"])
    if case["expected"] not in _CLARIFICATIONS:
        require(encode(current) == encode(prior), "wk340w_oracle")
        return original
    reply = current["reply"]
    require(
        prior["kind"] == "clarification"
        and type(reply) is str
        and bool(reply.strip())
        and reply != prior["reply"]
        and encode(current) == encode(dict(prior, reply=reply)),
        "wk340w_oracle",
    )
    # FT63 has verified the very same row and supplied its wire turn flag.
    score = echo.receipts._score(case, payload, row, original["turn"], current)
    require(
        encode(score) == encode({**original, **{k: score[k] for k in _CREDIT}}),
        "wk340w_credit",
    )
    return score


def verify(cases, entries, pcm, reads, stored, version):
    """Return scores and original parsed rows, both in WK334 canonical order."""
    require(type(version) is int and version in (60, 81), "wk340w_version")
    require(type(stored) is dict and stored.keys() == set(wk.RECEIPTS), "wk340w_files")
    files = stored.copy()
    try:
        bound, closed, before, batches = wk._plan(cases, entries, pcm, reads)
        scores, rows = {}, {}
        for order in wk.ORDERS:
            scores[order], rows[order] = {}, {}
            for arm in wk.ARMS:
                name = f"{order}-{arm}.jsonl"
                payloads, _ = batches[name]
                raw = files[name]
                # Keep the original frame, sequence, input digest, wire and
                # receipt checks. Reparse the immutable bytes to retain rows
                # without having to fork the verifier or rewrite any evidence.
                original = echo.evaluate(raw, bound, payloads)
                parsed = {
                    k: echo.stage.record(line, "ft63_record")
                    for k, line in zip(payloads, raw[:-1].split(b"\n"), strict=True)
                }
                rows[order][arm] = {k: parsed[k] for k in closed}
                scores[order][arm] = {
                    k: original[k]
                    if version == 60
                    else _score81(bound[k], payloads[k], parsed[k], original[k])
                    for k in closed
                }
        require(
            files == stored and before == wk._stamp(cases, entries, pcm, reads),
            "wk340w_changed",
        )
    except BAD:
        raise Invalid("wk340w_input") from None
    return scores, rows
