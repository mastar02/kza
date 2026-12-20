"""SS120-E. Replay the first synthetic BA1 publication per arm in the FT63 double.

The caller authenticates clips (including start, shadow_ms and the fact that
each is first), CT2 reads and stored files. FT63 binds the ordered case and
payload bytes within each batch. It omits arm, direction, start and verifier
latency. Identical payloads need external file seals to distinguish receipts.
Single-room source and both ages are fixed experimental conditions, not
evidence of real timing. An unpublished position has no trial. A missing
retry stays missing. Scores are FT63-J observations, without claims of
coverage, permission or physical action.
"""

from bridge_proof_inputs import CLIP, FRAME
import delivery_echo as delivery
import delivery_echo_run as echo
from experiment import Invalid, require
from hybrid_run import encode, sha
import transfer_score
from voice_design_capture import BAD

ARMS = ("native", "noisy", "clean", "enhance")
ORDERS = echo.ORDERS
_COUNTS = dict(zip(ARMS, (312, 398, 361, 335), strict=True))
_READ = {"text", "avg_logprob", "compression_ratio", "no_speech_prob"}
_AGE_MS = 240


def _payload(case, clip, read):
    require(type(clip) is dict and clip.keys() == CLIP, "ss120e_clip")
    # Validate the raw fields before JSON encoding for the FT63 key. The
    # authenticated BA1 matrix supplies the case. FT63 rechecks the full wire.
    require(
        type(clip["kind"]) is int
        and clip["kind"] in (1, 5)
        and type(clip["solo"]) is type(clip["leading_speech_cut"]) is bool
        and type(clip["shadow"]) is type(clip["command_tail"]) is str,
        "ft63j_input",
    )
    start, end = clip["start"], clip["end"]
    # SharedShadow::resolve rejects blank verifier output. Elapsed whole
    # milliseconds are a u32 clock reading, independent of sample count.
    require(
        type(start) is type(end) is int
        and 0 <= start < end <= case["samples"]
        and start % FRAME == 0
        and type(clip["shadow_ms"]) is int
        and 0 <= clip["shadow_ms"] < 2**32
        and (
            bool(clip["shadow"].strip())
            if clip["kind"] == 5
            else clip["shadow"] == "" and clip["shadow_ms"] == 0
        ),
        "ss120e_capture",
    )
    # boundary_trace._capture allows one partial frame at the 5 s cap.
    samples = end - start
    cap = 5 * 16_000
    require(
        14 * FRAME <= samples <= 25 * FRAME + cap
        and (
            samples % FRAME == 0
            or (samples >= FRAME + cap and (samples - cap) % FRAME == 0)
        ),
        "ss120e_samples",
    )
    require(type(read) is dict and read.keys() == _READ, "ss120e_read")
    payload = dict(
        schema=echo.SCHEMA,
        initial=case["initial"],
        model="silent",
        kind=clip["kind"],
        score=delivery._f32(clip["score"], 0, 1),
        solo=clip["solo"],
        ambiguous=False,
        leading_speech_cut=clip["leading_speech_cut"],
        rms=delivery._f32(clip["rms"], 0, 1),
        samples=samples,
        shadow=clip["shadow"],
        command_tail=clip["command_tail"],
        age_ms=_AGE_MS,
        bound_age_ms=_AGE_MS + samples // 16,
        reads=[delivery._read(read)],
    )
    payload["key"] = sha(encode([case["id"], payload]))
    echo.receipts._payload(case, payload)
    return payload


def _plan(cases, clips, passes):
    transfer_score._cases(cases)
    require(
        type(clips) is dict
        and clips.keys() == _COUNTS.keys()
        and type(passes) is dict
        and passes.keys() == set(ORDERS)
        and all(type(p) is dict and p.keys() == clips.keys() for p in passes.values()),
        "ss120e_axes",
    )
    keys = {}
    for arm in ARMS:
        group = clips[arm]
        require(
            type(group) is dict
            and len(group) == _COUNTS[arm]
            and list(group) == [k for k in cases if k in group],
            "ss120e_publications",
        )
        keys[arm] = list(group)

    batches = {}
    for order in ORDERS:
        for arm in ARMS:
            column = passes[order][arm]
            canonical = keys[arm]
            require(
                type(column) is dict and list(column) == canonical,
                "ss120e_alignment",
            )
            sequence = canonical if order == "forward" else reversed(canonical)
            payloads = {
                k: _payload(cases[k], clips[arm][k], column[k]) for k in sequence
            }
            batch = echo._batch(list(payloads.values()))
            batches[f"{order}-{arm}.jsonl"] = order, arm, payloads, batch
    return keys, batches


def evaluate(cases, clips, passes, execute, stored=None):
    """Validate all eight batches before any call. Stored mode never executes."""
    try:
        keys, batches = _plan(cases, clips, passes)
    except BAD:
        raise Invalid("ss120e_inputs") from None
    require(
        callable(execute)
        if stored is None
        else type(stored) is dict and stored.keys() == batches.keys(),
        "ss120e_source",
    )
    files, inputs, scores = {}, {}, {order: {} for order in ORDERS}
    for name, (order, arm, payloads, batch) in batches.items():
        raw = execute(batch) if stored is None else stored[name]
        observed = echo.evaluate(raw, cases, payloads)
        files[name] = raw
        inputs[name] = sha(batch)
        scores[order][arm] = {k: observed[k] for k in keys[arm]}
    return files, inputs, scores
