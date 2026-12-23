"""HX923. One ordered arm and direction of the synthetic HX904 FT63 replay.

The caller authenticates the BA1 bank, PCM, occurrence schedule, reader
receipts and binary, and binds each named file to that schedule externally.
Identical scripts can have identical keys and bytes even in different
occurrences. Each still gets its own attempt. A receipt alone cannot prove
which of those identical attempts produced it. No real devices or permissions.
"""

from copy import deepcopy

from bridge_proof_inputs import FRAME
import delivery_echo_run as echo
from experiment import Invalid, require
from hybrid_run import encode, sha
from journey_identity import digest
import lost_prompt_wire as pj
import secondary_wire as wk
import temporal_reads_frame as hx
from verifier_pass import _native
from voice_design_capture import BAD


def _stamp(cases, scripts):
    # Canonical JSON sorts maps and encodes tuples as lists. Preserve both
    # insertion orders and require the occurrence pair type independently.
    require(type(cases) is type(scripts) is dict and _native(cases), "hx923_maps")
    require(
        all(
            type(k) is str
            and type(pair) is tuple
            and len(pair) == 2
            and type(pair[0]) is str
            and _native(pair[1])
            for k, pair in scripts.items()
        ),
        "hx923_pair",
    )
    return sha(encode([list(cases.items()), list(scripts.items())]))


def _script(case, p):
    echo.receipts._payload(case, p)
    # FT63 also supports other models, states, clocks and optional retries.
    # HX919 supplied one unmodified WLA reading under the WK366 assumptions.
    samples = p["samples"]
    bound = samples // 16 + wk._DELIVERY_MS
    require(
        p["model"] == "silent"
        and p["initial"] == case["initial"]
        and not p["ambiguous"]
        and (p["kind"] == 5 or p["shadow"] == "")
        and wk._TRIGGER_MS * 16 <= samples <= case["samples"]
        and samples % (FRAME // 2) == 0
        and p["bound_age_ms"] == bound
        and p["age_ms"] == bound - wk._TRIGGER_MS
        and len(p["reads"]) == 1
        and echo.inputs._read(p["reads"][0]) == p["reads"][0]
        and all(echo.inputs._f32(p[k], 0, 1) == p[k] for k in ("score", "rms")),
        "hx923_script",
    )


def _blocks(bound, scripts):
    # FT63 indexes by case id and checks unique script keys per batch.
    # Close a contiguous prefix before either identity would repeat.
    payloads, occurrences, keys, size = {}, [], set(), 0
    for occurrence, (wave, p) in scripts.items():
        require(
            digest(occurrence) and wave in bound,
            "hx923_occurrence",
        )
        _script(bound[wave], p)
        length = len(encode(p))
        if payloads and (
            wave in payloads
            or p["key"] in keys
            or len(payloads) == echo.BATCH
            or size + length > echo.stage.LIMIT
        ):
            yield occurrences, payloads, echo._batch(list(payloads.values()))
            payloads, occurrences, keys, size = {}, [], set(), 0
        payloads[wave] = p
        occurrences.append(occurrence)
        keys.add(p["key"])
        size += length
    if payloads:
        yield occurrences, payloads, echo._batch(list(payloads.values()))


def _source(stored, batches):
    return (
        type(stored) is dict
        and stored.keys() == batches.keys()
        and all(type(k) is str and type(v) is bytes for k, v in stored.items())
    )


def evaluate(cases, scripts, execute, stored=None):
    """Preflight all scripts. Return files, input digests, PJ87 scores and rows.

    Files are numbered from batch-0000.jsonl. Scores and decoded FT63 rows
    follow the occurrence keys in traversal order. A stored run never executes.
    """
    try:
        before = _stamp(cases, scripts)
        # The callback can mutate and restore its inputs between batches.
        # Bind both the bodies and their verifiers to one private snapshot.
        manifest, schedule = deepcopy((cases, scripts))
        require(_stamp(manifest, schedule) == before, "hx923_snapshot")
        bound = {k: hx._case(case) for k, case in manifest.items()}
        require(
            all(type(k) is str and k == c["id"] for k, c in bound.items()),
            "hx923_cases",
        )
        batches = {
            f"batch-{i:04d}.jsonl": block
            for i, block in enumerate(_blocks(bound, schedule))
        }
    except BAD:
        raise Invalid("hx923_inputs") from None
    require(
        (not batches or callable(execute))
        if stored is None
        else _source(stored, batches),
        "hx923_source",
    )
    saved = None if stored is None else stored.copy()
    files, inputs, scores, rows = {}, {}, {}, {}
    for name, (occurrences, payloads, body) in batches.items():
        raw = execute(body) if saved is None else saved[name]
        try:
            original = echo.evaluate(raw, bound, payloads)
            for occurrence, wave, line in zip(
                occurrences, payloads, raw[:-1].split(b"\n"), strict=True
            ):
                row = echo.stage.record(line, "ft63_record")
                rows[occurrence] = row
                scores[occurrence] = pj._score81(
                    bound[wave], payloads[wave], row, original[wave]
                )
        except BAD:
            raise Invalid("hx923_output") from None
        files[name], inputs[name] = raw, sha(body)
    try:
        unchanged = _stamp(cases, scripts) == before
    except (Invalid, *BAD):
        unchanged = False
    require(
        unchanged and (saved is None or (_source(stored, batches) and stored == saved)),
        "hx923_changed",
    )
    return files, inputs, scores, rows
