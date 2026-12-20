"""WT102-S. Per-position observations of synthetic WT102-I crops.

The caller authenticates the catalog, traversals and inert FT58 receipts.
A CT2 worker return is a complete observation, including empty text. It
does not establish decoder EOS. Full describes nominal wave coverage only,
independent of VAD closure, transcript or route. Partial observations retain
lexical and proposal diagnostics. Only BA1 supplies a room for qualification.
Neither matching nor a veto flag is an authorization or evidence of action.
"""

import numpy as np

import ct2_catalog as catalog
import ct2_reads
from experiment import Invalid, require
import fresh_detection
import fresh_proposals
from hybrid_run import encode, sha
import measure
import transfer_score
from voice_design_capture import BAD
import whisper_edges_router as route
import whisper_edges_words as lexical
from whisper_edges_words import ARMS, ORDERS, VIEWS

FIELDS = tuple(
    "n missing failed unpublished full partial empty read reference_words "
    "word_errors exact initial_nexa_correct initial_nexa_without_address "
    "named_reference named_intent named_values qualified target_eligible "
    "named_values_full qualified_full accepted_named_proposal proposal "
    "accepted_named_proposal_lost_marker rival_to_nexa named_without_address "
    "veto_required".split()
)


def _grid(suite, slots, pcm, layout):
    require(
        type(suite) is str
        and suite in catalog.ft97.COUNTS
        and type(slots) is type(layout) is list
        and len(slots) == len(layout) == catalog.ft97.COUNTS[suite]
        and all(type(s) is tuple and len(s) == 3 for s in slots)
        and type(pcm) is dict,
        "wt102s_grid",
    )
    cases = [case for case, _, _ in slots]
    if suite == "ba1":
        transfer_score._cases({c["id"]: c for c in cases})
    elif suite == "vd54":
        require(encode(cases) == encode(lexical._design()), "wt102s_design")
        holes = [i for i, (_, x, _) in enumerate(slots) if x is None]
        require(holes == lexical._HOLES[suite], "wt102s_holes")
    else:
        fresh_detection._grid([(c, m, x) for c, x, m in slots])

    keys = {}
    for i, ((case, wave, marks), row) in enumerate(zip(slots, layout, strict=True)):
        require(
            type(row) is dict
            and row.keys() == {"slot", "key", *VIEWS}
            and type(row["slot"]) is int
            and row["slot"] == i,
            "wt102s_position",
        )
        if wave is None:
            require(
                suite != "ba1"
                and (suite != "vd54" or marks is None)
                and row["key"] is None
                and all(row[v] is None for v in VIEWS),
                "wt102s_hole",
            )
            continue
        catalog.voice._validate(wave)
        require(
            not wave.flags.writeable
            and wave.dtype.metadata is None
            and row["key"] == sha(wave)
            and all(type(marks[k]) is int for k in ("onset", "end", "samples"))
            and 0 <= marks["onset"] < marks["end"] <= marks["samples"] == wave.size,
            "wt102s_wave",
        )
        if suite != "vd86":  # VD86-M already checks the WAV and profile.
            # _validate already required exact S16 units and rejected -0 and +1.
            units = (wave * np.float32(32768)).astype("<i2")
            require(
                sha(catalog.ft97.to_wave(units.tobytes())) == marks["sha256"]
                and ("pcm_sha256" not in marks or sha(units) == marks["pcm_sha256"])
                and (
                    encode(case) == encode(marks)
                    if suite == "ba1"
                    else "pcm_sha256" in marks
                    and marks["profile"] == ("near", "far")[i % 2]
                    and marks.get("wav")
                    == f"forward-{case['id']}-{marks['profile']}.wav"
                ),
                "wt102s_binding",
            )
        for view in VIEWS:
            part = row[view]
            if part is None:
                continue
            # Check the exact unpadded span without retaining another PCM bank.
            span = part["start"], part["end"], part["closed"]
            expected = catalog.fresh._put({}, wave, span, native=view == "native")
            require(type(part) is dict and part == expected, "wt102s_interval")
            keys[expected["key"]] = None
    require(list(keys) == list(pcm), "wt102s_keys")
    return [measure.words(c["text"]) for c in cases]


def _columns(pcm, tapes, receipts):
    require(type(tapes) is dict and tapes.keys() == set(ORDERS), "wt102s_orders")
    texts, columns = {}, {}
    for order in ORDERS:
        tape = tapes[order]
        require(type(tape) is dict and tape.keys() == set(ARMS), "wt102s_arms")
        columns[order] = {}
        for arm in ARMS:
            column = {}
            for row in ct2_reads.validate(tape[arm], pcm, order):
                text = row["text"]
                digest = route.router.key(text)
                require(texts.setdefault(digest, text) == text, "wt102s_collision")
                # True selects the returned-text branch of the shared scorers.
                # Realign even reverse traversals by crop identity, never by row.
                column[row["key"]] = (text, True)
            columns[order][arm] = column
    require(
        type(receipts) is dict and receipts.keys() == texts.keys(), "wt102s_receipts"
    )
    for digest in texts:
        route._receipt(digest, receipts[digest])
    return columns


def _cell(slot, ref, part, column, receipts, full, partial):
    case, wave, _ = slot
    read = None if part is None else column[part["key"]]
    scores = lexical._score(ref, read, wave is None)
    flags = route._observation(case, part, column, receipts)
    # Sparse route flags are intentional only when no words reached the router.
    routed = read is not None and not scores["empty"]
    require(
        all(type(n) is int and n >= 0 for n in scores.values())
        and all(type(b) is bool for b in flags.values())
        and (flags.get("read", False) is routed)
        and flags.get("missing", False) == (part is None)
        and flags.get("empty", False) == bool(scores["empty"])
        and type(full) is type(partial) is bool
        and int(full) + int(partial) == int(part is not None)
        and not scores["truncated"],
        "wt102s_flags",
    )
    # Missing and empty crops have sparse router flags. They still carry the
    # entire reference denominator, including for controls and failed synthesis.
    observed = (
        scores
        | flags
        | dict(
            full=full,
            partial=partial,
            named_values_full=full and flags.get("named_values", False),
            qualified_full=full and flags.get("qualified", False),
        )
    )
    must = (
        set(FIELDS) - {"missing", "read"}
        if routed
        else {
            "n",
            "failed",
            "unpublished",
            "reference_words",
            "word_errors",
            "named_reference",
            "initial_nexa_correct",
            "initial_nexa_without_address",
            "target_eligible",
        }
    )
    require(must <= observed.keys(), "wt102s_fields")
    return {field: int(observed.get(field, 0)) for field in FIELDS}


def observe(suite, slots, pcm, layout, tapes, receipts):
    """Return cells[order][view][arm][slot] of nonnegative integer counters."""
    try:
        refs = _grid(suite, slots, pcm, layout)
        columns = _columns(pcm, tapes, receipts)
        cells = {order: {} for order in ORDERS}
        for view in VIEWS:
            spans, _ = fresh_proposals._coverage(slots, layout, view)
            for order in ORDERS:
                cells[order][view] = {
                    arm: [
                        _cell(
                            slot,
                            refs[i],
                            layout[i][view],
                            column,
                            receipts,
                            i in spans["full"],
                            i in spans["partial"],
                        )
                        for i, slot in enumerate(slots)
                    ]
                    for arm, column in columns[order].items()
                }
        return cells
    except BAD:
        raise Invalid("wt102s_input") from None
