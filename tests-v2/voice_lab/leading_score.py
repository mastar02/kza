"""CV163-S. Compare synthetic first-clip readouts by scheduled FT97 position.

The caller authenticates the slots, first publication, leading policy and
six traversals. A missed or failed position keeps its whole reference as
deletions. Views share the right edge, leading veto and publication status.
The router's veto_required is separate from the recorded leading_speech_cut.
Proposals are inert observations. Neither a proposal nor full nominal
coverage establishes permission, speaker identity or execution.
"""

import causal_voice as voice
import ct2_outcome as outcome
from ct2_outcome import ARMS, ORDERS
import ct2_paired as paired
from experiment import Invalid, require
from fresh_proposals import _coverage
from hybrid_run import encode, sha
import sealed_wire
from voice_design_capture import BAD

VIEWS = ("native", "early", "bounded")
_RISKS = (
    "proposal_partial",
    "accepted_named_proposal_partial",
    "proposal_cut",
    "accepted_named_proposal_cut",
)


def _starts(clip, row):
    """Check the projection without reconstructing Silero or an over-cap trial."""
    start, end = clip["start"], clip["end"]
    early = row["early"]["start"]
    extra = start - early
    eligible = (
        clip["kind"] == 1
        and clip["solo"]
        and not clip["ambiguous"]
        and not clip["leading_speech_cut"]
        and 0 < extra <= 6 * voice.FRAME
        and (end - start > 64_000 or end - early <= 64_000)
    )
    require(
        clip["parent"] is None
        and row["native"]["start"] == start
        and row["bounded"]["start"] == (early if eligible else start),
        "cv163s_starts",
    )


def _grid(slots, pcm, layout):
    require(
        type(pcm) is dict and type(layout) is list and len(layout) == len(slots),
        "cv163s_grid",
    )
    keys, holes = {}, set()
    for i, ((_, wave, marks), row) in enumerate(zip(slots, layout, strict=True)):
        require(
            type(row) is dict
            and row.keys() == {"slot", "key", "clip", *VIEWS}
            and type(row["slot"]) is int
            and row["slot"] == i,
            "cv163s_position",
        )
        clip = row["clip"]
        if wave is None:
            holes.add(i)
            require(row["key"] is clip is None, "cv163s_hole")
        else:
            voice._validate(wave)
            require(
                not wave.flags.writeable
                and wave.dtype.metadata is None
                and wave.size % voice.FRAME == 0
                and type(row["key"]) is str
                and row["key"] == sha(wave)
                and all(type(marks[k]) is int for k in ("samples", "onset", "end"))
                and 0 <= marks["onset"] < marks["end"] <= marks["samples"] == wave.size,
                "cv163s_wave",
            )
        if clip is None:
            require(all(row[v] is None for v in VIEWS), "cv163s_missing")
            continue

        sealed_wire._clip(clip, wave.size // voice.FRAME)
        for view in VIEWS:
            part = row[view]
            require(
                type(part) is dict
                and part.keys() == {"start", "end", "key", "closed"}
                and part["closed"] is None
                and type(part["start"]) is type(part["end"]) is int
                and 0 <= part["start"] <= clip["start"]
                and part["start"] % voice.FRAME == 0
                and part["end"] == clip["end"]
                and part["end"] - part["start"] <= 112_000
                and type(part["key"]) is str
                and part["key"] == sha(wave[part["start"] : part["end"]]),
                "cv163s_crop",
            )
            keys[part["key"]] = None
        _starts(clip, row)
    require(
        holes == sealed_wire._GRIDS.get((len(slots), len(slots) - len(holes))),
        "cv163s_holes",
    )
    # _columns checks the immutable f32le bytes, digests and both tape orders.
    require(list(pcm) == list(keys), "cv163s_keys")


def _column(slots, refs, layout, view, column, receipts, spans):
    rows, texts = [], []
    for i, (slot, ref, row) in enumerate(zip(slots, refs, layout, strict=True)):
        part = row[view]
        cell = outcome._cell(
            slot,
            ref[0],
            part,
            column,
            receipts,
            i in spans["full"],
            i in spans["partial"],
        )
        paired._check(cell, ref)
        cut = int(part is not None and row["clip"]["leading_speech_cut"])
        cell["leading_speech_cut"] = cut
        for field in ("proposal", "accepted_named_proposal"):
            cell[field + "_partial"] = cell[field] * cell["partial"]
            cell[field + "_cut"] = cell[field] * cut
        rows.append(cell)
        texts.append(None if part is None else column[part["key"]][0])
    return rows, texts


def _changes(groups, left, right):
    a, b = left[0], right[0]
    panel = paired._paired(groups, a, b)
    # WT102 counts changed indicators. Raw text can drift with identical scores.
    changed = {
        i for i, (x, y) in enumerate(zip(left[1], right[1], strict=True)) if x != y
    }
    for group, ids in groups.items():
        panel[group]["different_text"] = len(ids & changed)
    for field in _RISKS:
        old = {i for i, c in enumerate(a) if c[field]}
        new = {i for i, c in enumerate(b) if c[field]}
        gained, lost = new - old, old - new
        for group, ids in groups.items():
            panel[group]["gained"][field] = len(ids & gained)
            panel[group]["lost"][field] = len(ids & lost)
    return panel


def _panel(groups, views):
    return dict(
        by_view={
            v: {a: paired._totals(groups, views[v][a][0]) for a in ARMS} for v in VIEWS
        },
        by_model_change={
            v: {
                "base_to_" + a: _changes(groups, views[v]["base"], views[v][a])
                for a in ARMS[1:]
            }
            for v in VIEWS
        },
        by_view_change={
            a: {
                "native_to_" + v: _changes(groups, views["native"][a], views[v][a])
                for v in VIEWS[1:]
            }
            for a in ARMS
        },
    )


def report(suite, slots, pcm, layout, tapes, receipts) -> dict:
    """Report per-order WT102 denominators and paired changes without text or IDs."""
    try:
        refs, groups = paired._catalog(suite, slots)
        _grid(slots, pcm, layout)
        require(
            type(tapes) is dict
            and tuple(tapes) == ORDERS
            and tuple(tapes["forward"]) == ARMS
            and tuple(tapes["reverse"]) == ARMS[::-1],
            "cv163s_schedule",
        )
        columns = outcome._columns(pcm, tapes, receipts)
        spans = {v: _coverage(slots, layout, v)[0] for v in VIEWS}
        cells = {
            o: {
                v: {
                    a: _column(
                        slots, refs, layout, v, columns[o][a], receipts, spans[v]
                    )
                    for a in ARMS
                }
                for v in VIEWS
            }
            for o in ORDERS
        }
        result = dict(
            schema="nexa-synthetic-cv163-score-v1",
            suite=suite,
            slots=len(slots),
            cohorts={g: len(ids) for g, ids in groups.items()},
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            functional_success_measured=False,
            room_scored=suite == "ba1",
            eos_observed=False,
            by_order_change={
                v: {
                    a: _changes(groups, cells["forward"][v][a], cells["reverse"][v][a])
                    for a in ARMS
                }
                for v in VIEWS
            },
            **{o: _panel(groups, cells[o]) for o in ORDERS},
        )
        require(len(encode(result)) < 5 << 20, "cv163s_limit")
        return result
    except BAD:
        raise Invalid("cv163s_input") from None
