"""WLA6-L. Whole-script transcription and initial-name diagnostics only.

Score each scheduled position once per view, arm and direction. Missing waves,
absent clips and truncated reads are full deletions in all. Present includes
truncations. Delivered requires EOS and includes empty or punctuation-only
reads. Empty means no normalized tokens. Nonword_only is its subset with
nonblank text. Open and closed split present by the VAD boundary, never by decoder
termination. Native has no such split. Paired slices use the intersection of
the corresponding populations. Only all can gain by publishing a new crop.

Use measure.words for both references and hypotheses. Initial Nexa is lexical,
including on controls. A name alone is neither a wake nor an accepted intent.
A missed request has a wave but no native delivery, not necessarily no wake.
Clean excludes WLA2 matches to the wave, to any selected crop or to the whole
normalized reference. Synthetic voices can still overlap. Failed is an index
set for accounting only. Its rows retain their own request/control strata.
The caller authenticates PCM, overlap evidence and the original token tape.
"""

from collections import Counter
from pathlib import Path

import addressed_words
from experiment import Invalid, require
from hybrid_run import encode
import journey_inputs
import measure
import transfer_score
from voice_design_capture import BAD
import voice_design_matrix
import voice_design_words
import whisper_edges_inputs as inputs
from whisper_lateral_decode import ARMS

BANKS = ("ba1", "vd54")
ORDERS = ("forward", "reverse")
VIEWS = inputs.VIEWS
_HOLES = {"ba1": [], "vd54": [90, 91, 144, 145]}
_TRAINS = ("wla1", "wla2_extra", "wla2")


def _design():
    return [c.copy() for c in voice_design_matrix.cases() for _ in ("near", "far")]


def cases(root: Path) -> dict:
    """References only, including both profiles of each failed synthesis."""
    return dict(ba1=list(journey_inputs.bank(root).values()), vd54=_design())


def check_order(root: Path, table: dict) -> None:
    """Optional full audit against both sealed generators, without inference."""
    try:
        require(type(table) is dict and table.keys() == set(BANKS), "wla6l_banks")
        for bank, read in zip(BANKS, (inputs._ba1, inputs._vd54), strict=True):
            require(type(table[bank]) is list, "wla6l_cases")
            for case, (source, _, _) in zip(table[bank], read(root), strict=True):
                require(encode(source) == encode(case), "wla6l_order")
    except BAD:
        raise Invalid("wla6l_schedule") from None


def _layout(bank, rows, grid, lengths):
    require(type(grid) is list and len(grid) == len(rows), "wla6l_grid")
    native = Counter()
    frame = inputs.voice.FRAME
    for i, (case, row) in enumerate(zip(rows, grid, strict=True)):
        require(type(row) is dict and row.keys() == set(VIEWS), "wla6l_views")
        limit = case["samples"] if bank == "ba1" else 187 * frame
        spans = {}
        for view in VIEWS:
            part = row[view]
            if part is None:
                continue
            require(
                i not in _HOLES[bank]
                and type(part) is dict
                and part.keys() == {"key", "start", "end", "closed"},
                "wla6l_part",
            )
            k, a, b, closed = (part[s] for s in ("key", "start", "end", "closed"))
            require(
                type(k) is str
                and inputs.vd.PINS.fullmatch(k)
                and type(a) is type(b) is int
                and 0 <= a < b <= limit
                and a % frame == 0
                and lengths.setdefault(k, b - a) == b - a
                and spans.setdefault((a, b), k) == k,
                "wla6l_identity",
            )
            if view == "native":
                require(
                    closed is None
                    and b - a <= inputs.vd.CAPTURE_LIMIT
                    and (
                        b % frame == 0
                        or (
                            bank == "vd54"
                            and b - a >= 80000 + frame
                            and (b - a - 80000) % frame == 0
                        )
                    ),
                    "wla6l_native",
                )
                native[case["cohort"]] += 1
            else:
                require(
                    type(closed) is bool
                    and b % frame == 0
                    and b - a <= inputs.voice._LIMIT * frame,
                    "wla6l_interval",
                )
    require(
        native == dict(reference=44, variant=88, control=180)
        if bank == "ba1"
        else sum(native.values())
        == len({r["native"]["key"] for r in grid if r["native"]})
        == 198,
        "wla6l_native_count",
    )


def _hits(data, values, seen=None):
    positions = data["positions"]
    require(
        type(positions) is list
        and all(
            type(i) is int and 0 <= i < len(values) and values[i] is not None
            for i in positions
        ),
        "wla6l_positions",
    )
    found = {values[i] for i in positions}
    require(encode(inputs._hits(values, found)) == encode(data), "wla6l_hit")
    if seen is not None:
        # The same normalized script (tuple) or PCM key (str) must have the
        # same training membership across all views and both banks.
        for value in values:
            if value is not None:
                hit = value in found
                require(seen.setdefault(value, hit) == hit, "wla6l_membership")
    return frozenset(positions)


def _clean(bank, rows, grid, info, seen):
    """Reconcile component and joint hits without retaining any position in output."""
    require(
        type(info) is dict
        and info.keys()
        == {
            "scheduled",
            "missing_positions",
            "present",
            "same_generator",
            "model",
            "voice",
            *_TRAINS,
        }
        and type(info["scheduled"]) is int
        and info["scheduled"] == len(rows)
        and encode(info["missing_positions"]) == encode(_HOLES[bank])
        and encode(info["present"])
        == encode({v: sum(r[v] is not None for r in grid) for v in VIEWS})
        and encode(info["same_generator"]) == encode(len(rows) if bank == "ba1" else 0),
        "wla6l_overlap",
    )
    models = [c["voice"] if bank == "ba1" else None for c in rows]
    voices = [(c["voice"], c["speaker"]) if bank == "ba1" else None for c in rows]
    require(_hits(info["voice"], voices) <= _hits(info["model"], models), "wla6l_voice")
    waves = [None if i in _HOLES[bank] else i for i in range(len(rows))]
    texts = [tuple(measure.words(c["text"])) for c in rows]
    clips = {v: [r[v]["key"] if r[v] else None for r in grid] for v in VIEWS}
    matched = []
    for arm in _TRAINS:
        item = info[arm]
        require(
            type(item) is dict
            and item.keys() == {"training", "wave_pcm", "normalized_text", "clip_pcm"}
            and type(item["training"]) is int
            and item["training"] == (4320 if arm == "wla2" else 2160)
            and item["clip_pcm"].keys() == set(VIEWS),
            "wla6l_adjustment",
        )
        matched.append(
            (
                _hits(item["wave_pcm"], waves),
                _hits(item["normalized_text"], texts, seen[arm]),
                *(_hits(item["clip_pcm"][v], clips[v], seen[arm]) for v in VIEWS),
            )
        )
    for j, (a, b, both) in enumerate(zip(*matched, strict=True)):
        require(a | b == both and (j == 1 or not a & b), "wla6l_union")
    return frozenset(range(len(rows))).difference(*matched[-1])


def _groups(bank, rows, grid, clean):
    def select(test):
        return frozenset(i for i, c in enumerate(rows) if test(c))

    all_ids = frozenset(range(len(rows)))
    request = select(lambda c: c["request"])
    control = all_ids - request
    ref = select(lambda c: c["cohort"] == "reference")
    off = select(lambda c: c["goal"] == "f02")
    held = select(
        lambda c: c["split"] == ("holdout" if bank == "ba1" else "evaluation")
    )
    failed = frozenset(_HOLES[bank])
    return dict(
        request=request,
        control=control,
        reference=ref,
        variant=request - ref,
        off_local=off,
        off_literal=off & ref,
        off_variant=off - ref,
        desk_off_literal=ref & select(lambda c: c["goal"] == "f04"),
        missed=frozenset(i for i in request - failed if grid[i]["native"] is None),
        holdout_request=held & request,
        holdout_control=held & control,
        clean_request=clean & request,
        clean_control=clean & control,
        failed=failed,
    )


def _catalog(table, layout, overlap):
    require(
        all(
            type(x) is dict and x.keys() == set(BANKS) for x in (table, layout, overlap)
        )
        and all(type(v) is list for v in table.values()),
        "wla6l_banks",
    )
    original = {c["id"]: c for c in table["ba1"]}
    require(
        encode(transfer_score._cases(original)) == encode(table["ba1"])
        and encode(_design()) == encode(table["vd54"]),
        "wla6l_cases",
    )
    lengths, groups = {}, {}
    seen = {arm: {} for arm in _TRAINS}
    for bank in BANKS:
        rows, grid = table[bank], layout[bank]
        _layout(bank, rows, grid, lengths)
        groups[bank] = _groups(
            bank, rows, grid, _clean(bank, rows, grid, overlap[bank], seen)
        )
    require(1 <= len(lengths) <= inputs.MAX_INPUTS, "wla6l_size")
    return groups, list(lengths)


def cohorts(cases, layout, overlap):
    """Return bank -> group -> frozenset of canonical zero-based wave positions."""
    try:
        return _catalog(cases, layout, overlap)[0]
    except BAD:
        raise Invalid("wla6l_cohorts") from None


def _validate(passes, n):
    require(type(passes) is dict and passes.keys() == set(ORDERS), "wla6l_orders")
    for arms in passes.values():
        require(type(arms) is dict and arms.keys() == set(ARMS), "wla6l_arms")
        for col in arms.values():
            require(
                type(col) is list
                and len(col) == n
                and all(
                    type(r) is tuple
                    and len(r) == 2
                    and type(r[1]) is bool
                    and voice_design_words._valid_text(r[0])
                    for r in col
                ),
                "wla6l_reads",
            )


def _score(ref, read, failed):
    present = read is not None
    ended = present and read[1]
    text = read[0] if ended else ""
    hyp = measure.words(text)
    named = ref[:1] == ["nexa"]
    initial = hyp[:1] == ["nexa"]
    return dict(
        n=1,
        reference_words=len(ref),
        word_errors=measure.edits(ref, hyp),
        exact=int(ended and ref == hyp),
        failed=int(failed),
        unpublished=int(not failed and not present),
        truncated=int(present and not ended),
        empty=int(ended and not hyp),
        nonword_only=int(ended and bool(text.strip()) and not hyp),
        named_reference=int(named),
        initial_nexa=int(initial),
        name_alone=int(hyp == ["nexa"]),
        initial_nexa_correct=int(initial and named),
        missed_initial_nexa=int(named and not initial),
        initial_nexa_without_address=int(initial and not named),
    )


def _column(refs, grid, view, failed, reads):
    scores = {}
    subsets = dict(all=set(range(len(grid))), present=set(), delivered=set())
    if view != "native":
        subsets.update(open=set(), closed=set())
    for i, row in enumerate(grid):
        clip = row[view]
        read = None
        if clip:
            read = reads[clip["key"]]
            subsets["present"].add(i)
            if read[1]:
                subsets["delivered"].add(i)
            if view != "native":
                subsets["closed" if clip["closed"] else "open"].add(i)
        scores[i] = _score(refs[i], read, i in failed)
    return scores, subsets


def _paired(a, b, ids):
    left, right = a[0], b[0]
    bins = ("neither", "gained", "lost", "both")

    def pair(k):
        counts = Counter(bins[2 * left[i][k] + right[i][k]] for i in ids)
        return {name: counts[name] for name in bins}

    delta = [right[i]["word_errors"] - left[i]["word_errors"] for i in ids]
    return dict(
        n=len(ids),
        fewer_errors=sum(d < 0 for d in delta),
        more_errors=sum(d > 0 for d in delta),
        equal_errors=delta.count(0),
        removed_errors=sum(-d for d in delta if d < 0),
        added_errors=sum(d for d in delta if d > 0),
        **{
            k: pair(k)
            for k in (
                "exact",
                "initial_nexa",
                "name_alone",
                "initial_nexa_correct",
                "initial_nexa_without_address",
                "truncated",
            )
        },
    )


def _compare(a, b, ids):
    x, y = a[1], b[1]
    return dict(
        appeared=len(ids & (y["present"] - x["present"])),
        disappeared=len(ids & (x["present"] - y["present"])),
        **{k: _paired(a, b, ids & x[k] & y[k]) for k in x},
    )


def _pass(rows, grid, groups, arms, keys):
    refs = [measure.words(c["text"]) for c in rows]
    require(all(refs), "wla6l_script")
    reads = {k: dict(zip(keys, arms[k], strict=True)) for k in ARMS}
    cells = {
        v: {k: _column(refs, grid, v, groups["failed"], reads[k]) for k in ARMS}
        for v in VIEWS
    }
    strata = {k: v for k, v in groups.items() if k != "failed"}

    def simple(column):
        scores, subsets = column
        return {
            g: {
                name: addressed_words._summed(scores, ids & indices)
                for name, indices in subsets.items()
            }
            for g, ids in strata.items()
        }

    def paired(a, b):
        return {g: _compare(a, b, ids) for g, ids in strata.items()}

    return dict(
        by_view={v: {k: simple(cells[v][k]) for k in ARMS} for v in VIEWS},
        vs_base={
            v: {k: paired(cells[v]["base"], cells[v][k]) for k in ARMS[1:]}
            for v in VIEWS
        },
        short_to_pause={k: paired(cells["short"][k], cells["pause"][k]) for k in ARMS},
    )


def _counts(data):
    if type(data) is dict:
        return {
            k: _counts(v)
            for k, v in data.items()
            if k not in ("positions", "missing_positions")
        }
    require(type(data) is int, "wla6l_aggregate")
    return data


def report(cases, layout, overlap, keys, passes):
    """One aggregate per bank, traversal, view, arm and cohort. Never pool orders."""
    try:
        groups, expected = _catalog(cases, layout, overlap)
        require(
            type(keys) is list
            and all(type(k) is str for k in keys)
            and keys == expected,
            "wla6l_catalog",
        )
        _validate(passes, len(keys))
        banks = {
            name: dict(
                cohorts={key: len(ids) for key, ids in groups[name].items()},
                overlap=_counts(overlap[name]),
                **{
                    o: _pass(cases[name], layout[name], groups[name], passes[o], keys)
                    for o in ORDERS
                },
            )
            for name in BANKS
        }
        result = dict(
            schema="nexa-synthetic-wla6-words-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            repeats_are_independent=False,
            signals=len(keys),
            banks=banks,
        )
        require(len(encode(result)) < 8 << 20, "wla6l_limit")
        return result
    except BAD:
        raise Invalid("wla6l_inputs") from None
