"""VN99-R. Lexical diagnostics on the fixed synthetic VD86 schedule.

Each traversal stands alone. "all" counts failed waves, absent first clips and
reads lacking EOS as full deletions. "delivered" requires EOS, including empty
hypotheses. Acoustic open/closed counts describe VAD, independently of EOS.
The paired conditional denominator requires EOS on both sides. Gained/lost
means a flag appeared/disappeared, even on controls. A literal_request matches
any full normalized request script in this matrix, not just a verb or a name.
Its truncated counterpart is diagnostic only and never scores as a match.

The caller authenticates both input ledgers, the training sets and the decoder
tape. This module checks in-memory correspondence, not decoder token identity.
No count is a wake, an intent, a permission or an independent speaker trial.
"""

from itertools import combinations

import addressed_words
from experiment import Invalid, require
import fresh_detection as vd
import fresh_intervals as intervals
from hybrid_run import encode, sha
import measure
from voice_design_capture import BAD
import whisper_edges_words as lexical
from whisper_edges_words import ARMS, ORDERS, VIEWS


def _bind(slots, layout, keys):
    require(
        type(slots) is list
        and type(layout) is list
        and len(slots) == len(layout) == vd.SLOTS
        and all(type(s) is tuple and len(s) == 3 for s in slots),
        "vn99r_slots",
    )
    # VD86-M rechecks the sealed scripts, profiles, failures, marks and S16.
    vd._grid([(c, marks, x) for c, x, marks in slots])
    catalog = {}
    for i, ((_, wave, _), row) in enumerate(zip(slots, layout, strict=True)):
        require(
            type(row) is dict
            and row.keys() == {"slot", "key", *VIEWS}
            and type(row["slot"]) is int
            and row["slot"] == i,
            "vn99r_position",
        )
        if wave is None:
            require(
                row["key"] is None and all(row[v] is None for v in VIEWS),
                "vn99r_hole",
            )
            continue
        require(
            not wave.flags.writeable
            and wave.flags.c_contiguous
            and wave.dtype.metadata is None
            and row["key"] == sha(wave),
            "vn99r_wave",
        )
        for view in VIEWS:
            part = row[view]
            if part is None:
                continue
            # Rebuild one crop at a time, without retaining a second PCM bank.
            span = part["start"], part["end"], part["closed"]
            actual = intervals._put({}, wave, span, native=view == "native")
            require(type(part) is dict and actual == part, "vn99r_interval")
            catalog[actual["key"]] = None
    require(
        type(keys) is list
        and 1 <= len(keys) <= lexical.inputs.MAX_INPUTS
        and all(type(k) is str for k in keys)
        and keys == list(catalog),
        "vn99r_keys",
    )


def _overlap(layout, refs, info):
    """Check membership across views, repeated scripts, holes and WLA2 union."""
    waves = [r["key"] for r in layout]
    holes = [i for i, k in enumerate(waves) if k is None]
    clips = {v: [r[v]["key"] if r[v] else None for r in layout] for v in VIEWS}
    empty = lexical.inputs._hits(waves, set())
    trains = ("wla1", "wla2_extra", "wla2")
    require(
        type(info) is dict
        and encode({k: v for k, v in info.items() if k not in trains})
        == encode(
            dict(
                scheduled=vd.SLOTS,
                missing_positions=holes,
                present={v: sum(k is not None for k in c) for v, c in clips.items()},
                same_generator=0,
                model=empty,
                voice=empty,
                activity_source=intervals.ACTIVITY_SOURCE,
                independent_validation=False,
            )
        ),
        "vn99r_overlap",
    )
    texts = [tuple(words) for words in refs]
    matched = []
    for arm in trains:
        data = info[arm]
        require(
            type(data) is dict
            and data.keys() == {"training", "normalized_text", "wave_pcm", "clip_pcm"}
            and type(data["training"]) is int
            and data["training"] == (4320 if arm == "wla2" else 2160)
            and data["clip_pcm"].keys() == set(VIEWS),
            "vn99r_training",
        )
        seen = {}
        matched.append(
            (
                lexical._hits(data["normalized_text"], texts, seen),
                lexical._hits(data["wave_pcm"], waves, seen),
                *(lexical._hits(data["clip_pcm"][v], clips[v], seen) for v in VIEWS),
            )
        )
    for j, (first, extra, both) in enumerate(zip(*matched, strict=True)):
        require(first | extra == both and (j == 0 or not first & extra), "vn99r_union")
    clean = set(range(vd.SLOTS)).difference(*matched[-1])
    counts = lexical._counts({k: info[k] for k in trains})
    return clean, set(holes), counts


def _groups(slots, layout, refs, clean, failed):
    def select(field, value):
        return {i for i, (case, _, _) in enumerate(slots) if case[field] == value}

    request = select("request", True)
    control = select("request", False)
    named = {i for i in control if refs[i][:1] == ["nexa"]}
    ref = select("cohort", "reference")
    off = select("goal", "f02")
    groups = dict(
        request=request,
        control=control,
        named_control=named,
        unnamed_control=control - named,
        reference=ref,
        variant=request - ref,
        off_local=off,
        off_literal=off & ref,
        off_variant=off - ref,
        desk_off_literal=ref & select("goal", "f04"),
        missed={i for i in request - failed if layout[i]["native"] is None},
        clean_request=clean & request,
        clean_control=clean & control,
    )
    for split in ("design", "evaluation"):
        part = select("split", split)
        for name in ("request", "control", "off_local", "off_literal", "off_variant"):
            groups[f"{split}/{name}"] = part & groups[name]
        for j, profile in enumerate(vd.PROFILES):
            ids = part & set(range(j, vd.SLOTS, len(vd.PROFILES)))
            for name in ("request", "control", "off_literal"):
                groups[f"{split}/{profile}/{name}"] = ids & groups[name]
    for j, profile in enumerate(vd.PROFILES):
        ids = set(range(j, vd.SLOTS, len(vd.PROFILES)))
        for name in ("request", "control", "off_local", "off_literal"):
            groups[f"{profile}/{name}"] = ids & groups[name]
    return groups


def _simple(column, ids):
    scores, subsets = column

    def total(selected):
        counts = addressed_words._summed(scores, ids & selected)
        n = counts["n"]
        counts["exact_pct"] = round(100 * counts["exact"] / n, 2) if n else None
        return counts

    return dict(
        all=total(ids),
        delivered=total(subsets["delivered"]),
        **{
            k: len(ids & selected)
            for k, selected in subsets.items()
            if k not in ("all", "delivered")
        },
    )


def _pair(left, right, ids):
    def delta(indices):
        pairs = lexical._paired(left, right, indices)
        row = {
            k: pairs[k]
            for k in (
                "n",
                "fewer_errors",
                "more_errors",
                "removed_errors",
                "added_errors",
            )
        }
        for name in (
            "exact",
            "initial_nexa",
            "initial_nexa_without_address",
            "truncated",
        ):
            for change in ("gained", "lost"):
                row[f"{name}_{change}"] = pairs[name][change]
        for a, b, change in ((left, right, "gained"), (right, left, "lost")):
            row[f"literal_request_{change}"] = sum(
                b[0][i]["literal_request"] > a[0][i]["literal_request"] for i in indices
            )
        return row

    a, b = left[1], right[1]
    return dict(
        appeared=len(ids & (b["present"] - a["present"])),
        disappeared=len(ids & (a["present"] - b["present"])),
        all=delta(ids),
        both_delivered=delta(ids & a["delivered"] & b["delivered"]),
    )


def _pass(layout, keys, arms, refs, groups, failed):
    requests = {tuple(refs[i]) for i in groups["request"]}
    cells = {}
    for arm in ARMS:
        reads = dict(zip(keys, arms[arm], strict=True))
        matches = {
            k: tuple(measure.words(text)) in requests for k, (text, _) in reads.items()
        }
        for view in VIEWS:
            column = lexical._column(refs, layout, view, failed, reads)
            for i, scores in column[0].items():
                part = layout[i][view]
                match = part is not None and matches[part["key"]]
                scores["literal_request"] = int(match and not scores["truncated"])
                scores["truncated_literal_request"] = int(match and scores["truncated"])
            cells[view, arm] = column

    def compare(a, b):
        return {g: _pair(cells[a], cells[b], ids) for g, ids in groups.items()}

    return dict(
        by_view={
            v: {
                a: {g: _simple(cells[v, a], ids) for g, ids in groups.items()}
                for a in ARMS
            }
            for v in VIEWS
        },
        by_model_change={
            v: {
                f"{a}_to_{b}": compare((v, a), (v, b)) for a, b in combinations(ARMS, 2)
            }
            for v in VIEWS
        },
        by_view_change={
            a: {
                f"{v}_to_{w}": compare((v, a), (w, a))
                for v, w in combinations(VIEWS, 2)
            }
            for a in ARMS
        },
    )


def _drift(passes, arm):
    a, b = (passes[o][arm] for o in ORDERS)
    pairs = list(zip(a, b, strict=True))
    return dict(
        signals=len(pairs),
        changed=sum(x != y for x, y in pairs),
        text=sum(x[0] != y[0] for x, y in pairs),
        normalized=sum(measure.words(x[0]) != measure.words(y[0]) for x, y in pairs),
        ended=sum(x[1] != y[1] for x, y in pairs),
    )


def report(slots, layout, overlap, keys, passes) -> dict:
    """Use authenticated VN99-I slots and WLA6 decoded columns in canonical order."""
    try:
        _bind(slots, layout, keys)
        lexical._validate(passes, len(keys))
        refs = [measure.words(c["text"]) for c, _, _ in slots]
        require(all(refs), "vn99r_script")
        clean, failed, counts = _overlap(layout, refs, overlap)
        groups = _groups(slots, layout, refs, clean, failed)
        drift = {arm: _drift(passes, arm) for arm in ARMS}
        result = dict(
            schema="nexa-synthetic-vn99-words-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            repeats_are_independent=False,
            activity_source=intervals.ACTIVITY_SOURCE,
            slots=len(slots),
            failed=len(failed),
            signals=len(keys),
            cohorts={g: len(ids) for g, ids in groups.items()},
            overlap=counts,
            between_orders=drift,
            repeats_match=not any(d["changed"] for d in drift.values()),
            **{o: _pass(layout, keys, passes[o], refs, groups, failed) for o in ORDERS},
        )
        require(len(encode(result)) < 4 << 20, "vn99r_limit")
        return result
    except BAD:
        raise Invalid("vn99r_inputs") from None
