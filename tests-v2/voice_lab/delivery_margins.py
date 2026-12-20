"""FT67-S. Paired phonetic crossings on the synthetic FT67-I inventory.

Call after p12_increment.contrast has bound both passes to the S16 bytes.
Layout keys identify F32, whereas each reading carries the S16 digest. The
two orders are repeats. A positive requires both selected decisions, never
the base rule, the ideal speech span or an annotation.

Counts use one scheduled wave, except for the distinct input summary.
Every available view contributes to raw counts even on uncertain, clipped
or fragmented waves. Edge effects compare a shorter to a longer margin on
a single complete island with repeatable selections at both ends. No acoustic
crossing implies an addressee, a quiet tail, an action or authorization.
"""

from typing import NamedTuple

from ctc_crops import Evidence
from delivery_edges import F, NAMES, _EDGES
import delivery_reads
from experiment import Invalid, require
from hybrid_run import encode, sha
from p12_increment import decisions
import transfer_overlay as overlay
import transfer_score
from voice_design_capture import BAD
from voice_design_pass import PINS

_STATES = ("absent", "closed", "cap", "cap_eof", "eof")
_MASKS = ("single", "default", "long", "all")
_CLOCK = (
    "onset",
    "open_at",
    "last_end",
    "closed_at",
    "lead_missing",
    "trail_missing",
    "quiet_missing",
    "short_same",
)
_PAIRS = {
    "lead_k2": ("l3k2", "l6k2"),
    "lead_k4": ("l3k4", "l6k4"),
    "keep_l3": ("l3k2", "l3k4"),
    "keep_l6": ("l6k2", "l6k4"),
}


class _Vote(NamedTuple):
    forward: bool
    backward: bool
    score_changed: bool
    kept_changed: bool

    @property
    def both(self):
        return self.forward and self.backward

    @property
    def unstable(self):
        return self.forward != self.backward


def _position(value):
    return type(value) is int and 0 <= value and value % F == 0


def _geometry(row, lengths):
    """Verify internal consistency without consulting case labels or history."""
    state, n, views = row["state"], row["n_intervals"], row["views"]
    require(
        type(row) is dict
        and row.keys()
        == {
            "state",
            "n_intervals",
            "eligible",
            "views",
            "native_ambiguous",
            "native_leading_cut",
            *_CLOCK,
        }
        and state in _STATES
        and type(n) is int
        and n >= 0
        and type(row["eligible"]) is bool
        and type(row["native_ambiguous"])
        is type(row["native_leading_cut"])
        in (bool, type(None))
        and type(views) is dict
        and views.keys() == set(NAMES),
        "ft67s_layout",
    )
    if state == "absent":
        require(
            n == 0
            and not row["eligible"]
            and all(row[k] is None for k in _CLOCK)
            and all(v is None for v in views.values()),
            "ft67s_absent",
        )
        return
    closed = state == "closed"
    start, opened, last = row["onset"], row["open_at"], row["last_end"]
    stop = row["closed_at"] if closed else views["l6k4"]["end"]
    require(
        n > 0
        and all(map(_position, (start, opened, last, stop)))
        and opened - start in (2 * F, 3 * F)
        and opened <= last <= stop
        and stop - max(0, start - 6 * F) <= 80 * F
        and row["eligible"] is (closed and start >= 6 * F)
        and all(
            type(row[k]) is int
            for k in ("lead_missing", "trail_missing", "quiet_missing")
        ),
        "ft67s_clock",
    )
    quiet = (stop - last) // F
    require(
        row["lead_missing"] == max(0, 6 - start // F)
        and row["trail_missing"] == max(0, 4 - quiet)
        and row["quiet_missing"] == 14 - quiet
        and (
            (quiet == 14 and type(row["short_same"]) is bool)
            if closed
            else (
                quiet < 14
                and row["closed_at"] is row["short_same"] is None
                and (state == "cap" or n == 1)
                and (state in ("cap", "cap_eof"))
                == (stop - max(0, start - 6 * F) == 80 * F)
            )
        ),
        "ft67s_boundary",
    )
    spans = {}
    for name, (lead, keep) in zip(NAMES, _EDGES, strict=True):
        v = views[name]
        if not closed and name != "l6k4":
            require(v is None, "ft67s_unclosed")
            continue
        a, b = max(0, start - lead * F), last + keep * F if closed else stop
        require(
            type(v) is dict
            and v.keys() == {"start", "end", "closed", "key"}
            and type(v["start"]) is type(v["end"]) is int
            and (v["start"], v["end"]) == (a, b)
            and v["closed"] is closed
            and type(v["key"]) is str
            and PINS.fullmatch(v["key"])
            and spans.setdefault((a, b), v["key"]) == v["key"]
            and lengths.setdefault(v["key"], b - a) == b - a,
            "ft67s_view",
        )


def _votes(layout, forward, backward):
    lengths = {}
    require(
        type(layout) is dict and layout and all(type(k) is str for k in layout),
        "ft67s_grid",
    )
    for row in layout.values():
        _geometry(row, lengths)
    for order, run in ((False, forward), (True, backward)):
        require(
            type(run) is dict
            and run.keys() == {"runtime", "timing", "load_ms", "reverse", "readings"}
            and run["reverse"] is order
            and type(run["readings"]) is dict
            and run["readings"].keys() == lengths.keys()
            and run["runtime"]["provider"] == "CPUExecutionProvider"
            and type(run["runtime"]["threads"]) is int
            and run["runtime"]["threads"] == 2
            and run["timing"]["audio_ms"] == sum(lengths.values()) / 16,
            "ft67s_pass",
        )
    require(forward["runtime"] == backward["runtime"], "ft67s_runtime")
    votes = {}
    for k in lengths:
        a, b = forward["readings"][k], backward["readings"][k]
        for r in (a, b):
            require(
                type(r) is dict
                and r.keys() == {"pcm", "score", "kept"}
                and type(r["pcm"]) is str
                and PINS.fullmatch(r["pcm"])
                and encode(r["kept"]) == encode(decisions(Evidence(**r["score"]))),
                "ft67s_decision",
            )
        require(a["pcm"] == b["pcm"], "ft67s_signal")
        votes[k] = _Vote(
            a["kept"]["selected"],
            b["kept"]["selected"],
            encode(a["score"]) != encode(b["score"]),
            a["kept"] != b["kept"],
        )
    return votes


def _mask(row, votes):
    single = (
        row["n_intervals"] == 1
        and row["eligible"]
        and row["state"] == "closed"
        and all(v is not None and v["closed"] for v in row["views"].values())
    )
    passed = {name for name, v in row["views"].items() if v and votes[v["key"]].both}
    default = single and "l6k4" in passed
    return dict(
        single=single,
        default=default,
        long=default and "l6k2" in passed,
        all=single and len(passed) == 4,
    )


def masks(layout, forward, backward):
    """Return four nested flags per original key, independent of FJ2 labels."""
    try:
        votes = _votes(layout, forward, backward)
        return {k: _mask(row, votes) for k, row in layout.items()}
    except BAD:
        raise Invalid("ft67s_inputs") from None


def _raw(values):
    return dict(
        present=len(values),
        forward=sum(v.forward for v in values),
        backward=sum(v.backward for v in values),
        both=sum(v.both for v in values),
        neither=sum(not (v.forward or v.backward) for v in values),
        forward_only=sum(v.forward and not v.backward for v in values),
        backward_only=sum(v.backward and not v.forward for v in values),
        score_changed=sum(v.score_changed for v in values),
        kept_changed=sum(v.kept_changed for v in values),
        selected_changed=sum(v.unstable for v in values),
    )


def _group(keys, layout, flags, votes):
    single = {k for k in keys if flags[k]["single"]}
    fragmented = {k for k in keys if layout[k]["n_intervals"] > 1}
    columns, views = {}, {}
    for name in NAMES:
        column = columns[name] = {
            k: votes[v["key"]]
            for k in keys
            if (v := layout[k]["views"][name]) is not None
        }
        passed = {k for k, v in column.items() if v.both}
        views[name] = dict(
            **_raw(column.values()),
            missing=len(keys) - len(column),
            single_both=len(single & passed),
            fragmented_present=len(fragmented & column.keys()),
            fragmented_both=len(fragmented & passed),
            non_single_both=len(passed - single),
        )
    effects = {}
    for name, (left, right) in _PAIRS.items():
        a, b = columns[left], columns[right]
        comparable = {k for k in single if not (a[k].unstable or b[k].unstable)}
        before = {k for k in comparable if a[k].both}
        after = {k for k in comparable if b[k].both}
        effects[name] = dict(
            comparable=len(comparable),
            not_comparable=len(keys) - len(comparable),
            unstable_single=len(single - comparable),
            gained=len(after - before),
            lost=len(before - after),
            both=len(before & after),
            neither=len(comparable - before - after),
        )
    return dict(
        n=len(keys),
        states={s: sum(layout[k]["state"] == s for k in keys) for s in _STATES},
        eligible=sum(layout[k]["eligible"] for k in keys),
        fragmented=len(fragmented),
        masks={m: sum(flags[k][m] for k in keys) for m in _MASKS},
        views=views,
        edges=effects,
    )


def _fits(row, samples):
    # The sealed recording length is independent of the ideal speech span.
    state = row["state"]
    if state == "absent":
        return True
    observed = row["closed_at"] if state == "closed" else row["views"]["l6k4"]["end"]
    if state != "closed" and (observed == samples) != (state != "cap"):
        return False
    return observed + 2 * F * (row["n_intervals"] - 1) <= samples


def report(cases, baseline, layout, forward, backward):
    """Summarize all scheduled waves. Groups can overlap and never select votes."""
    try:
        votes = _votes(layout, forward, backward)
        flags = {k: _mask(row, votes) for k, row in layout.items()}
        rows = transfer_score._cases(cases)
        require(
            type(baseline) is dict
            and list(cases) == list(layout) == list(baseline)
            and sha(encode(baseline)) == delivery_reads.BASELINE
            and all(
                _fits(row, cases[k]["samples"])
                and baseline[k]["bits"]["command"]
                is (row["native_ambiguous"] is not None)
                for k, row in layout.items()
            ),
            "ft67s_history",
        )
        groups = overlay._sets(rows, baseline)
        groups.update(
            all=set(range(len(rows))),
            reference_missed=groups["reference"] & groups["missed"],
            off_missed=groups["off_literal"] & groups["missed"],
            unaddressed=groups["control"] - groups["addressed"],
        )
        for split in sorted({r["split"] for r in rows}):
            groups[f"split/{split}/control"] = {
                i for i in groups["control"] if rows[i]["split"] == split
            }
        return dict(
            schema="nexa-synthetic-ft67s-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            unit="one_wave",
            unique=_raw(votes.values()),
            groups={
                name: _group({rows[i]["id"] for i in ids}, layout, flags, votes)
                for name, ids in groups.items()
            },
        )
    except BAD:
        raise Invalid("ft67s_inputs") from None
