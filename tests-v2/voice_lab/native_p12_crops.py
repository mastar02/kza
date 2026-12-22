"""WK485. Synthetic FJ1 publication changes, independent of action and ASR.

The caller authenticates BA1, both acquisitions and their FJ2 evidence. Compare
the ordered publications on each position, ignoring UUIDs, clocks, scores and
texts. Byte equality or kind alone cannot identify a source, a detector or an
interval. Only two uniquely located first commands support a substitution.

Coverage is FJ1's geometric coverage. For named references the nominal onset
is a sample coordinate, not a bound on the spoken name. The warning from the
publisher is measured separately. No outcome here authorizes action.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import function_journey as fj
import journey_crops
import journey_inputs as inputs
import journey_signal as signal
from experiment import Invalid, require
from sherpa_inputs import CASE
from sherpa_score import _grid, _validate_case

_SIZES = {"reference": 80, "variant": 142, "control": 982}
_ARMS = ("ordinary", "probe")
_INTEGER = {"onset", "end", "samples", "speaker", "seed", "clipped", "pause_ms"}
_TEXT = CASE - _INTEGER - {"length_scale", "request", "named", "action"}


@dataclass(frozen=True)
class _Publication:
    room: str
    pcm: tuple
    interval: dict
    kind: int
    cut: bool
    solo: bool
    ambiguous: bool

    def crop(self):
        return self.room, self.pcm, tuple(sorted(self.interval.items()))

    def identity(self):
        return self.crop(), self.kind, self.cut, self.solo, self.ambiguous


def _mapping(value):
    return type(value) is dict and all(type(k) is str for k in value)


def _matches(row, expected):
    return all(
        k in row and type(row[k]) is type(v) and row[k] == v
        for k, v in expected.items()
    )


def _schedule(cases, cohort, series):
    require(type(cohort) is str and cohort in _SIZES, "wk485_cohort")
    orders = ("forward",) if cohort == "control" else ("forward", "reverse")
    require(
        _mapping(series)
        and series.keys() == set(_ARMS)
        and all(_mapping(d) and d.keys() == set(orders) for d in series.values()),
        "wk485_schedule",
    )
    grid = [(key, split, spec) for split in fj.SPLITS for key, spec in _grid(split)]
    require(
        _mapping(cases) and tuple(cases) == tuple(k for k, _, _ in grid),
        "wk485_bank",
    )
    try:
        for key, split, spec in grid:
            case = cases[key]
            _validate_case(case, key, split, spec)
            labels = fj._annotation(case)
            # _validate_case already checks exact request/named/action booleans.
            require(
                _mapping(case)
                and CASE <= case.keys() <= CASE | labels.keys()
                and all(type(case[k]) is str for k in _TEXT)
                and all(type(case[k]) is int for k in _INTEGER)
                and type(case["length_scale"]) is float
                and 0 <= case["clipped"] <= case["samples"]
                and case["room"] == "escritorio",
                "wk485_case",
            )
            require(_matches(case, labels), "wk485_labels")
    except (KeyError, ValueError, TypeError):
        raise Invalid("wk485_case") from None
    n = _SIZES[cohort]
    for order in orders:
        expected = [
            cfg
            for batch in range((n + 79) // 80)
            for cfg in inputs.schedule(
                cases, dict(inputs.DEFAULTS, arm=cohort, order=order, batch=batch)
            )
        ]
        for arm in _ARMS:
            rows = series[arm][order]
            require(
                type(rows) is list
                and len(rows) == len(expected) == n
                and all(
                    _mapping(row)
                    and _mapping(row.get("case"))
                    and row["case"].keys() == cfg.keys()
                    and _matches(row["case"], cfg)
                    and type(row.get("schema")) is str
                    and row["schema"] == inputs.SCHEMA
                    and type(row.get("events")) is list
                    for row, cfg in zip(rows, expected, strict=True)
                ),
                "wk485_inventory",
            )
    return orders


def _observe(root, case, row):
    events = row["events"]
    intervals = journey_crops.locate(root, case, row)
    publications = []
    for i, interval in intervals.items():
        body = events[i]["body"]
        require(
            type(body["room"]) is str
            and type(body["pcm_sha256"]) is str
            and type(body.get("kind")) is int
            and 1 <= body["kind"] <= 5
            and all(
                type(body.get(k)) is bool
                for k in ("solo", "ambiguous", "leading_speech_cut")
            ),
            "wk485_publication",
        )
        publications.append(
            _Publication(
                body["room"],
                (body["samples"], body["pcm_sha256"]),
                interval,
                body["kind"],
                body["leading_speech_cut"],
                body["solo"],
                body["ambiguous"],
            )
        )
    return tuple(publications)


def _commands(named, onset, publications):
    commands = [p for p in publications if p.kind in signal.COMMANDS]
    first = commands[0] if commands else None
    interval = first.interval if first else {}
    status = interval.get("status")
    unique = status == "unique"
    seen = unique and interval["begin"] <= onset < interval["end"]
    return commands, dict(
        publications=len(publications),
        commands=len(commands),
        command=bool(first),
        no_command=not first,
        noncommand_only=bool(publications and not first),
        multiple=len(commands) > 1,
        primary=bool(first and first.kind == 1),
        recovered=bool(first and first.kind == 4),
        multi_rate=bool(first and first.kind == 5),
        unique=unique,
        absent=status == "absent",
        ambiguous=status == "ambiguous",
        unaligned=status == "unaligned",
        coverage=bool(interval.get("complete")),
        onset_lost=bool(interval.get("leading_lost")),
        end_lost=bool(interval.get("trailing_lost")),
        named_unique=named and unique,
        named_onset_covered=named and seen,
        named_onset_lost=named and unique and not seen,
        leading_speech_cut=bool(first and first.cut),
        ambiguous_source=bool(first and first.ambiguous),
        solo=bool(first and first.solo),
    )


def _position(named, onset, left, right):
    old, before = _commands(named, onset, left)
    new, after = _commands(named, onset, right)
    a = old[0] if old else None
    b = new[0] if new else None
    both = bool(a and b)
    comparable = before["unique"] and after["unique"]
    same_pcm = both and a.pcm == b.pcm
    kind_changed = both and a.kind != b.kind
    gained = not before["coverage"] and after["coverage"]
    lost = before["coverage"] and not after["coverage"]
    # A,B -> B is a withdrawal. A,B -> B,B adds a new occurrence of B.
    added = Counter(p.identity() for p in new) - Counter(p.identity() for p in old)
    paired = dict(
        new_command_identity=bool(added),
        publication_changed=left != right,
        # Only compare common command ordinals. A background event can
        # change the publication sequence without replacing a command.
        crop_changed=any(p.crop() != q.crop() for p, q in zip(old, new, strict=False)),
        extra=not a and bool(b),
        lost=bool(a) and not b,
        more_commands=both and after["commands"] > before["commands"],
        fewer_commands=both and after["commands"] < before["commands"],
        both=both,
        unresolved=both and not comparable,
        same_crop=comparable and a.crop() == b.crop(),
        substituted=comparable and a.crop() != b.crop(),
        different_pcm=both and not same_pcm,
        kind_changed=kind_changed,
        same_pcm_other_kind=same_pcm and kind_changed,
        room_changed=both and a.room != b.room,
        coverage_gained=gained,
        coverage_lost=lost,
        unique_coverage_gained=comparable and gained,
        unique_coverage_lost=comparable and lost,
        named_onset_lost=before["named_onset_covered"] and after["named_onset_lost"],
        named_onset_gained=before["named_onset_lost"] and after["named_onset_covered"],
        warning_added=both and not a.cut and b.cut,
        warning_removed=both and a.cut and not b.cut,
    )
    return dict(before=before, after=after, paired=paired)


def _panel():
    return dict(
        n=0,
        **{
            k: dict.fromkeys(fields, 0)
            for k, fields in _position(False, 0, (), ()).items()
        },
    )


def _pair(cases, left, right, union, *, repeat=False, control=False):
    groups = {goal: _panel() for goal in ("all", "f02", "f04")}
    veto = defaultdict(int)
    for key, a in left.items():
        case = cases[key]
        row = _position(case["named"], case["onset"], a, right[key])
        for goal in ("all", case["goal"]):
            if goal not in groups:
                continue
            panel = groups[goal]
            panel["n"] += 1
            for section, counts in row.items():
                for field, n in counts.items():
                    panel[section][field] += n
        moves = row["paired"]
        if repeat:
            reasons = dict(
                repeat_publication=moves["publication_changed"],
                repeat_crop=moves["crop_changed"],
            )
        elif control:
            reasons = dict(new_control_command=moves["new_command_identity"])
        else:
            reasons = dict(lost_command=moves["lost"] or moves["fewer_commands"])
        for reason, blocked in reasons.items():
            if blocked:
                union[reason].add(key)
                veto[reason] += 1
    return dict(groups=groups, veto=dict(veto))


def report(root: Path, cases: dict, cohort: str, series: dict) -> dict:
    """Count waves per arm comparison and per repeat. Vetoes union by key.

    publications and commands count events. Other fields count positions.
    Extra and lost refer to presence of a command. Later publications affect
    multiplicity and repeat stability, never the first command's coverage.
    coverage_gained/lost count changes of certified coverage, including gain
    or loss of publication or uniqueness. unique_coverage_gained/lost compare
    geometry only where both first command intervals are uniquely located.

    lost_command vetoes a lower number of request commands. An equal-count
    substitution is reported separately. A control vetoes any new command
    identity or additional copy, ignoring background events, order and pure
    withdrawals. Identity binds room, length, digest, interval evidence, kind,
    cut, solo and ambiguity flags. repeat_publication compares the entire
    ordered sequence, including noncommands. repeat_crop isolates crop changes
    at shared command ordinals. These two counts may overlap.
    """
    orders = _schedule(cases, cohort, series)
    views = {
        arm: {
            order: {
                row["case"]["id"]: _observe(root, cases[row["case"]["id"]], row)
                for row in series[arm][order]
            }
            for order in orders
        }
        for arm in _ARMS
    }
    union = defaultdict(set)
    comparisons = {
        order: _pair(
            cases,
            views["ordinary"][order],
            views["probe"][order],
            union,
            control=cohort == "control",
        )
        for order in orders
    }
    repetitions = {}
    if cohort != "control":
        repetitions = {
            arm: _pair(
                cases, views[arm]["forward"], views[arm]["reverse"], union, repeat=True
            )
            for arm in _ARMS
        }
    return dict(
        n=_SIZES[cohort],
        orders=comparisons,
        repetitions=repetitions,
        veto={k: len(v) for k, v in sorted(union.items())},
    )
