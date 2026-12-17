"""SF-W1. Isolate acoustic phase, preserving every cold and warm outcome."""

from collections import Counter
from itertools import product
import struct

from experiment import require
from phase_repeat_inputs import parse

FRAME = 1280
LEADS = (0, *range(30, 41))
VAD = (0, 30, 31, 40)
RATES = {"tempo11": 11, "tempo12": 12}
METHODS = ("primary", *RATES, "extra", "either")
FIELDS = {"id", "sha256", "samples", "lead", "primary", *RATES, "extra", "vad"}


def _series(series, n):
    # On this positive, finite domain unsigned bit order equals f32 order.
    require(
        type(series) is list
        and len(series) == n
        and all(type(t) is int and 0 <= t <= 0x3F800000 for t in series),
        "sfw_series",
    )


def validate(row, case, lead):
    require(
        type(lead) is int
        and lead in LEADS
        and type(row) is dict
        and row.keys() == FIELDS
        and type(row["lead"]) is int
        and row["lead"] == lead
        and type(row["samples"]) is int
        and row["samples"] == case["samples"]
        and row["samples"] > 0
        and row["samples"] % FRAME == 0
        and all(type(row[k]) is str and row[k] == case[k] for k in ("id", "sha256")),
        "sfw_row",
    )
    n = row["samples"] // FRAME + lead
    for key in ("primary", "extra"):
        _series(row[key], n)
    for key, rate in RATES.items():
        _series(row[key], n * rate // 10)
    if lead in VAD:
        _series(row["vad"], n)
    else:
        require(row["vad"] is None, "sfw_vad")
    for i, value in enumerate(row["extra"]):
        # The maximum can be in either of the two calls in a source frame.
        require(
            value
            == max(
                max(row[k][i * r // 10 : (i + 1) * r // 10]) for k, r in RATES.items()
            ),
            "sfw_peak",
        )


def rows(raw, cases, *, reverse=False):
    lines = raw.splitlines()
    require(
        len(lines) == len(cases) * len(LEADS) and b"\n".join(lines) + b"\n" == raw,
        "sfw_count",
    )
    grid = list(product(cases, LEADS))
    if reverse:
        grid.reverse()
    result = {key: {} for key in cases}
    for line, (key, lead) in zip(lines, grid, strict=True):
        row = parse(line)
        validate(row, cases[key], lead)
        result[key][lead] = row
    return result


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def first(scores, threshold):
    low = _bits(threshold)
    return next((i for i, v in enumerate(scores) if v >= low), None)


def age(vad, frame):
    start = max(0, frame - 24)
    index = first(vad[start:frame], 0.35)
    return None if index is None else frame - start - index


def _signal(row, k):
    return row[k][row["lead"] * RATES.get(k, 10) // 10 :]


def _instant(row):
    one = first(_signal(row, "primary"), 0.4)
    two = first(_signal(row, "extra"), 0.55)
    result = dict(
        primary=one,
        extra=two,
        either=min((i for i in (one, two) if i is not None), default=None),
    )
    for key, rate in RATES.items():
        # Convert a completed block back to the source clock. Preserve the
        # fractional residue of the original pre-roll before subtracting it.
        start = row["lead"] * rate // 10
        hit = first(row[key][start:], 0.55)
        result[key] = (
            None if hit is None else ((start + hit + 1) * 10 - 1) // rate - row["lead"]
        )
    require(
        two == min((result[k] for k in RATES if result[k] is not None), default=None),
        "sfw_clock",
    )
    return result


def _checks(block):
    def mismatches(key, period):
        return sum(
            _signal(block[i], key) != _signal(block[i + period], key)
            for i in range(30, 41 - period)
        )

    return dict(
        prefix_hits=sum(
            first(row["primary"][:i], 0.4) is not None
            or first(row["extra"][:i], 0.55) is not None
            for i, row in block.items()
        ),
        primary_pairs=mismatches("primary", 1),
        tempo11_pairs=mismatches("tempo11", 10),
        tempo12_pairs=mismatches("tempo12", 5),
        extra_pairs=mismatches("extra", 10),
    )


def _age_label(vad, tick):
    if tick is None:
        return "absent"
    elapsed = age(vad, tick)
    if elapsed is None:
        return "no_vad"
    return "by_17" if elapsed <= 17 else "at_least_18"


def _trend(cases, key):
    sets = [[m[i][key] for i in range(30, 40)] for m in cases]
    present = [[x for x in a if x is not None] for a in sets]
    histogram = Counter(map(len, present))
    return dict(
        cold=sum(m[0][key] is not None for m in cases),
        by_phase=[sum(a[i] is not None for a in sets) for i in range(10)],
        histogram=[histogram[n] for n in range(11)],
        always=histogram[10],
        never=histogram[0],
        variable=len(cases) - histogram[10] - histogram[0],
        moved=sum(len(set(a)) > 1 for a in present),
        max_shift_frames=max((max(a) - min(a) for a in present if a), default=None),
    )


def _group(waves):
    crossings = [{i: _instant(row) for i, row in block.items()} for block in waves]
    ages = Counter()
    changes = 0
    for block, hits in zip(waves, crossings, strict=True):
        values = [_age_label(block[0]["vad"], hits[i]["extra"]) for i in range(30, 40)]
        ages.update(values)
        changes += len(set(values) - {"absent"}) > 1
    vad = {}
    for lead in VAD[1:]:
        pairs = [(w[0]["vad"], _signal(w[lead], "vad")) for w in waves]
        low = _bits(0.35)
        vad[str(lead)] = dict(
            any_score_changed=sum(a != b for a, b in pairs),
            first_changed=sum(first(a, 0.35) != first(b, 0.35) for a, b in pairs),
            classification_flips=sum(
                (x >= low) != (y >= low)
                for a, b in pairs
                for x, y in zip(a, b, strict=True)
            ),
            frames=sum(len(b) for _, b in pairs),
        )
    return dict(
        n=len(waves),
        crossings={k: _trend(crossings, k) for k in METHODS},
        first_extra_age={
            k: ages[k] for k in ("absent", "no_vad", "by_17", "at_least_18")
        },
        age_category_changed=changes,
        vad_against_cold=vad,
    )


def summarize(cases, forward, reverse):
    require(
        forward.keys() == reverse.keys() == cases.keys()
        and all(
            set(block) == set(LEADS)
            for tape in (forward, reverse)
            for block in tape.values()
        ),
        "sfw_schedule",
    )
    checks = Counter()
    for tape in (forward, reverse):
        for block in tape.values():
            checks.update(_checks(block))
    checks["different_order_rows"] = sum(
        forward[k][i] != reverse[k][i] for k in cases for i in LEADS
    )
    groups = {}
    for group, request in (("requests", True), ("controls", False)):
        selected = [k for k, c in cases.items() if c["request"] is request]
        require(selected, "sfw_population")
        groups[group] = _group([forward[k] for k in selected])
    return dict(
        rows_per_pass=len(LEADS) * len(cases),
        checks=dict(checks),
        phase_controls_passed=not any(checks.values()),
        primary_pass="forward",
        groups=groups,
    )
