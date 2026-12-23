"""HC1093. Synthetic upper bounds for monotone acoustic wake rules.

No live gate, fit export or private input. The population deliberately excludes
every waveform with a native threshold crossing, including late crossings.
"""

from collections import Counter
from pathlib import Path

import background_crossings as reference
import background_inputs as inputs
import background_panel as panel
import hybrid_run
import transfer_acoustics
from experiment import Invalid, require
from hybrid_run import encode, sha
from transfer_acoustics import BANK_MIN, PRIMARY_MIN

_PROTOCOL = "bece7b238dc73eadfbd9a97b9ee339898608693aac6d69fb53376ece3742a8e2"
_CONTROLS = dict(
    unaddressed=602,
    prohibition=88,
    withdrawal=32,
    other_request=124,
    mention=60,
    deferred=12,
    invalid_or_ambiguous=64,
)
# Cross-check against the original census, before and after exclusions.
_NONE = {"tune": (40, 234), "guard": (0, 434), "holdout": (44, 104)}
_GROUPS = ("requests", "f02", "f04", "controls", *_CONTROLS)


def _frontier(rows, protected, width):
    """Accept a wave if any row lacks a weakly dominating protected row.

    Sweep by descending primary. Insert protected rows before querying equal
    values. For three scores a Fenwick tree stores prefix maxima of P12 in
    descending bank order. With two scores we only need the maximum bank.
    """
    require(width in (2, 3) and protected and protected <= rows.keys(), "hc1093_scope")
    ranks = {}
    if width == 3:
        values = {p[1] for points in rows.values() for p in points}
        ranks = {v: i for i, v in enumerate(sorted(values, reverse=True), 1)}
    best = [-1.0] * (len(ranks) + 1 if ranks else 2)
    ordered = sorted(
        (p[0], key in protected, ranks[p[1]] if ranks else 1, p[width - 1], key)
        for key, points in rows.items()
        for p in points
    )
    hits = set()
    for _, insert, i, value, key in reversed(ordered):
        if insert:
            while i < len(best):
                best[i] = max(value, best[i])
                i += i & -i
        elif key not in hits:
            while i:
                if best[i] >= value:
                    break
                i -= i & -i
            else:
                hits.add(key)
    return hits


def _peaks(rows):
    return {
        k: (tuple(map(max, zip(*points, strict=True))),) for k, points in rows.items()
    }


def _bounds(rows, peaks, protected):
    require(protected and protected <= rows.keys(), "hc1093_scope")
    limits = tuple(map(max, zip(*(peaks[k][0] for k in protected), strict=True)))
    result = {}
    for width in (2, 3):
        either = {
            k
            for k, (p,) in peaks.items()
            if any(p[j] > limits[j] for j in range(width))
        }
        wave = _frontier(peaks, protected, width)
        frame = _frontier(rows, protected, width)
        require(
            either <= wave & frame and not protected & (wave | frame), "hc1093_limits"
        )
        result.update(
            {f"either{width}": either, f"wave{width}": wave, f"frame{width}": frame}
        )
    require(
        all(result[k + "2"] <= result[k + "3"] for k in ("either", "wave", "frame")),
        "hc1093_nested",
    )
    return result


def _data(root, reverse):
    data = inputs.prepare(root)
    require(
        type(data) is inputs.Bank and data.binding() == reference.BANK, "hc1093_source"
    )
    count = Counter()
    frames = 0
    rows, labels = {}, {}
    for k in reversed(data.cases) if reverse else data.cases:
        case = data.cases[k]
        groups = panel._groups(k, case)
        split = case["split"]
        require(split in _NONE, "hc1093_split")
        tags = groups[1:]
        if not case["request"]:
            require(case["control"] in _CONTROLS, "hc1093_control")
            tags = (*tags, case["control"])
        count.update(tags)
        ticks = data.frames[k]
        frames += len(ticks)
        if any(f.primary >= PRIMARY_MIN or f.bank >= BANK_MIN for f in ticks):
            continue
        require(not data.events["normal"][k]["clips"], "hc1093_published")
        rows[k] = tuple((t.primary, t.bank, t.probe) for t in ticks)
        labels[k] = (split, tags)
    require(
        count == Counter(requests=222, controls=982, f02=28, f04=20, **_CONTROLS)
        and frames == 156963
        and len(rows) == 856
        and all(
            sum(g in tags for _, tags in labels.values()) == n
            for g, n in (("f02", 8), ("f04", 6))
        )
        and data.binding() == reference.BANK,
        "hc1093_census",
    )
    for s, expected in _NONE.items():
        require(
            tuple(
                sum(sp == s and g in tags for sp, tags in labels.values())
                for g in ("requests", "controls")
            )
            == expected,
            "hc1093_partition",
        )
    return rows, labels


def _counts(labels, outcomes):
    table = {}
    for split in (*_NONE, "total"):
        groups = {}
        for group in _GROUPS:
            ids = {
                k
                for k, (s, tags) in labels.items()
                if (split == "total" or split == s) and group in tags
            }
            groups[group] = {
                "n": len(ids),
                **{k: len(ids & ok) for k, ok in outcomes.items()},
            }
        table[split] = groups
    return table


def _pass(root, reverse):
    rows, labels = _data(root, reverse)
    peaks = _peaks(rows)
    trials = {}
    audit = {}
    for pool in ("tune", "all"):
        arms = {}
        for group in ("unaddressed", "controls"):
            protected = {
                k
                for k, (s, tags) in labels.items()
                if (pool == "all" or s == "tune") and group in tags
            }
            scores = _bounds(rows, peaks, protected)
            arms[group] = _counts(labels, scores)
            audit[pool, group] = scores
            for parent in ((pool, "unaddressed"), ("tune", group)):
                if parent in audit:
                    require(
                        all(v <= audit[parent][k] for k, v in scores.items()),
                        "hc1093_population",
                    )
        trials[pool] = arms
    matched = [
        [pool, group, {k: sorted(v) for k, v in a.items()}]
        for (pool, group), a in audit.items()
    ]
    return dict(
        counts=trials,
        observations_sha256=sha(encode([sorted(labels.items()), matched])),
    )


def _source():
    here = Path(__file__)
    modules = (inputs, panel, reference, hybrid_run, transfer_acoustics)
    require(
        all(Path(m.__file__) == here.with_name(m.__name__ + ".py") for m in modules),
        "hc1093_module",
    )
    require(
        reference.BANK
        == "d35d5cb6a74db129e6ed7aa3792d28dc5d41dd35d99e12e34694a19055b6abb9"
        and PRIMARY_MIN == 0.4000000059604645
        and BANK_MIN == 0.550000011920929,
        "hc1093_baseline",
    )
    files = (
        here,
        here.with_name("WAKE_LIMITS.md"),
        *(Path(m.__file__) for m in modules),
    )
    try:
        require(
            all(p.parent == here.parent and p.resolve(strict=True) == p for p in files),
            "hc1093_path",
        )
        source = {p.name: sha(p.read_bytes()) for p in files}
    except OSError:
        raise Invalid("hc1093_path") from None
    require(source["WAKE_LIMITS.md"] == _PROTOCOL, "hc1093_protocol")
    return source


def evaluate(root: Path):
    files = _source()
    first = _pass(root, False)
    require(encode(first) == encode(_pass(root, True)), "hc1093_order")
    reopened = inputs.prepare(root)
    require(
        type(reopened) is inputs.Bank
        and reopened.binding() == reference.BANK
        and files == _source(),
        "hc1093_final",
    )
    return dict(
        schema="hc1093-v1",
        bank_sha256=reference.BANK,
        source=files,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        reverse_equal=True,
        **first,
    )
