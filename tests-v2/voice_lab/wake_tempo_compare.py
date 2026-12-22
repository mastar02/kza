"""WA581. Paired, pre-endpoint opportunities on the fixed WA575 clocks.

The operator authenticates BA1, both WK554 and WA575 traversals and the
WT307 meter tables. No transcriptions, actions, VAD or tuning. A hit is a
threshold crossing on a transformed stream. It does not imply a trigger,
an endpoint, a publication or a correct request. The gate can at most
admit a candidate to a separate full-chain simulation.
"""

from collections import Counter

from experiment import require
from profile_stage import record
import wake_half_frame as study

_KEYS = (
    "id sha256 samples outputs discarded linear40 linear60 expanded40 "
    "expanded60 pcm_sha256 trace_sha256"
).split()
_ARMS = ("linear", "expanded")
_KINDS = ("loose", "strong", "pair", "distinct")
_BASE = {"reference": 36, "variant": 54, "reference_f02": 2, "variant_f02": 8}


def _source(j):
    # Input i can supply exactly floor(9*(i+1)/8) complete outputs.
    return (8 * j + 7) // 9


def _votes(loose, strong, n):
    study._clock(loose, n)
    study._clock(strong, n)
    require(set(strong).issubset(loose), "wa581_nested")
    pair = distinct = False
    for a, b in zip(strong, strong[1:]):
        if b == a + 1:
            pair = True
            distinct |= _source(a) != _source(b)
    return bool(loose), bool(strong), pair, distinct


def _row(raw, case):
    require(type(raw) is bytes and 0 < len(raw) <= 8192, "wa581_line")
    row = record(raw, "wa581_line")
    require(type(row) is dict and list(row) == _KEYS, "wa581_fields")
    require(
        all(type(row[k]) is type(case[k]) and row[k] == case[k] for k in _KEYS[:3])
        and type(row["samples"]) is int
        and 1280 <= row["samples"] <= 400_000
        and row["samples"] % 1280 == 0
        and all(
            type(row[k]) is str and study._PIN.fullmatch(row[k])
            for k in ("sha256", "pcm_sha256", "trace_sha256")
        ),
        "wa581_identity",
    )
    n, tail = divmod(row["samples"] // 1280 * 1440, 1280)
    require(
        type(row["outputs"]) is type(row["discarded"]) is int
        and row["outputs"] == n
        and row["discarded"] == tail,
        "wa581_length",
    )
    return tuple(_votes(row[a + "40"], row[a + "60"], n) for a in _ARMS)


def _count(bucket, votes, meters):
    bucket["waves"] += 1
    for arm, flags in zip(_ARMS, votes, strict=True):
        for kind, value in zip(_KINDS, flags, strict=True):
            bucket[f"{arm}_{kind}"] += value
    if meters is None:
        return
    absent = not meters["published"]
    unseen = not (meters["primary_high"] or meters["extra_high"])
    bucket["observed"] += 1
    bucket["absent"] += absent
    bucket["without_crossing"] += unseen
    for kind, old, new in zip(_KINDS, *votes, strict=True):
        bucket["absent_linear_" + kind] += absent and old
        bucket["absent_expanded_" + kind] += absent and new
        bucket["absent_gain_" + kind] += absent and new and not old
        bucket["absent_loss_" + kind] += absent and old and not new
        if kind in ("pair", "distinct"):
            # Diagnostic only, one vote per already-published WT307 wave.
            # The original stream stays in place. No publication is replayed.
            bucket["published_gain_" + kind] += not absent and new and not old
            bucket["published_loss_" + kind] += not absent and old and not new
        bucket["unseen_linear_" + kind] += unseen and old
        bucket["unseen_expanded_" + kind] += unseen and new


def _screen(buckets):
    require(
        all(buckets[name]["absent"] == expected for name, expected in _BASE.items()),
        "wa581_baseline",
    )
    total = buckets["reference"] + buckets["variant"]
    controls = buckets["control"]
    checks = {
        "literal": buckets["reference_f02"]["absent_expanded_distinct"] > 0,
        "complete_controls": controls.get("observed") == study._SIZES["control"],
        "no_new_control": controls.get("unseen_expanded_pair") == 0,
    }
    for kind in ("pair", "distinct"):
        checks["more_" + kind] = (
            total["absent_expanded_" + kind] > total["absent_linear_" + kind]
        )
        checks["no_loss_" + kind] = total["absent_loss_" + kind] == 0
    return dict(checks=checks, eligible_for_simulation=all(checks.values()))


def report(cases, primary, primary_reverse, forward, reverse, requests, controls=None):
    """Only full control tables count. Missing exposure data block the gate."""
    # WK562 authenticates the shape of both native orders, annotations and
    # meters including the primary count. Reuse exactly those checks.
    base = study.report(cases, primary, primary_reverse, requests, controls)
    for data in (forward, reverse):
        require(
            type(data) is bytes
            and len(data) <= 10 << 20
            and data.endswith(b"\n")
            and data.count(b"\n") == len(cases)
            and b"\r" not in data,
            "wa581_series",
        )
    lines = forward[:-1].split(b"\n")
    require(lines == reverse[:-1].split(b"\n")[::-1], "wa581_repeat")
    buckets = {name: Counter() for name in base}
    for (name, case), line in zip(cases.items(), lines, strict=True):
        cohort = case["cohort"]
        votes = _row(line, case)
        table = controls if cohort == "control" else requests
        meters = None
        if table is not None:
            desk = table["rows"][name]["sessions"]["base-forward"]["desk"]
            meters = dict(zip(study._METERS, desk, strict=True))
        _count(buckets[cohort], votes, meters)
        if cohort != "control" and case["goal"] == "f02":
            _count(buckets[cohort + "_f02"], votes, meters)
    for name, bucket in buckets.items():
        require(
            all(
                bucket.get(k) == base[name].get(k)
                for k in ("waves", "observed", "absent", "without_crossing")
            ),
            "wa581_counts",
        )
    gate = _screen(buckets)
    return dict(groups={k: dict(v) for k, v in buckets.items()}, **gate)
