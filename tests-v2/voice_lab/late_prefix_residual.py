"""LP6-W. Noise-only counterfactual for a nominally missing BA1 prefix.

The caller authenticates a single pass. FJ3 supplies geometry, FJ1 supplies
risk. A nonzero bound is evidence of a difference, never of intelligibility.
"""

from collections import Counter, defaultdict

import numpy as np

from corpus import FRAME, HZ
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode
import journey_clock
import journey_crops
import journey_inputs
import journey_reasons
from journey_signal import COMMANDS
from late_prefix_pair import _delivery
from signal_views import pcm_units

_ZONE = HZ // 100


def _floor(case):
    """Exactly the noise branch of corpus.mix, including full-track gain."""
    from scipy.signal import lfilter

    size, seed, profile = case["samples"], case["seed"], case["profile"]
    require(
        type(seed) is int
        and case["onset"] == HZ * 12 // 5 + (seed % 4) * 320
        and size == ((case["end"] + FRAME - 1) // FRAME + 66) * FRAME,
        "lp6_recipe",
    )
    samples = np.random.default_rng(seed).normal(size=size)
    noise = lfilter([1], [1, -0.82], samples)
    sigma = np.std(noise)
    require(np.isfinite(sigma) and sigma > 0, "lp6_noise")
    mix = np.zeros(size, dtype=np.float32)
    mix += noise * ((0.0017 if profile == "far" else 0.00055) / sigma)
    # Match the float32 -> PCM_16 path of the corpus writer. The high
    # word comes from a *rounded* signed sample, not floor(x * 32768).
    # The nearest float32 below 1 maps at least 128 units below 2**31.
    # Exclude either rail without imposing an unrelated half-scale limit.
    require(np.all(np.abs(mix) < 1.0), "lp6_noise")
    wide = np.rint(mix.astype(np.float64) * (1 << 31)).astype(np.int64)
    return np.right_shift(wide, 16)


def _metrics(q, floor):
    """All sums are exact. Even 400,000 maximum squared differences fit i64."""
    d = np.abs(np.subtract(q, floor, dtype=np.int64))
    # Two units cover the common high-word truncation, the intermediate
    # rounding and float32 mixing. Subtract and square in signed int64.
    r = np.maximum(d - 2, 0)
    zones = np.maximum.reduceat(d, np.arange(0, len(d), _ZONE))
    hits = np.flatnonzero(zones > 2)
    first = "none"
    if hits.size:
        first = next(
            tag
            for limit, tag in (
                (1, "lt10"),
                (3, "10to30"),
                (8, "30to80"),
                (len(zones), "ge80"),
            )
            if hits[0] < limit
        )
    return first, dict(
        samples=len(d),
        observed_samples=int(np.count_nonzero(d)),
        lower_samples=int(np.count_nonzero(r)),
        observed_energy_s16_sq=int(d @ d),
        lower_energy_s16_sq=int(r @ r),
        zones=len(zones),
        observed_zones=int(np.count_nonzero(zones)),
        lower_zones=int(np.count_nonzero(zones > 2)),
        first_zone=int(zones[0] > 2),
        last_zone=int(zones[-1] > 2),
    )


def _measure(root, c, w, pub):
    tracks = journey_crops._tracks(root, c, "solo")
    clip = journey_crops._match(c, pub, tracks)
    require(
        clip["status"] == "unique"
        and all(
            clip[k] == w[k] for k in ("begin", "end", "leading_lost", "trailing_lost")
        ),
        "lp6_clip",
    )
    pcm, _ = tracks[c["room"]]
    require(len(pcm) == c["samples"], "lp6_samples")
    q = pcm_units(pcm).astype(np.int64)
    floor = _floor(c)
    start = c["onset"]
    overlap = c["profile"] == "overlap"
    check = start - HZ // 2 if overlap else start
    require(check > 0 and np.array_equal(q[:check], floor[:check]), "lp6_prefix")
    rails = int(np.count_nonzero((q == -32768) | (q == 32767)))
    require(type(c["clipped"]) is int and 0 <= c["clipped"] <= rails, "lp6_rails")
    if overlap or rails:
        return "overlap" if overlap else "saturation", None
    stop = min(w["begin"], c["end"])
    require(stop - start == w["leading_lost"] > 0, "lp6_loss")
    return "measured", _metrics(q[start:stop], floor[start:stop])


def _entry(root, c, row, item, w):
    # Do not look for a different publication if the first one is unlocatable.
    pubs = [e["body"] for e in row["events"] if e["event"] == "publication"]
    commands = [p for p in pubs if p["kind"] in COMMANDS]
    pub = commands[0] if commands else {}
    if pub:
        require(
            type(pub["rate"]) is int
            and pub["rate"] == HZ
            and type(pub["kind"]) is int
            and type(pub["ambiguous"]) is type(pub["leading_speech_cut"]) is bool,
            "lp6_command",
        )
    sig = item["signal"]
    read = sig["primary_read"]
    expected = dict(
        id=c["id"],
        sha256=c["sha256"],
        condition=row["case"],
        goal=c["goal"],
        control=c["control"],
        profile=c["profile"],
        bits=item["bits"],
        first=item["first"],
        reads=read is not None,
        empty=bool(read and read["empty"]),
        initial_name=bool(read and read["initial_name"]),
        multiple=len(commands) > 1,
        noncommand_only=bool(pubs and not commands),
        unverified_attempt="unverified_attempt" in item["flags"],
        transition=item["effects"]["transition"],
        alternate=bool(pub and pub["kind"] != 1),
        **_delivery(c, row, w, pub, {}),
    )
    bits = w["bits"]
    require(
        encode(item["case"]) == encode(c)
        and encode(item["clock"]) == encode(journey_clock.check(c, row))
        and encode(w) == encode(expected)
        and sig["alternate"] is w["alternate"]
        and sig["command"] is bits["command"]
        and sig["ambiguous"] is bits["ambiguous"]
        and sig["coverage"] is bits["coverage"]
        and ("noncommand_only" in sig["reasons"]) is w["noncommand_only"]
        and type(sig["command_n"]) is int
        and sig["command_n"] == len(commands)
        and bits["command"] is bool(pub)
        and bits["coverage"] is (w["loss"] == "none")
        and bits["ambiguous"] is (w["ambiguity"] == "true")
        and (w["warning"] == "true") == ("leading_speech_cut" in sig["reasons"])
        and bool(w.get("leading_lost")) == ("onset_lost" in sig["reasons"])
        and bool(w.get("trailing_lost")) == ("end_lost" in sig["reasons"]),
        "lp6_binding",
    )
    status, metrics = "not_applicable", None
    if w["loss"] in ("onset", "both"):
        status, metrics = _measure(root, c, w, pub)
    return dict(
        cohort=c["cohort"],
        profile=c["profile"],
        warning=w["warning"],
        risk="risky" if bits["risky"] else "other",
        outcome="effect"
        if bits["effect"]
        else "attempt"
        if bits["attempted"]
        else "other",
        **{k: bits[k] for k in ("risky", "effect", "attempted")},
        unverified_attempt=w["unverified_attempt"],
        loss=w["loss"],
        nominal=w.get("leading_lost", 0),
        status=status,
        metrics=metrics,
    )


def _cell(entries):
    measured = [e["metrics"] for e in entries if e["metrics"] is not None]
    totals = Counter()
    for _, data in measured:
        totals.update(data)
    return dict(
        n=len(entries),
        lost=sum(e["nominal"] > 0 for e in entries),
        nominal_samples=sum(e["nominal"] for e in entries),
        geometry=dict(Counter(e["loss"] for e in entries)),
        status=dict(Counter(e["status"] for e in entries)),
        **{
            k: sum(e[k] for e in entries)
            for k in ("risky", "effect", "attempted", "unverified_attempt")
        },
        measured=len(measured),
        residual=dict(
            **totals, first_witness=dict(Counter(first for first, _ in measured))
        )
        if measured
        else None,
    )


def analyze(root, cases, triples):
    """Aggregate one or more already authenticated synthetic batches, once per key."""
    try:
        require(
            type(cases) is dict
            and len(cases) == 1204
            and type(triples) in (list, tuple)
            and 0 < len(triples) <= len(cases)
            and all(
                type(t) is tuple and len(t) == 3 and all(type(x) is dict for x in t)
                for t in triples
            ),
            "lp6_inputs",
        )
        matrix, info = fj._matrix(list(cases.values()))
        require(
            info["matrix_sha256"] == journey_inputs.MATRIX
            and encode(matrix) == encode(cases),
            "lp6_matrix",
        )
        rows, items, _ = zip(*triples, strict=True)
        journey_reasons.series(cases, list(rows), list(items))
        cfg = [r["case"] for r in rows]
        require(
            all(t["scene"] == "solo" for t in cfg)
            and len({(t["fault"], t["model"]) for t in cfg}) == 1
            and (
                len({t["initial"] for t in cfg}) == 1
                or all(t["initial"] == cases[t["id"]]["initial"] for t in cfg)
            ),
            "lp6_setup",
        )
        entries = [
            _entry(root, cases[row["case"]["id"]], row, item, w)
            for row, item, w in triples
        ]
        report = dict(
            schema="nexa-synthetic-lp6-residual-v2",
            quantizer="pcm16-f32-rne31-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            total=_cell(entries),
        )
        for axis in ("risk", "outcome", "profile", "cohort", "warning"):
            groups = defaultdict(list)
            for entry in entries:
                groups[entry[axis]].append(entry)
            report["by_" + axis] = {k: _cell(v) for k, v in sorted(groups.items())}
        return report
    except (
        Invalid,
        LookupError,
        ValueError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
        ImportError,
        OSError,
    ):
        raise Invalid("lp6_invalid") from None
