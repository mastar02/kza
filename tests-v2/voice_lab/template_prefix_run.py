"""DT751. Validate sealed synthetic banks and score the first template alert.

evaluate() makes one pass in a fresh process. compare() verifies the two
passes. Never infer access to a device or switch a live wake model here.
"""

from pathlib import Path
import time

import numpy as np

import adapt_grid
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import joint_weak_policy as policy
import joint_weak_votes as scopes
import measure
import segmental_ba1 as ba
import segmental_grid as grid
import template_prefix as dt
import wake_alignment_store as align

_SPANS = "2a9f5a444150501000cdde919db47d664eaa66a453e1974246672bb91b3fd50d"
_PRODUCER = "892e17c23135e1613eaf7e24185400c4f927f12b"
_BASE = "16a3bf1b5c49c05bf4389eba1a4e772f5a4a0490d1440a06bc744e288633f766"
_SIZES = {"ba1": 1204, "hf2": 512, "wn4": 384}
_FLAGS = dict(
    synthetic_only=True,
    physical_actions_measured=False,
    production_authorized_by_report=False,
    independent_validation=False,
)


def _sealed(root):
    plan = exp.LAB / "TEMPLATE_PREFIX.md"
    require(plan.resolve() == plan and exp.digest(plan) == dt.PLAN, "dt751_plan")
    raw = grid.sc2.artifact(root / "rc727run1.json", _BASE)
    require(
        raw["schema"] == "nexa-synthetic-nv712-v1"
        and all(raw[k] is v for k, v in _FLAGS.items()),
        "dt751_base",
    )

    # The reference is the acoustic P12 crossing, never the prior candidate.
    def get(direction):
        return {
            n: {k: (r["pcm"], r["first"]["p12"]) for k, r in rows.items()}
            for n, rows in raw[direction]["trace"].items()
        }

    targets = get("forward")
    require(
        encode(targets) == encode(get("reverse"))
        and {k: len(v) for k, v in targets.items()} == _SIZES,
        "dt751_replicas",
    )
    return targets


def _learn(root):
    bank, spans, _ = align.load(root, _SPANS, _PRODUCER)
    training = dt.reference._checked(bank, spans)
    exposures = {pin for _, raw in bank for pin in dt.reference.dec.pairs._hashes(raw)}
    return training, exposures


def _waves(root, name, reverse):
    if name == "ba1":
        store = ba.journey
        cases = store._bank(root)
        files = store.fj.files._Files()
        audio = {k: store._pcm(root, cases[k], files) for k in _order(cases, reverse)}
        files.verify()
        require(
            encode(list(cases.items())) == encode(list(store._bank(root).items())),
            "dt751_ba1_changed",
        )
    elif name == "hf2":
        clips = []

        def collect(pcm):
            # grid._fresh checks the range and the exact round trip through
            # signed S16 before invoking us with its immutable float32 view.
            clips.append((pcm * 32768).astype("<i2").tobytes())
            return None

        cases, hits = grid._fresh(root, collect, reverse)
        require(list(hits) == _order(cases, reverse), "dt751_hf2_order")
        audio = dict(zip(hits, clips, strict=True))
    else:
        require(name == "wn4", "dt751_bank")
        wn = grid.wn4
        waves = wn.held.verified(root, wn.HELD, wn.PRODUCER)
        cases = wn._catalog(waves)
        audio = {c.key: raw for c, raw in (reversed(waves) if reverse else waves)}
    require(
        list(audio) == _order(cases, reverse) and len(audio) == _SIZES[name],
        "dt751_order",
    )
    return cases, audio


def _order(cases, reverse):
    return list(reversed(cases)) if reverse else list(cases)


def _boundaries(name, cases, first, trace):
    out = {}
    for label, keys in scopes._groups(name, cases).items():
        old, solo, new = (
            adapt_grid._states(keys, arm, cases, first)
            for arm in ("p12", "segmental", "union")
        )
        absent = {k for k in keys if trace[k]["vad"] is None}
        require(not absent & solo["any"], "dt751_vad_absent")
        out[label] = dict(
            n=len(keys),
            no_vad=len(absent),
            vad_no_cross=len(keys - absent - solo["any"]),
            premature=len(solo["premature"]),
            late=len(solo["late"]),
            timely=len(solo["timely"]),
            reference=len(old["timely"]),
            union=len(new["timely"]),
            gained=len(new["timely"] - old["timely"]),
            lost=len(old["timely"] - new["timely"]),
            added=len(new["any"] - old["any"]),
            advanced=sum(first[k]["union"] < first[k]["p12"] for k in old["any"]),
        )
        require(
            sum(
                out[label][k]
                for k in ("no_vad", "vad_no_cross", "premature", "late", "timely")
            )
            == len(keys),
            "dt751_denominator",
        )
    return out


def _score(name, cases, audio, targets, seen, gallery, cut, vad):
    trace, first, pins = {}, {}, {}
    wall, cpu = [], []
    require(cases.keys() == targets.keys() == audio.keys(), "dt751_keys")
    for key, raw in audio.items():
        ref, p12 = targets[key]
        n = len(raw) // 2560
        pin = sha(raw)
        require(
            pin == ref
            and pin not in seen
            and (p12 is None or type(p12) is int and 12 <= p12 <= n),
            "dt751_reference",
        )
        seen.add(pin)
        pins[key] = pin
        start, clock = time.perf_counter_ns(), time.process_time_ns()
        f, curve = gallery.score(raw, vad)
        tick = dt.crossing(curve, cut)
        cpu.append(time.process_time_ns() - clock)
        wall.append(time.perf_counter_ns() - start)
        require(
            len(curve) == n
            and (f is None or type(f) is int and 0 <= f < n)
            and (tick is None or f is not None and f < tick <= min(f + 13, n)),
            "dt751_clock",
        )
        first[key] = grid._first(p12, tick)
        trace[key] = dict(
            vad=f,
            first=first[key],
            pcm=pin,
            curve=sha(curve.astype("<f8", copy=False).tobytes()),
        )
    report = (
        ba._summarize(cases, first, pins)
        if name == "ba1"
        else grid._report(name, cases, first)
    )

    def stats(items):
        return dict(
            total_ns=sum(items),
            maximum_ns=max(items),
            ms=measure.percentiles([v / 1e6 for v in items]),
        )

    return (
        report,
        _boundaries(name, cases, first, trace),
        trace,
        dict(cpu=stats(cpu), wall=stats(wall)),
    )


def _prepare(root):
    targets = _sealed(root)
    training, seen = _learn(root)
    before = sha(encode(sorted(seen)))
    allpins = [p for bank in targets.values() for p, _ in bank.values()]
    require(
        len(set(allpins)) == len(allpins) == sum(_SIZES.values())
        and not seen.intersection(allpins),
        "dt751_leakage",
    )
    vad = dt.front.engine(root)
    gallery, cut, fitted = dt.fit(training, vad)
    del training

    return targets, seen, before, vad, gallery, cut, fitted


def _unchanged(root, before, targets, gallery, fitted):
    require(
        sha(encode(sorted(_learn(root)[1]))) == before
        and _sealed(root) == targets
        and gallery.digest() == fitted["template_sha256"],
        "dt751_drift",
    )


def evaluate(root: Path, reverse: bool):
    require(
        type(reverse) is bool
        and isinstance(root, Path)
        and exp.outside(root) == root
        and root.is_absolute(),
        "dt751_inputs",
    )
    targets, seen, before, vad, gallery, cut, fitted = _prepare(root)
    reports, diagnostics, traces, times, schedules = {}, {}, {}, {}, {}
    for name in _SIZES:
        cases, audio = _waves(root, name, reverse)
        reports[name], diagnostics[name], rows, times[name] = _score(
            name, cases, audio, targets[name], seen, gallery, cut, vad
        )
        traces[name] = rows
        schedules[name] = sha(encode(list(rows.items())))
        del audio
    _unchanged(root, before, targets, gallery, fitted)
    return dict(
        schema="nexa-synthetic-dt751-v1",
        **_FLAGS,
        reverse=reverse,
        plan=dt.PLAN,
        base=_BASE,
        exposures=before,
        fit=fitted,
        reports=reports,
        diagnostics=diagnostics,
        trace=traces,
        timings=times,
        schedules=schedules,
        blockers=policy.blockers(reports),
    )


_STABLE = ("exposures", "fit", "reports", "diagnostics", "trace", "blockers")


def _timing(t, n):
    """Validate the structure only. Past durations cannot be replayed."""
    require(type(t) is dict and set(t) == {"wall", "cpu"}, "dt751_clock")
    for vals in t.values():
        require(
            type(vals) is dict and set(vals) == {"total_ns", "maximum_ns", "ms"},
            "dt751_clock",
        )
        total, maximum, ms = vals["total_ns"], vals["maximum_ns"], vals["ms"]
        require(
            type(total) is type(maximum) is int
            and 0 <= maximum <= total <= maximum * n
            and type(ms) is dict
            and set(ms) == {"n", "p50", "p95", "p99"}
            and type(ms["n"]) is int
            and ms["n"] == n
            and all(type(ms[k]) in (int, float) for k in ("p50", "p95", "p99"))
            and 0 <= ms["p50"] <= ms["p95"] <= ms["p99"] <= round(maximum / 1e6, 2),
            "dt751_clock",
        )


def _check_dump(d, reverse):
    extra = {"schema", "reverse", "plan", "base", "timings", "schedules"}
    require(
        type(d) is dict
        and set(d) == set(_STABLE) | set(_FLAGS) | extra
        and d["schema"] == "nexa-synthetic-dt751-v1"
        and d["plan"] == dt.PLAN
        and d["base"] == _BASE
        and d["reverse"] is reverse
        and all(d[k] is v for k, v in _FLAGS.items())
        and all(
            type(d[k]) is dict and d[k].keys() == _SIZES.keys()
            for k in ("reports", "diagnostics", "trace", "timings", "schedules")
        ),
        "dt751_contract",
    )
    for name, n in _SIZES.items():
        _timing(d["timings"][name], n)


class _Closed:
    """Replay every physically truncated prefix, including those past f + 12."""

    def __init__(self, gallery):
        self.gallery = gallery
        self.checks = 0
        self.observed = {}

    def score(self, raw, vad):
        pcm = dt._inputs(raw)
        frames = len(pcm) // 1280
        origin = dt.front._first(vad, pcm)
        f, curve = self.gallery.score(raw, vad)
        require(
            (f is None or type(f) is int and 0 <= f < frames)
            and type(f) is type(origin)
            and f == origin,
            "dt751_vad",
        )
        require(
            type(curve) is np.ndarray
            and curve.dtype == np.float64
            and curve.shape == (frames,)
            and np.all((curve >= -1) & (curve <= 0.5)),
            "dt751_curve",
        )
        start = frames if f is None else f
        require(
            (curve[:start] == -1).all() and (curve[start + 13 :] == -1).all(),
            "dt751_tail",
        )
        snapshot = curve.copy()
        for n in range(1, frames + 1):
            onset, short = self.gallery.score(raw[: 2560 * n], vad)
            expected = origin if n > start else None
            require(
                type(onset) is type(expected)
                and onset == expected
                and type(short) is np.ndarray
                and short.dtype == np.float64
                and short.shape == (n,)
                and short.tobytes() == snapshot[:n].tobytes(),
                "dt751_prefix",
            )
            self.checks += 1
        self.observed[sha(raw)] = (origin, snapshot)
        return f, curve

    def verify(self, audio, targets, rows, cut):
        """Bind each replay row without relying on _score's crossing or union."""
        require(
            rows.keys() == audio.keys() == targets.keys()
            and len(audio) == len(self.observed),
            "dt751_keys",
        )
        for key, raw in audio.items():
            ref, p12 = targets[key]
            pin = sha(raw)
            require(
                pin == ref
                and pin in self.observed
                and (p12 is None or type(p12) is int and 12 <= p12 <= len(raw) // 2560),
                "dt751_reference",
            )
            origin, curve = self.observed.pop(pin)
            tick = next((i for i, v in enumerate(curve, 1) if v > cut), None)
            union = p12 if tick is None else tick if p12 is None else min(p12, tick)
            expected = dict(
                pcm=pin,
                vad=origin,
                curve=sha(curve.astype("<f8", copy=False).tobytes()),
                first=dict(p12=p12, segmental=tick, union=union),
            )
            require(encode(rows[key]) == encode(expected), "dt751_row")


def compare(root: Path, direct: dict, inverse: dict):
    """The caller runs this in a fresh process. Refit once and reconstruct each
    wave with every prefix in canonical order to check both recorded traversals.
    Historical CPU and wall times are checked structurally only.
    """
    require(
        isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
        "dt751_inputs",
    )
    _check_dump(direct, False)
    _check_dump(inverse, True)
    require(
        all(encode(direct[k]) == encode(inverse[k]) for k in _STABLE), "dt751_repeat"
    )
    targets, seen, before, vad, gallery, cut, fitted = _prepare(root)
    require(
        direct["exposures"] == before and encode(fitted) == encode(direct["fit"]),
        "dt751_refit",
    )
    closed = _Closed(gallery)
    reports = {}
    for name in _SIZES:
        cases, audio = _waves(root, name, False)
        rebuilt, panels, rows, _ = _score(
            name, cases, audio, targets[name], seen, closed, cut, vad
        )
        closed.verify(audio, targets[name], rows, cut)
        require(
            encode(rebuilt) == encode(direct["reports"][name])
            and encode(panels) == encode(direct["diagnostics"][name])
            and encode(rows) == encode(direct["trace"][name]),
            "dt751_report",
        )
        for rev, d in ((False, direct), (True, inverse)):
            require(
                d["schedules"][name]
                == sha(encode([(k, rows[k]) for k in _order(cases, rev)])),
                "dt751_schedule",
            )
        reports[name] = rebuilt
        del audio
    # The common policy already includes no_f02_gain_holdout,
    # fewer_than_five_new (HF2) and no_direct_gain (WN4).
    require(policy.blockers(reports) == direct["blockers"], "dt751_blockers")
    _unchanged(root, before, targets, gallery, fitted)
    return dict(
        schema="nexa-synthetic-dt751-pair-v2",
        **_FLAGS,
        direct=sha(encode(direct)),
        inverse=sha(encode(inverse)),
        verified={k: sha(encode(direct[k])) for k in _STABLE},
        prefixes=closed.checks,
        blockers=direct["blockers"],
    )
