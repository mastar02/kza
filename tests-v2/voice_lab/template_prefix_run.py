"""DT751. Validate sealed synthetic banks and score the first template alert.

evaluate() makes one pass in a fresh process. compare() verifies the two
passes. Never infer access to a device or switch a live wake model here.
"""

from pathlib import Path
import time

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


def evaluate(root: Path, reverse: bool):
    require(
        type(reverse) is bool and exp.outside(root) == root and root.is_absolute(),
        "dt751_inputs",
    )
    targets = _sealed(root)
    training, seen = _learn(root)
    before = sha(encode(sorted(seen)))
    allpins = [p for bank in targets.values() for p, _ in bank.values()]
    require(
        len(set(allpins)) == 2100 and not seen.intersection(allpins), "dt751_leakage"
    )
    vad = dt.front.engine(root)
    gallery, cut, fitted = dt.fit(training, vad)
    del training
    reports, diagnostics, traces, times, schedules = {}, {}, {}, {}, {}
    for name in _SIZES:
        cases, audio = _waves(root, name, reverse)
        reports[name], diagnostics[name], rows, times[name] = _score(
            name, cases, audio, targets[name], seen, gallery, cut, vad
        )
        traces[name] = rows
        schedules[name] = sha(encode(list(rows.items())))
        del audio
    require(
        sha(encode(sorted(_learn(root)[1]))) == before
        and _sealed(root) == targets
        and gallery.digest() == fitted["template_sha256"],
        "dt751_drift",
    )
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


def compare(root: Path, direct: dict, inverse: dict):
    """Validate both complete trace orders even after sorted JSON serialization."""
    targets = _sealed(root)
    for reverse, report in ((False, direct), (True, inverse)):
        require(
            report["reverse"] is reverse
            and report["plan"] == dt.PLAN
            and report["base"] == _BASE
            and report["schema"] == "nexa-synthetic-dt751-v1"
            and all(report[k] is v for k, v in _FLAGS.items())
            and report["blockers"] == policy.blockers(report["reports"]),
            "dt751_contract",
        )
    stable = ("exposures", "fit", "reports", "diagnostics", "trace", "blockers")
    require(
        all(encode(direct[k]) == encode(inverse[k]) for k in stable), "dt751_repeat"
    )
    for name, n in _SIZES.items():
        cases, raws = _waves(root, name, False)
        rows = direct["trace"][name]
        require(len(rows) == n and set(rows) == set(cases), "dt751_population")
        first, pins = {}, {}
        for key, raw in raws.items():
            r = rows[key]
            pin, p12 = targets[name][key]
            hits = r["first"]
            tick = hits["segmental"]
            onset = r["vad"]
            frames = len(raw) // 2560
            require(
                sha(raw) == pin == r["pcm"]
                and encode(hits) == encode(grid._first(p12, tick))
                and (onset is None or type(onset) is int and 0 <= onset < frames)
                and (
                    tick is None
                    or onset is not None
                    and type(tick) is int
                    and onset < tick <= min(frames, onset + 13)
                ),
                "dt751_recheck",
            )
            pins[key] = pin
            first[key] = hits
        rebuilt = (
            ba._summarize(cases, first, pins)
            if name == "ba1"
            else grid._report(name, cases, first)
        )
        require(
            encode(rebuilt) == encode(direct["reports"][name])
            and encode(_boundaries(name, cases, first, rows))
            == encode(direct["diagnostics"][name]),
            "dt751_report",
        )
        for reverse, d in ((False, direct), (True, inverse)):
            require(
                d["schedules"][name]
                == sha(encode([(k, rows[k]) for k in _order(cases, reverse)])),
                "dt751_schedule",
            )
        del raws
    return dict(
        schema="nexa-synthetic-dt751-pair-v1",
        **_FLAGS,
        direct=sha(encode(direct)),
        inverse=sha(encode(inverse)),
        verified={k: sha(encode(direct[k])) for k in stable},
        blockers=direct["blockers"],
    )
