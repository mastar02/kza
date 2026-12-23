"""NV712. Paired, synthetic votes on an already available 19-frame window.

The scorer never receives a case, expected action, room or future sample.
The reference continues during verification and remains available if it crosses first.
Timing is measured on the offline CPU host. It is not a live latency claim.
"""

from pathlib import Path
import struct
import time

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import joint_weak_deadline as deadline
import joint_weak_policy as policy
import joint_weak_readers as readers
import joint_weak_votes as votes
import measure
import segmental_grid as grid
import weak_bound as bound

PLAN = "508e6490e6492993836d366d24b2c6163116f886db5ab7ff2e4923620b2c3ef6"
BASE = "0e70cd8010a41467aef7ad444859fac55eb0145bc14e1d4c73eb418581ce5025"
BANKS = ("ba1", "hf2", "wn4")


def _inputs(root):
    path = exp.LAB / "JOINT_WEAK.md"
    require(
        path.resolve() == path
        and exp.digest(path) == PLAN
        and readers.wn4.score.CUT == 0.99,
        "nv712_contract",
    )
    base = grid.sc2.artifact(root / "rc700run1.json", BASE)
    return base, bound._assets(root), exp.stamps({"plan": path})


def _engines(root, paths):
    return (
        grid.wake.Stream(paths),
        grid.wake.detector(paths[grid.wake.REFERENCE]),
        bound.weak.front.engine(root),
    )


def _grid_anchor(pcm, stream, head, vad):
    """Fresh P12 history at every position. No previously scored label or crop."""
    scores = [0.0] * 11

    def tap(vectors):
        value = head(vectors)
        scores.append(value)
        return value

    p12 = grid._p12(pcm, stream, tap)
    window = bound.weak.candidate(pcm, tuple(scores), vad)
    tick, clip = (None, None) if window is None else window
    require(
        len(scores) * 1280 == len(pcm)
        and p12
        == next((i for i, s in enumerate(scores, 1) if s >= grid.wake.GATE_F32), None),
        "nv712_trace",
    )
    return dict(
        scores=sha(struct.pack(f"<{len(scores)}f", *scores)),
        first=grid._first(p12, tick),
        window=None if clip is None else sha(clip),
    )


def _open(raw, seen, reader):
    pin = sha(raw)
    require(pin not in reader.exposures and pin not in seen, "nv712_overlap")
    seen.add(pin)
    return pin


def _finish(raw, pcm, anchor, reference_ns, reader):
    proposed = anchor["first"]
    decision = deadline.decide(
        raw, proposed["p12"], proposed["segmental"], anchor["window"], reader
    )
    require(type(reference_ns) is int and reference_ns >= 0, "nv712_time")
    return dict(pcm=pcm, scores=anchor["scores"], reference_ns=reference_ns, **decision)


def _order(cases, reverse):
    return list(reversed(cases)) if reverse else list(cases)


def _ba1(root, paths, reader, seen, reverse, base):
    """Reconstruct NV700 exactly before scoring the latency-adjusted crossings."""
    bank = bound.ba.journey
    cases = bank._bank(root)
    cache = bound._cache(root, cases)
    engines = _engines(root, paths)
    files = bank.fj.files._Files()
    rows, references = {}, {}
    for key in _order(cases, reverse):
        raw = bank._pcm(root, cases[key], files)
        pin = _open(raw, seen, reader)
        start = time.perf_counter_ns()
        anchor = bound._one(raw, cache[key], *engines)
        cost = time.perf_counter_ns() - start
        require(anchor["pcm"] == pin, "nv712_ba1_pcm")
        references[key] = anchor
        rows[key] = _finish(raw, pin, anchor, cost, reader)
    files.verify()
    pins = {k: r["pcm"] for k, r in rows.items()}
    expected = bound.ba._summarize(
        cases, {k: r["first"] for k, r in references.items()}, pins
    )
    require(
        list(rows) == _order(cases, reverse)
        and sha(encode(list(references.items())))
        == base["schedule_sha256"][int(reverse)]
        and sha(encode(list(cases.items())))
        == base["bank"]
        == sha(encode(list(bank._bank(root).items())))
        and cache == bound._cache(root, cases)
        and encode(expected) == encode(base["raw"]),
        "nv712_ba1_reference",
    )
    report = bound.ba._summarize(cases, {k: r["first"] for k, r in rows.items()}, pins)
    return cases, rows, report


def _align(cases, hits, pending, reverse):
    """The upstream harness supplies independent first P12 ticks after replay."""
    require(list(hits) == _order(cases, reverse), "nv712_grid_order")
    require(len(hits) == len(pending), "nv712_grid_count")
    rows = {}
    for key, row in zip(hits, pending, strict=True):
        require(
            row["pcm"] == cases[key]["pcm_sha256"]
            and encode(row["first"]) == encode(hits[key]),
            "nv712_grid_reference",
        )
        rows[key] = row
    return rows


def _grid(root, name, paths, reader, seen, reverse):
    engines = _engines(root, paths)
    pending = []

    def observe(pcm):
        raw = bound.weak._s16(pcm).tobytes()
        pin = _open(raw, seen, reader)
        start = time.perf_counter_ns()
        anchor = _grid_anchor(pcm, *engines)
        cost = time.perf_counter_ns() - start
        row = _finish(raw, pin, anchor, cost, reader)
        pending.append(row)
        return row["first"]["segmental"]

    run = {"hf2": grid._fresh, "wn4": grid._held}[name]
    cases, hits = run(root, observe, reverse)
    rows = _align(cases, hits, pending, reverse)
    return cases, rows, grid._report(name, cases, hits)


def _times(rows, field):
    values = [r[field] for r in rows.values() if r[field] is not None]
    return dict(
        total_ns=sum(values),
        maximum_ns=max(values, default=None),
        ms=measure.percentiles([n / 1e6 for n in values]),
    )


def _pass(root, torch, reverse, inputs):
    base, (fixed, _stamps), _ = inputs
    reader = readers.Reader(root, torch, 1 + int(reverse))
    seen = set()
    reports, diagnostics, trace = {}, {}, {}
    for name in BANKS:
        args = (fixed[0], reader, seen, reverse)
        cases, rows, report = (
            _ba1(root, *args, base) if name == "ba1" else _grid(root, name, *args)
        )
        require(list(rows) == _order(cases, reverse), "nv712_order")
        reports[name] = report
        trace[name] = rows
        diagnostics[name] = dict(
            bank_sha256=sha(encode(list(cases.items()))),
            schedule_sha256=sha(encode(list(rows.items()))),
            reference=_times(rows, "reference_ns"),
            decision=_times(rows, "elapsed_ns"),
            panels=votes.summarize(name, cases, rows),
        )
        reader.recheck()
        require(_inputs(root) == inputs, "nv712_changed")
    require(len(seen) == 2100, "nv712_population")
    return dict(
        replica=1 + int(reverse),
        exposures=sha(encode(sorted(reader.exposures))),
        reports=reports,
        diagnostics=diagnostics,
        blockers=policy.blockers(reports),
        trace=trace,
    )


def _parity(direct, inverse):
    """Retain the two raw reports even when a clock difference changes a hit."""
    require(
        type(direct["replica"]) is type(inverse["replica"]) is int
        and (direct["replica"], inverse["replica"]) == (1, 2),
        "nv712_replica",
    )
    require(direct["exposures"] == inverse["exposures"], "nv712_exposures")
    differences = {}
    for name in BANKS:
        left, right = (d["trace"][name] for d in (direct, inverse))
        require(
            list(left) == list(reversed(right))
            and direct["diagnostics"][name]["bank_sha256"]
            == inverse["diagnostics"][name]["bank_sha256"],
            "nv712_repeat",
        )
        differences[name] = {
            field: sum(encode(left[k][field]) != encode(right[k][field]) for k in left)
            for field in (
                "pcm",
                "scores",
                "window",
                "tick",
                "probabilities",
                "votes",
                "completion",
                "first",
            )
        }
        if not differences[name]["first"]:
            require(
                encode(direct["reports"][name]) == encode(inverse["reports"][name]),
                "nv712_report",
            )
        if not any(differences[name].values()):
            require(
                encode(direct["diagnostics"][name]["panels"])
                == encode(inverse["diagnostics"][name]["panels"]),
                "nv712_panels",
            )
    return differences


def _compare(direct, inverse):
    changes = _parity(direct, inverse)
    stops = [
        f"{name}_different_{k}"
        for name, fields in changes.items()
        for k, n in fields.items()
        if n
    ]
    return dict(
        schema="nexa-synthetic-nv712-v1",
        plan=PLAN,
        base=BASE,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        forward=direct,
        reverse=inverse,
        differences=changes,
        blockers=list(
            dict.fromkeys([*direct["blockers"], *inverse["blockers"], *stops])
        ),
    )


def evaluate(root: Path):
    """Measure both schedules. Never execute a command or retune on these data."""
    try:
        require(
            isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
            "nv712_root",
        )
        inputs = _inputs(root)
        torch = readers.wn4.fit.base.runtime()
        direct = _pass(root, torch, False, inputs)
        inverse = _pass(root, torch, True, inputs)
        return _compare(direct, inverse)
    except Invalid:
        raise
    except Exception:
        raise Invalid("nv712_failed") from None
