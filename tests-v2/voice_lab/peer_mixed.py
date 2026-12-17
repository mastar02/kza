"""HF15. Synthetic schedule comparison. No room selection or live audio."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import os
from pathlib import Path
import re
import signal
import sys

import numpy as np
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import peer_mixed_events as ev
import peer_mixed_pool as bank
import peer_phase as phase
import profile_stage as stage

PROTOCOL = "82adf95c419d45315749878a4dafe896d03021e7e1d25ad793279cdc80af00e2"
FRAMES = 100
REPORT = "report.json"
PEAKS = "peaks.f32le"
MOTIFS = {
    "floor": "f" * 100,
    "soft": "s" * 100,
    "alternate": "fs",
    "flutter": "f" * 4 + "s" * 8,
    "halves": "f" * 12 + "s" * 13,
    "short_floor": "f" + "s" * 24,
    "short_soft": "f" * 24 + "s",
    "full": "f" * 25 + "s" * 25,
    "before": "f" * 24 + "s" * 25,
    "after": "f" * 26 + "s" * 25,
    "long": "s" * 41 + "f" * 34,
    "interruption": "f" * 12 + "s" * 12 + "x",
    "gap": "f" * 10 + "s" * 14 + "fx",
    "isolated": "s" + "f" * 49,
}
BANDS = {k: (v * FRAMES)[:FRAMES] for k, v in MOTIFS.items()}


@lru_cache(maxsize=32)
def _plans(bands):
    """Check geometry independently, including the time a transition is known."""
    plans = {}
    for arm in ev.ARMS:
        last = ready = 0
        slots = ev.schedule(bands, arm)
        for end, due, kind in slots:
            block = bands[end - ev.FRAMES : end]
            expected = (
                {"f": "floor", "s": "soft"}.get(block[:1])
                if len(set(block)) == 1
                else "mixed"
            )
            delayed = arm == "edge" and kind == "mixed"
            require(
                0 <= last <= end - ev.FRAMES
                and end <= due <= len(bands)
                and len(block) == ev.FRAMES
                and set(block) <= {"f", "s"}
                and kind == expected
                and due == end + int(delayed)
                and due - ready >= 24
                and (not delayed or {bands[end - 1], bands[end]} == {"f", "s"}),
                "hf15_geometry",
            )
            last, ready = end, due
        plans[arm] = slots
    require(set(plans["current"]) <= set(plans["edge"]), "hf15_inclusion")
    if len(set(bands)) == 1:
        require(len(set(plans.values())) == 1, "hf15_homogeneous")
    current = {e for e, _, _ in plans["current"]}
    return {
        arm: tuple(e for e, _, _ in plan if e not in current)
        for arm, plan in plans.items()
        if arm != "current"
    }


def _one(trial, start, bands):
    extra = _plans(bands)
    seen = {}

    def read(delta):
        obs = trial.lookup(delta)
        require(obs.bit is not None, "hf15_missing")
        seen[delta] = obs.bit
        return obs

    t = ev.classify(bands, start, trial.length, read)
    # A positive on a different window is still a new contact even if
    # the same chronology already had another positive outside the mark.
    for arm, added in extra.items():
        for end in added:
            delta = end * ev.FRAME - start
            touches = trial.length and delta > ev.TAIL and delta - ev.N < trial.length
            if seen[delta] and not touches:
                t[arm + "_extra_outside_windows"] += 1
    return t


def _summary(t):
    result = {k: t[k] for k in ("events", "marked", "controls")}
    require(t["events"] == t["marked"] + t["controls"] > 0, "hf15_size")
    for arm in ev.ARMS:
        columns = (
            ev.COUNTS
            if arm == "current"
            else [*ev.COUNTS, *ev.PAIR, "extra_outside_windows"]
        )
        x = result[arm] = {c: t[arm + "_" + c] for c in columns}
        require(
            x["unavailable"] == x["incomplete"] == 0
            and x["observed"]
            == x["opportunities"]
            == x["mixed"] + x["soft"] + x["floor"]
            and t["events"]
            == sum(
                x[c]
                for c in (
                    "hit",
                    "control_hit",
                    "no_opportunity",
                    "no_contact",
                    "negative",
                )
            )
            and x["control_hit"] <= t["controls"]
            and x["hit"] <= t["marked"],
            "hf15_totals",
        )
        if arm != "current":
            require(
                result["current"]["hit"] == x["lost"] + x["both_hit"]
                and x["hit"] == x["gained"] + x["both_hit"]
                and x["lost_incomplete"] == x["gained_incomplete"] == 0,
                "hf15_pairs",
            )
    require(result["edge"]["lost"] == result["edge"]["later"] == 0, "hf15_subset")
    return result


class _Table:
    def __init__(self):
        self.total = Counter()
        self.axes = defaultdict(lambda: defaultdict(Counter))

    def add(self, t, **axes):
        self.total.update(t)
        for key, value in axes.items():
            self.axes[key][value].update(t)

    def report(self):
        result = dict(total=_summary(self.total))
        for key, groups in self.axes.items():
            require(
                sum(g["events"] for g in groups.values()) == self.total["events"],
                "hf15_strata",
            )
            result[key] = {k: _summary(v) for k, v in groups.items()}
        return result


def _group(item, bounds):
    if item == -1:
        return "controls"
    if bounds != "whole":
        return "partial"
    return "requests" if item in (0, 1) else "other"


def _measure(catalog, pool):
    groups = defaultdict(_Table)
    n = 0
    for trial in bank.trials(catalog, pool):
        require(trial.index == n, "hf15_order")
        n += 1
        if trial.item == -1:
            placements = [(0, {"bounds": "control"})]
        else:
            placements = list(phase.ev.placements(FRAMES, trial.length))
        for name, bands in BANDS.items():
            for start, bounds in placements:
                key = _group(trial.item, bounds["bounds"])
                item = phase.ITEMS.get(trial.item, "background")
                groups[key].add(
                    _one(trial, start, bands),
                    pattern=name,
                    profile=trial.profile,
                    level=trial.level,
                    item=item,
                    bounds=bounds["bounds"],
                )
    require(
        n == 112 and set(groups) == {"requests", "other", "partial", "controls"},
        "hf15_cases",
    )
    tables = {key: table.report() for key, table in groups.items()}
    require(tables["controls"]["total"]["events"] == 40 * len(BANDS), "hf15_negatives")
    blocked = {}
    for arm in ev.ARMS[1:]:
        rows = [v["total"][arm] for v in tables.values()]
        problems = {
            "no_request_gain": not tables["requests"]["total"][arm]["gained"],
            "loss": any(r["lost"] for r in rows),
            "new_outside": any(r["extra_outside_windows"] for r in rows),
        }
        blocked[arm] = sorted(k for k, v in problems.items() if v)
    return dict(tables=tables, blocked_by=blocked, cost=bank.receipt(pool))


def _inputs(root):
    source, stamps, model = phase._inputs(root)
    deps = {
        f: exp.digest(exp.LAB / f)
        for f in (
            "peer_mixed.py",
            "peer_mixed_events.py",
            "peer_mixed_pool.py",
            "profile_stage.py",
            "PEER_MIXED.md",
        )
    }
    require(deps["PEER_MIXED.md"] == PROTOCOL, "hf15_protocol")
    return dict(hf6=source, dependencies=deps), stamps, model


def _read(folder, seal):
    require(type(seal) is str and re.fullmatch("[0-9a-f]{64}", seal), "hf15_seal")
    node = stage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {REPORT, PEAKS}, "hf15_files")
    body = stage.locked(folder / REPORT, seal)
    prior = stage.record(body, "hf15_envelope")
    raw = stage.locked(folder / PEAKS, prior["cost"]["peaks"])
    require(
        body == encode(prior)
        and len(body) <= phase.LIMIT
        and 0 < len(raw) <= phase.LIMIT
        and len(raw) % phase.STRIDE == 0
        and sha(raw) == prior["cost"]["peaks"]
        and os.path.samestat(node, stage.private(folder, folder=True)),
        "hf15_prior",
    )
    return body, raw


def _sources_unchanged(root, catalog):
    manifest = root / "tune/manifest.jsonl"
    require(sha(phase.read(manifest, phase.hf.LIMIT)) == phase.hf.TUNE, "hf15_tune")
    for _, _, _, row, _ in catalog[0]:
        wav = root / "tune" / (row["id"] + ".wav")
        require(sha(phase.read(wav, phase.hf.LIMIT)) == row["sha256"], "hf15_wave")


def run(root, out, seal=None):
    stage.private(root, folder=True)
    require(
        out.parent == root and re.fullmatch("hf15-[a-z0-9-]{1,36}", out.name),
        "hf15_target",
    )
    if seal is None:
        require(not os.path.lexists(out), "hf15_new")
    else:
        before, raw = _read(out, seal)
    source, marks, model = _inputs(root)
    catalog = phase._catalog(root)
    if seal is None:
        session, version = phase.hf._engine(model)
        require(version == phase.ORT, "hf15_engine")
        pool = phase.Pool(session=session)
    else:
        pool = phase.Pool(prior=raw)
    report = dict(
        schema="nexa-hf15-synthetic-v1",
        source=source,
        hf5=phase.SERIES,
        tune=phase.hf.TUNE,
        vad=phase.hf.VAD,
        onnxruntime=phase.ORT,
        numpy=np.__version__,
        protocol=PROTOCOL,
        patterns=BANDS,
        frames=FRAMES,
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        **_measure(catalog, pool),
    )
    data = encode(report)
    expected = data, bytes(pool.scores)
    _sources_unchanged(root, catalog)
    require(
        len(data) <= phase.LIMIT and _inputs(root) == (source, marks, model),
        "hf15_drift",
    )
    if seal is None:
        stage.store_new(root, out, {REPORT: data, PEAKS: expected[1]})
    else:
        require(expected == (before, raw), "hf15_rebuilt")
    require(_read(out, sha(data)) == expected, "hf15_final")
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.out, args.verify))
    except (Exception, KeyboardInterrupt):
        print("hf15_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
