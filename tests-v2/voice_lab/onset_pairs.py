"""OF2. Measure only new leading intervals on signed synthetic EA13 waves."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import re

import boundary_reads as br
import endpoint_reads as ep
import endpoint_report as er
import experiment as exp
import speaker_reads as sp
from boundary_audit import read
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from rebind_reads import same


# Only these four signed EA13 references may supply reused readings.
BASE_GIT = "fc8b81c510d6035610fe6ad437116df9f82a70f7"
BASE = {
    "tune": (
        "ea13-rc38ea13r1-tune",
        "8d5371246b11b3691c1296ce67a8cb9d46cf01237346b73807f747c29a254b2b",
    ),
    "guard": (
        "ea13-rc38ea13r1-guard",
        "f2e88eea7d758ba7d00d29809f3a80472733692ad32867f8f6a213214d08165b",
    ),
    "holdout": (
        "ea13-rc38ea13r1-holdout",
        "8857c4c99892345c0dbcf5dd457c2cbe10bfd3d12c6d5fc1599053ef68ec7ba4",
    ),
    "ea3": (
        "ea13-rc38ea13r3-ea3",
        "e196c28ccb7e20b531ea1202ba7c981b0ebb99e2954cd749e1d7d1565cd70593",
    ),
}
INTERVAL = ("reads", "latency_ms", "cpu_ms", "reread_ms", "reread_padding_ms")


def _baseline(root, split):
    folder, pin = BASE[split]
    src = root / folder
    body = read(src / "report.json", 2**20)
    require(sha(body) == pin, "of2_baseline")
    meta = parse(body)
    args = [(k, a["label"], a["commit"], a["seal"]) for k, a in meta["arms"].items()]
    cases, events, bank, origin = ep.load(root, split, args)
    initial = ep.context(split, origin)
    initial["source"] = dict(initial["source"], git=BASE_GIT)
    raw = {k: read(src / (k + ".jsonl"), ep.LIMIT) for k in er.ARMS}
    _, totals = ep.compare(cases, events, bank, inputs=raw)
    ep.validate(body, initial, totals, {k: sha(v) for k, v in raw.items()})
    return (
        cases,
        bank,
        origin,
        {k: events["b-" + k] for k in ep.MODES},
        {k: raw["b-" + k] for k in ep.MODES},
    )


def _capture(root, split, source, cases, common):
    label, git, seal = source
    reserve = split == "ea3"
    require(
        re.fullmatch(r"rc40of1" + ("b" if reserve else "reg") + "[0-9]{1,3}", label)
        and re.fullmatch(r"[0-9a-f]{40}", git)
        and re.fullmatch(ep.DIGEST, seal),
        "of2_source",
    )
    path = root / label
    require(exp.outside(path) == path and path.is_dir(), "of2_folder")
    splits = ["ea3"] if reserve else list(ep.trace.lp.SPLITS)
    names = {m + "-" + s for s in splits for m in ep.MODES}
    files = {"commit", "inputs.sha"} | {
        n + ".jsonl" + ext for n in names for ext in ("", ".cache.json")
    }
    pins = ep.inventory(path, seal, files)
    for name, pin in pins.items():
        require(sha(read(path / name, ep.LIMIT)) == pin, "of2_drift")
    require(pins["commit"] == sha((git + "\n").encode()), "of2_commit")
    events = {}
    for mode in ep.MODES:
        name = mode + "-" + split + ".jsonl"
        raw = read(path / name, ep.LIMIT)
        side = read(path / (name + ".cache.json"), ep.LIMIT)
        require(
            sha(raw) == pins[name] and sha(side) == pins[name + ".cache.json"],
            "of2_capture",
        )
        rows = [parse(x) for x in raw.splitlines()]
        ep.trace.trace._capture(rows, cases)
        meta = parse(side)
        key = meta["stored"]
        expected = dict(
            format=ep.trace.lp.binder.CACHE,
            manifest=common["manifest"],
            adapter=[exp.digest(exp.ROOT / p) for p in ep.ADAPTERS],
            ort=ep.ORT,
            arch="x86_64",
            rate=16000,
            frame=1280,
            vad=ep.VAD,
            primary=ep.PRIMARY,
            bank=True,
            probe=ep.PROBE,
        )
        require(same(key, expected), "of2_heads")
        ep.trace.binding(
            meta,
            key if mode == "h90" else dict(key, probe=None),
            key,
            common["cache"],
            pins[name],
            rows,
            False,
        )
        events[mode] = rows
    return events, dict(label=label, git=git, sha256=seal, files=pins)


def _interval(event, clip):
    return (event["id"], event["sha256"], clip["start"], clip["end"])


def _extract(events, raw):
    pairs = {}
    for mode, group in events.items():
        iterator = iter(raw[mode].splitlines())
        for event in group:
            for i, clip in enumerate(event["clips"]):
                row = parse(next(iterator))
                require(row["id"] == event["id"] and row["clip"] == i, "of2_slot")
                value = {k: row[k] for k in INTERVAL}
                key = _interval(event, clip)
                require(same(pairs.setdefault(key, value), value), "of2_reused")
        require(next(iterator, None) is None, "of2_extra")
    return pairs


def _without(row, *keys):
    return {k: v for k, v in row.items() if k not in keys}


def _delta(before, after, known):
    """Allow one additional block only, no other treatment or delivery changes."""
    pending, extra = {}, set()
    for mode, group in after.items():
        pending[mode] = []
        for a, b in zip(before[mode], group, strict=True):
            require(
                same(
                    _without(a, "clips", "max_wake_ms"),
                    _without(b, "clips", "max_wake_ms"),
                ),
                "of2_trace",
            )
            clips = []
            for old, new in zip(a["clips"], b["clips"], strict=True):
                require(
                    same(
                        _without(old, "start", "shadow_ms"),
                        _without(new, "start", "shadow_ms"),
                    ),
                    "of2_clip",
                )
                change = old["start"] - new["start"]
                require(
                    type(change) is int
                    and (
                        change == 0
                        or (change == 1280 and new["kind"] == 1 and not new["shadow"])
                    ),
                    "of2_onset",
                )
                key = _interval(b, new)
                if key not in known:
                    require(change == 1280, "of2_missing_base")
                    clips.append(new)
                    extra.add(key)
            pending[mode].append(dict(b, clips=clips))
    return pending, extra


def _render(cases, events, pairs):
    result = {}
    for mode, group in events.items():
        body = bytearray()
        for event in group:
            case = cases[event["id"]]
            for i, clip in enumerate(event["clips"]):
                row = br.bind(case, clip, pairs[_interval(event, clip)])
                body.extend(encode(dict(row, clip=i)))
        result[mode] = bytes(body)
    return result


def _state(root, split, source):
    cases, bank, common, before, original = _baseline(root, split)
    events, capture = _capture(root, split, source, cases, common)
    initial = ep.context(
        split,
        dict(
            manifest=common["manifest"],
            cache=common["cache"],
            base=BASE[split][1],
            capture=capture,
        ),
    )
    initial["schema"] = "nexa-of2-reads-v1"
    initial["dependencies"].update(
        {
            p.name: exp.digest(p)
            for p in (
                Path(__file__),
                Path(er.__file__),
                Path(sp.__file__),
                exp.LAB / "ONSET_PAIRS.md",
            )
        }
    )
    return cases, bank, before, original, events, initial


def _plan(before, original, events):
    known = _extract(before, original)
    pending, extra = _delta(before, events, known)
    require(extra, "of2_unchanged")
    return known, pending, extra


def _assemble(root, state, existing=None):
    cases, bank, before, original, events, initial = state
    known, pending, extra = _plan(before, original, events)
    if existing is None:
        additions, telemetry = sp._decode(root, bank, cases, pending)
        fresh = _extract(pending, additions)
        require(
            fresh.keys() == extra and telemetry["unique_pairs"] == len(extra),
            "of2_calls",
        )
        columns = _render(cases, events, known | fresh)
        return columns, encode(
            dict(**initial, **telemetry, files={k: sha(v) for k, v in columns.items()})
        )
    columns, body = existing
    require(columns.keys() == set(ep.MODES), "of2_columns")
    ep.compare(cases, events, bank, inputs=columns)
    material = _extract(events, columns)
    require(
        material.keys() - known.keys() == extra
        and all(same(material[k], known[k]) for k in material.keys() & known.keys()),
        "of2_preserved",
    )
    additions = _render(cases, pending, material)
    _, totals = ep.compare(cases, pending, bank, inputs=additions)
    require(totals["unique_pairs"] == len(extra), "of2_meter")
    ep.validate(body, initial, totals, {k: sha(v) for k, v in columns.items()})
    return columns, body


def _evaluate(root, out, split, source, seal, parent):
    stamps = br.si.weights(root)
    state = _state(root, split, source)
    if seal is None:
        columns, body = _assemble(root, state)
    else:
        identity = sp._inventory(out)
        body = read(out / "report.json", 2**20)
        require(sha(body) == seal, "of2_pin")
        columns = {arm: sp._column(out, arm) for arm in ep.MODES}
    _assemble(root, state, (columns, body))
    require(
        br.si.weights(root) == stamps
        and same(_state(root, split, source)[-1], state[-1]),
        "of2_drift",
    )
    if seal is None:
        identity = sp._commit(parent, out, columns, body)
    sp._check_output(out, identity, columns, body)
    return state, columns, sha(body)


def run(root, out, split, source, seal=None):
    require(
        split in BASE
        and root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and not out.is_symlink()
        and out == exp.outside(out)
        and re.fullmatch(r"of2-[a-z0-9-]{1,48}", out.name),
        "of2_output",
    )
    if seal is not None:
        require(re.fullmatch(ep.DIGEST, seal), "of2_seal")
        return _evaluate(root, out, split, source, seal, None)
    with sp._directory(root) as parent:
        fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not os.path.lexists(out), "of2_exists")
        return _evaluate(root, out, split, source, None, parent)


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--bank", choices=tuple(BASE), required=True)
    parser.add_argument(
        "--capture", nargs=3, required=True, metavar=("LABEL", "GIT", "PIN")
    )
    parser.add_argument("--seal")
    a = parser.parse_args(argv)
    try:
        _, _, value = run(a.root, a.out, a.bank, a.capture, a.seal)
    except Exception:
        print("of2_rejected")
        return 1
    print(value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
