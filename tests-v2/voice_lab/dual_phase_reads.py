"""SF-W2-R. Pair the two native phase arms without an oracle or audio playback."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

import dual_phase_events as phase
import endpoint_reads as ep
import experiment as exp
import ma1_reads as ma
import profile_stage as stage
import speaker_reads as ks
from boundary_audit import read
from experiment import Invalid, require
from flow_pairs_inputs import unique
from hybrid_run import encode, sha

PLAN = "160c45bf9690d1c74d1713aca52bedce5a71c30fc3eb1c554f124899bf63b0a1"
PRODUCER = "df98dc97b83f48eb8965e7c2960c45feaa74db93"
NATIVE = "4f8a74a80c9f7e5604bc3476bfd847d21e9fb6499a7ecf7ce819b8d7cabf8549"
BINARY = "02d3ce6779cd4810f6fc505c0a014ed3ebe8fce88107eb16fe9935dbce1bf159"
TAGS = ("forward-single", "forward-dual", "reverse-dual", "reverse-single")
LABEL = r"rc52sf2n[1-9][0-9]{0,2}[a-z]"
REPORT = "report.json"
ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OverflowError,
    RecursionError,
    StopIteration,
)


def _streams(root, label, pin):
    require(
        type(label) is str
        and re.fullmatch(LABEL, label)
        and type(pin) is str
        and re.fullmatch(ep.DIGEST, pin),
        "sfw2_pins",
    )
    # Bind the complete ordered external digest, not a candidate-selected subset.
    stage.private(root, folder=True)
    header = stage.locked(root / (label + ".sha256"), pin)
    data = {}
    expected = bytearray()
    for tag in TAGS:
        name = f"sfw2-{label}-{tag}.jsonl"
        raw = stage.locked(root / name)
        expected.extend(f"{sha(raw)}  {name}\n".encode())
        data[tag] = raw
    require(expected == header, "sfw2_hashes")
    return data


def _weights(root):
    # The fixed manifest includes the complete verifier, even though the
    # native phase experiment intentionally never enables the P12 combiner.
    raw = stage.locked(root / "rc47ma1b1" / "inputs.sha", ma.INPUTS)
    for line in raw.decode("ascii").splitlines():
        pin, name = line.split("  ")
        path = root / name
        require(
            path.is_relative_to(root)
            and path == path.resolve()
            and path.is_file()
            and exp.digest(path) == pin,
            "sfw2_weights",
        )
    return ks.br.si.weights(root)


def captures(root, label, pin):
    streams = _streams(root, label, pin)
    bank, cases = ma._bank(root)
    passes = {
        order: {
            arm: phase.validate(
                cases, streams[order + "-" + arm], arm, reverse=order == "reverse"
            )
            for arm in phase.ARMS
        }
        for order in phase.ORDERS
    }
    for i, case in enumerate(cases.values()):
        raw = read(bank / (case["id"] + ".wav"), 2**20)
        require(sha(raw) == case["sha256"], "sfw2_wav")
        for run in passes.values():
            for rows in run.values():
                for clip in rows[i]["clips"]:
                    unique(raw[44:], clip)
    meta = dict(
        label=label,
        seal=pin,
        files={k: sha(v) for k, v in streams.items()},
        # Native process identity is checked separately by the launch record.
        # The four streams alone cannot attest which executable produced them.
        expected_native=dict(commit=PRODUCER, executable=BINARY),
        inputs=ma.INPUTS,
        manifest=ma.MANIFEST,
        bank_pins=ma.PINS,
        events=phase.summarize(cases, passes),
    )
    return bank, cases, passes, meta


def _producer_digest():
    # SF-W2 was recorded before verifier_cpu and paced_rooms were added.
    # Bind the producer to its own immutable tree, never to the reader's
    # current Rust sources. Offline archives must include the producer.
    name = f"{PRODUCER}:crates/nexa-audiod/tests/voice_lab/dual_phase.rs"
    try:
        source = subprocess.run(
            ["git", "--no-replace-objects", "cat-file", "blob", name],
            cwd=exp.ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""},
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        raise Invalid("sfw2_protocol") from None
    return sha(source)


def _context(order, meta):
    result = ep.context("ma1", dict(order=order, capture=meta))
    result["schema"] = "nexa-synthetic-dual-phase-reads-v1"
    paths = (
        "DUAL_PHASE.md",
        "dual_phase_reads.py",
        "dual_phase_events.py",
        "ma1_reads.py",
        "ma1_reserve.py",
        "speaker_reads.py",
        "flow_pairs_inputs.py",
        "profile_stage.py",
        "boundary_audit.py",
        "measure.py",
        "name_cover.py",
        "phase_repeat_inputs.py",
        "rearm_proof_inputs.py",
        "rebind_reads.py",
        "hybrid_run.py",
        "experiment.py",
    )
    result["dependencies"].update({name: exp.digest(exp.LAB / name) for name in paths})
    require(
        result["dependencies"]["DUAL_PHASE.md"] == PLAN
        and _producer_digest() == NATIVE,
        "sfw2_protocol",
    )
    result["dependencies"]["dual_phase.rs"] = NATIVE
    result["dependencies"]["reader/dual_phase.rs"] = exp.digest(
        exp.ROOT / "crates/nexa-audiod/tests/voice_lab/dual_phase.rs"
    )
    return result


def _layout(cases, events, order):
    require(type(order) is str and order in phase.ORDERS, "sfw2_order")
    if order == "forward":
        return cases, events
    return (
        dict(reversed(list(cases.items()))),
        {arm: list(reversed(events[arm])) for arm in reversed(phase.ARMS)},
    )


def _body(out, seal):
    stage.private(out, folder=True)
    expected = {REPORT, *[a + ".jsonl" for a in phase.ARMS]}
    require({p.name for p in out.iterdir()} == expected, "sfw2_files")
    data = stage.locked(out / REPORT, seal)
    return data, {k: stage.locked(out / (k + ".jsonl")) for k in phase.ARMS}


def _validate(cases, events, bank, body, initial, columns):
    record = stage.record(body, "sfw2_report")
    require(
        len(body) <= stage.LIMIT
        and body == encode(record)
        and columns.keys() == set(phase.ARMS)
        and all(
            0 < len(column) <= stage.LIMIT
            and column.count(b"\n") == sum(len(row["clips"]) for row in events[arm])
            for arm, column in columns.items()
        )
        and record["load"].keys() == {"before", "load_ms", "ready"}
        and ks.binder.timing(record["load"]["load_ms"])
        and all(type(t[0]) is int for t in record["samples"]),
        "sfw2_evidence",
    )
    _, totals = ep.compare(cases, events, bank, inputs=columns)
    ep.validate(body, initial, totals, {a: sha(raw) for a, raw in columns.items()})
    return record


def run(root, label, pin, order, out, seal=None, *, reader=None):
    """Replays never load a decoder. Use a separately pinned reader across commits."""
    require(
        out.parent == root
        and re.fullmatch(r"sfw2-r[1-9][0-9]{0,2}-(forward|reverse)", out.name)
        and order in phase.ORDERS
        and out.name.endswith("-" + order),
        "sfw2_destination",
    )
    require(
        (seal is None and reader is None)
        or (
            type(seal) is str
            and re.fullmatch(ep.DIGEST, seal)
            and (
                reader is None
                or (type(reader) is str and re.fullmatch("[0-9a-f]{40}", reader))
            )
        ),
        "sfw2_seal",
    )
    if seal is None:
        require(not out.exists() and not out.is_symlink(), "sfw2_new")
    else:
        body, columns = _body(out, seal)
    stamps = _weights(root)
    bank, grid, passes, meta = captures(root, label, pin)
    cases, events = _layout(grid, passes[order], order)
    initial = _context(order, meta)
    current = initial["source"]["git"]
    if seal is None:
        columns, telemetry = ks._decode(root, bank, cases, events)
        body = encode(
            dict(**initial, **telemetry, files={a: sha(c) for a, c in columns.items()})
        )
    elif reader is not None:
        initial["source"]["git"] = reader
    record = _validate(cases, events, bank, body, initial, columns)
    initial["source"]["git"] = current
    require(
        captures(root, label, pin)[3] == meta
        and _context(order, meta) == initial
        and stamps == _weights(root),
        "sfw2_drift",
    )
    if seal is None:
        stage.store_new(
            root,
            out,
            {REPORT: body, **{k + ".jsonl": raw for k, raw in columns.items()}},
        )
    require(_body(out, sha(body)) == (body, columns), "sfw2_published")
    # Keep tables in actual inference order, including the order of clips
    # within a case. Only the scorer may normalize complete groups of rows.
    return cases, events, {arm: columns[arm] for arm in events}, record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("pin")
    p.add_argument("order", choices=phase.ORDERS)
    p.add_argument("out", type=Path)
    p.add_argument("--seal")
    a = p.parse_args(argv)
    try:
        result = run(a.root, a.label, a.pin, a.order, a.out, a.seal)
        print(sha(encode(result[3])))
    except (Invalid, *ERRORS):
        print("sfw2_reads_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
