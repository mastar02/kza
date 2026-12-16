"""Collect or verify two complete Q17 passes on fixed synthetic signals only."""

from __future__ import annotations

import os
import re
import resource
import stat
import sys
import time
from pathlib import Path

import experiment as exp
import q17_cpu as cpu
import q17_inputs as bank
from boundary_audit import read
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PROTOCOL = "5a4078b83b5be97f0bdf4ddf5ed8ffedcf625539"
PLAN = "ce52991f7bb29665d4e57533a2e41409709214012bb334d8958ff2d29f00ee19"
INVENTORY = "143fe86d42c1e87ee933b315c12ee4376b5fc9ea06190fef35f347885a5ce5d0"
PLAN_FILE = exp.LAB / "Q17.md"
PASSES = ("forward", "reverse")
LIMIT = 8 << 20
PIN = re.compile("[0-9a-f]{64}")
SCHEMA = "nexa-q17-readings-v1"
TIME = ("wall_ns", "cpu_ns", "peak_rss_kib")


def source():
    require(exp.digest(PLAN_FILE) == PLAN, "q17_protocol")
    files = sorted(exp.LAB.glob("*.py"))
    require(
        files and all(not f.is_symlink() and f.is_file() for f in files), "q17_sources"
    )
    return dict(
        **exp.source(),
        protocol=PROTOCOL,
        plan_sha256=PLAN,
        lab_python_sha256=sha(encode({p.name: exp.digest(p) for p in files})),
    )


def location(root, out, pattern, pin=None):
    require(
        cpu.external(root)
        and root.is_dir()
        and out.parent == root
        and re.fullmatch(pattern, out.name)
        and cpu.external(out)
        and not out.is_symlink(),
        "q17_location",
    )
    if pin is None:
        require(not os.path.lexists(out), "q17_existing")
        return None
    require(
        isinstance(pin, str)
        and PIN.fullmatch(pin)
        and stat.S_IMODE(out.stat().st_mode) == 0o600,
        "q17_private",
    )
    raw = read(out, LIMIT)
    require(sha(raw) == pin, "q17_pin")
    return raw


def inventory(root):
    data = bank.load(root)
    require(
        sha(encode(data.meta)) == INVENTORY and len(data.pcm) == 881, "q17_inventory"
    )
    return data


def ordering(size, name):
    require(name in PASSES, "q17_order")
    return range(size) if name == PASSES[0] else range(size - 1, -1, -1)


def start():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(before):
    wall, used = before
    return dict(
        wall_ns=time.perf_counter_ns() - wall,
        cpu_ns=time.process_time_ns() - used,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def collect(data, reader):
    records = []
    for name in PASSES:
        for position, i in enumerate(ordering(len(data.pcm), name)):
            pcm = data.pcm[i]
            require(sha(pcm) == data.keys[i], "q17_signal")
            tick = start()
            try:
                ids, text = reader(pcm)
                status = "ok"
            except (ValueError, RuntimeError, OverflowError, FloatingPointError):
                # No retry, no exception text, no fabricated successful sample.
                ids, text, status = [], "", "error"
            timing = elapsed(tick)
            require(sha(pcm) == data.keys[i], "q17_changed")
            records.append(
                dict(
                    order=name,
                    position=position,
                    index=i,
                    signal=data.keys[i],
                    samples=len(pcm),
                    tokens=ids,
                    text=text,
                    status=status,
                    **timing,
                )
            )
            if (position + 1) % 50 == 0 or position + 1 == len(data.pcm):
                print(name, position + 1, len(data.pcm), file=sys.stderr, flush=True)
    return records


def timing(row, previous):
    require(
        all(type(row[k]) is int and 0 < row[k] < 1 << 62 for k in TIME)
        and row["peak_rss_kib"] >= previous,
        "q17_timing",
    )
    return row["peak_rss_kib"]


def validate_records(data, load, records, decoder):
    require(
        type(load) is dict
        and set(load) == set(TIME)
        and type(records) is list
        and len(records) == len(data.pcm) * 2,
        "q17_count",
    )
    peak = timing(load, 0)
    seq = iter(records)
    for name in PASSES:
        for position, i in enumerate(ordering(len(data.pcm), name)):
            row = next(seq)
            require(
                type(row) is dict
                and set(row)
                == {
                    "order",
                    "position",
                    "index",
                    "signal",
                    "samples",
                    "tokens",
                    "text",
                    "status",
                    *TIME,
                }
                and row["order"] == name
                and row["signal"] == data.keys[i]
                and all(
                    type(row[k]) is int and row[k] == v
                    for k, v in (
                        ("position", position),
                        ("index", i),
                        ("samples", len(data.pcm[i])),
                    )
                ),
                "q17_schedule",
            )
            peak = timing(row, peak)
            text, ids = row["text"], row["tokens"]
            require(
                type(ids) is list and type(text) is str and len(text.encode()) <= 8192,
                "q17_text",
            )
            if row["status"] == "error":
                require(not ids and not text, "q17_error")
                continue
            cap = cpu.GENERATE["max_new_tokens"]
            require(
                row["status"] == "ok"
                and 0 < len(ids) <= cap
                and all(type(t) is int and 0 <= t < len(decoder.tokenizer) for t in ids)
                and not any(t in cpu.EOS for t in ids[:-1])
                and (ids[-1] in cpu.EOS or len(ids) == cap)
                and decoder.decode(ids, skip_special_tokens=True) == text,
                "q17_tokens",
            )


def validation(raw, origin, config, data, decoder):
    require(len(raw) <= LIMIT, "q17_size")
    obj = parse(raw)
    require(
        set(obj)
        == {
            "schema",
            "synthetic_only",
            "production_authorized_by_report",
            "source",
            "config",
            "inputs",
            "load",
            "records",
        }
        and obj["schema"] == SCHEMA
        and obj["synthetic_only"] is True
        and obj["production_authorized_by_report"] is False
        and encode(obj) == raw
        and encode(obj["source"]) == encode(origin)
        and encode(obj["config"]) == encode(config)
        and encode(obj["inputs"]) == encode(data.meta),
        "q17_context",
    )
    validate_records(data, obj["load"], obj["records"], decoder)
    return obj


def run(root, model, out, verify=None):
    pattern = r"q17-readings-[a-z0-9]{1,25}\.json"
    raw = location(root, out, pattern, verify)
    origin = source()
    config = cpu.contract(model)
    data = inventory(root)
    if raw is None:
        tick = start()
        engine = cpu.Reader(model)
        load = elapsed(tick)
        raw = encode(
            dict(
                schema=SCHEMA,
                source=origin,
                config=config,
                inputs=data.meta,
                synthetic_only=True,
                production_authorized_by_report=False,
                load=load,
                records=collect(data, engine),
            )
        )
        decoder = engine.processor
    else:
        decoder = cpu.processor(model)
    obj = validation(raw, origin, config, data, decoder)
    require(source() == origin and cpu.contract(model) == config, "q17_drift")
    if verify is None:
        require(inventory(root).meta == data.meta, "q17_changed")
        publish(out, raw)
    require(location(root, out, pattern, sha(raw)) == raw, "q17_output")
    return sha(raw), obj, data


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("root", "model", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.model, args.out, args.verify)[0])
    except Exception as e:
        code = str(e) if isinstance(e, Invalid) else ""
        print(code if code in PUBLIC else "q17_failed", file=sys.stderr)
        return 1
    return 0


PUBLIC = frozenset(
    {
        "q17_inventory",
        "q17_files",
        "q17_weights",
        "q17_load",
        "q17_tokens",
        "q17_environment",
        "q17_signal",
        "q17_changed",
        "q17_timing",
        "q17_existing",
        "q17_location",
        "q17_private",
        "q17_drift",
        "q17_output",
        "q17_context",
        "q17_pin",
        "q17_protocol",
        "q17_prefix",
        "q17_count",
        "q17_schedule",
    }
)


if __name__ == "__main__":
    sys.exit(main())
