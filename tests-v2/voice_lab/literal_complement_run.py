"""WN15-R. Two CPU passes over the located synthetic FJ1 publications.

Only the PCM slots enter the WN13 reader. The cold vote includes preparation.
Input extraction and authentication are outside the per-pass process clocks.
"""

from dataclasses import astuple
import os
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from literal_complement import Bank, Wave
import literal_delivery_run as reader
import signal_views

store = reader.store
PLAN = "2e2c82f6b14f79b5e2e3c14ce127108eb8cbfb11ebfaa46d5890e30b24df0366"
MAX_WAVES = 1204
Vote = tuple[int, int] | None
_LIMIT = 2**53


def _digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def source() -> str:
    """Bind the reader and helpers by content, independent of the calling CLI."""
    lab = Path(__file__).resolve().parent
    modules = (
        reader,
        reader.measure,
        store,
        exp,
        signal_views,
        *(
            sys.modules[f.__module__]
            for f in (Bank, encode, exp.digest, store.read, store.parse, store.publish)
        ),
    )
    files = [Path(m.__file__) for m in modules]
    require(reader.LAB == lab and all(p == lab / p.name for p in files), "wn15r_path")
    files.extend(
        (
            Path(__file__),
            lab / "LITERAL_COMPLEMENT.md",
            lab / "LITERAL_DELIVERY_RUN.md",
            lab / "private_literal_run.py",
        )
    )
    files.extend(
        reader.ML / (name + ".py")
        for name in ("literal_probe", "literal_mass", "offline", "trial_voice")
    )
    require(all(p.is_file() and not p.is_symlink() for p in files), "wn15r_source")
    pins = {p.name: exp.digest(p) for p in files}
    require(pins["LITERAL_COMPLEMENT.md"] == PLAN, "wn15r_plan")
    return sha(encode(pins))


def _bank(bank):
    require(
        type(bank) is Bank
        and _digest(bank.seal)
        and type(bank.slots) is type(bank.pcm) is list
        and type(bank.forward) is type(bank.reverse) is list
        and 0 < len(bank.forward) == len(bank.reverse) <= MAX_WAVES
        and len(bank.slots) == len(bank.pcm) <= 2 * len(bank.forward),
        "wn15r_bank",
    )
    slots = tuple(bank.slots)
    for k, (slot, x) in enumerate(zip(slots, bank.pcm, strict=True)):
        require(
            type(slot) is tuple
            and len(slot) == 2
            and _digest(slot[0])
            and type(slot[1]) is int
            and (not k or slots[k - 1] < slot),
            "wn15r_slot",
        )
        # LP5 solo uses the unscaled S16 track. Delayed/halved channels
        # would violate this contract. Unlocated publications have no slot.
        require(
            type(x) is np.ndarray
            and x.dtype == np.dtype("<f4")
            and x.dtype.metadata is None
            and x.ndim == 1
            and x.flags.c_contiguous
            and not x.flags.writeable
            and 0 < x.size == slot[1]
            and x.size % 1280 == 0
            and sha(x) == slot[0]
            and not np.any(x.view("<u4") == 0x80000000),
            "wn15r_pcm",
        )
        signal_views.pcm_units(x)

    used = set()
    previous = -1
    for a, b in zip(bank.forward, bank.reverse, strict=True):
        for w in (a, b):
            require(
                type(w) is Wave
                and type(w.index) is int
                and previous < w.index < MAX_WAVES
                and type(w.samples) is int
                and type(w.status) is str
                and type(w.control) is type(w.literal) is type(w.cut) is bool
                and (w.first is None or type(w.first) is str)
                and (
                    w.expected is None
                    or (
                        type(w.expected) is str
                        and w.expected
                        in ("on_light", "off_light", "on_desk", "off_desk")
                    )
                ),
                "wn15r_wave",
            )
            if w.status == "unpublished":
                require(
                    w.slot is None
                    and w.samples == 0
                    and w.pcm_sha256 is w.first is None,
                    "wn15r_absent",
                )
                continue
            require(w.samples > 0 and _digest(w.pcm_sha256), "wn15r_publication")
            if w.status == "unlocated":
                require(w.slot is None, "wn15r_unlocated")
                continue
            require(
                w.status in ("complete", "partial")
                and type(w.slot) is int
                and 0 <= w.slot < len(slots)
                and slots[w.slot] == (w.pcm_sha256, w.samples),
                "wn15r_binding",
            )
            used.add(w.slot)
        require(
            (a.index, a.expected, a.control, a.literal)
            == (b.index, b.expected, b.control, b.literal),
            "wn15r_pair",
        )
        previous = a.index
    require(len(used) == len(slots), "wn15r_orphan")
    return slots


def _identity(bank):
    slots = _bank(bank)
    # The semantic seal includes the original receipts. Independently bind
    # both wave-to-slot maps even when different waves share delivery bytes.
    identity = dict(
        producer=source(),
        bank=bank.seal,
        waves=len(bank.forward),
        observations_sha256=sha(
            encode(
                [[astuple(w) for w in order] for order in (bank.forward, bank.reverse)]
            )
        ),
        slots_sha256=sha(encode(slots)),
        worker_source=reader.DIRECT,
        runtime=reader.RUNTIME,
        weights=reader.CHAR,
        minimum=reader.MIN,
        maximum=reader.MAX,
        budgets_ms=reader._THRESHOLDS,
    )
    return identity, slots


def _clock():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (
        time.perf_counter_ns(),
        time.process_time_ns(),
        rss // 1024 if sys.platform == "darwin" else rss,
    )


def _receipt(identity, slots, i, rows, process):
    require(
        type(rows) is list
        and len(rows) == len(slots)
        and type(process) is dict
        and process.keys() == {"elapsed_ns", "cpu_ns", "rss_before_kib", "rss_kib"}
        and all(type(n) is int and 0 <= n < _LIMIT for n in process.values())
        and process["elapsed_ns"] > 0
        and 0 < process["rss_before_kib"] <= process["rss_kib"],
        "wn15r_measurement",
    )
    votes = [None] * len(slots)
    elapsed, cpu = [], []
    cold = None
    for k, row in zip(reader._order(len(slots), i), rows, strict=True):
        key, n = slots[k]
        require(
            type(row) is list
            and len(row) == 6
            and type(row[0]) is type(row[2]) is int
            and type(row[1]) is str
            and row[:3] == [k, key, n],
            "wn15r_order",
        )
        vote, ns, usage = row[3:]
        if not reader._eligible(n):
            require(vote is ns is usage is None, "wn15r_excluded")
            continue
        votes[k] = reader._vote(vote)
        require(type(ns) is type(usage) is int and ns > 0 and usage >= 0, "wn15r_timer")
        if cold is None:
            cold = k
        elapsed.append(ns)
        cpu.append(usage)
    require(
        sum(elapsed) <= process["elapsed_ns"] and sum(cpu) <= process["cpu_ns"],
        "wn15r_time",
    )
    valid = [v for v in votes if v is not None]
    report = dict(
        schema="nexa-synthetic-wn15-review-v1",
        synthetic_only=True,
        production_authorized=False,
        independent_validation=False,
        physical_actions_measured=False,
        identity=identity,
        replica=i,
        order=reader.ORDERS[i - 1],
        rows=rows,
        semantic_sha256=sha(
            encode([[*s, v] for s, v in zip(slots, votes, strict=True)])
        ),
        counts=dict(
            slots=len(slots),
            eligible=len(valid),
            too_short=sum(n < reader.MIN for _, n in slots),
            too_long=sum(n > reader.MAX for _, n in slots),
            by_label=[sum(v[0] == j for v in valid) for j in range(5)],
            by_band=[sum(v[1] == j for v in valid) for j in range(4)],
        ),
        cold_slot=cold,
        cold_ns=elapsed[0] if elapsed else None,
        cold_cpu_ns=cpu[0] if cpu else None,
        cold_includes_preparation=True,
        total=reader._cost(elapsed),
        warm=reader._cost(elapsed[1:]),
        warm_cpu_ms=reader.measure.percentiles([n / 1e6 for n in cpu[1:]]),
        process=process,
    )
    return encode(report), votes


def _path(root, bank, i):
    return root / f"wn15-reads{len(bank.forward)}-{i}.json"


def produce(root: Path, bank: Bank, i: int) -> str:
    reader._order(0, i)
    store.private(root, folder=True)
    identity, slots = _identity(bank)
    path = _path(root, bank, i)
    require(not os.path.lexists(path), "wn15r_new")
    before = encode(identity)
    pcm = tuple(bank.pcm)
    t0, c0, r0 = _clock()
    rows = reader._run(root, pcm, slots, i)
    t1, c1, r1 = _clock()
    process = dict(elapsed_ns=t1 - t0, cpu_ns=c1 - c0, rss_before_kib=r0, rss_kib=r1)
    raw, _ = _receipt(identity, slots, i, rows, process)
    require(len(raw) <= store.LIMIT, "wn15r_size")
    store.private(root, folder=True)
    require(encode(_identity(bank)[0]) == before, "wn15r_changed")
    store.publish(path, raw)
    pin = sha(raw)
    require(store.locked(path, pin) == raw, "wn15r_write")
    return pin


def verified(
    root: Path, bank: Bank, pins, *, producer: str
) -> tuple[list[Vote], list[Vote]]:
    """Replay both receipts offline. Keep disagreements in canonical slot order."""
    require(
        type(pins) in (tuple, list)
        and len(pins) == 2
        and all(map(_digest, pins))
        and pins[0] != pins[1]
        and _digest(producer),
        "wn15r_pins",
    )
    store.private(root, folder=True)
    identity, slots = _identity(bank)
    require(identity["producer"] == producer, "wn15r_producer")
    before = encode(identity)
    paths = [_path(root, bank, i) for i in (1, 2)]
    records = []
    passes = []
    for i, (path, pin) in enumerate(zip(paths, pins, strict=True), 1):
        raw = store.locked(path, pin)
        data = store.record(raw, "wn15r_record")
        require(
            type(data) is dict and {"rows", "process"} <= data.keys(), "wn15r_record"
        )
        expected, votes = _receipt(identity, slots, i, data["rows"], data["process"])
        require(raw == expected, "wn15r_rebuild")
        records.append(raw)
        passes.append(votes)
    store.private(root, folder=True)
    require(
        encode(_identity(bank)[0]) == before
        and all(
            store.locked(p, h) == r
            for p, h, r in zip(paths, pins, records, strict=True)
        ),
        "wn15r_replaced",
    )
    return passes[0], passes[1]
