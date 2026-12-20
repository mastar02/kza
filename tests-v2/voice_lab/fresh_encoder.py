"""VN99-E. Freeze one Turbo encoder matrix per distinct VD86 first interval.

The caller pins the FT97 summary. The private header binds the complete
VN99-I layout, including absent positions, without passing it to the model.
Verification rebuilds that inventory on CPU and reads every feature file.
"""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import re
import resource
import shutil
import time

import numpy as np

import experiment as exp
from experiment import require
import factor_reads as gpu
from fresh_bank import publish
import fresh_intervals as inputs
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_project as project
import voice_design_bank as bank
import whisper_cache as cache
from whisper_lateral_run import _times

ASSETS = "vn99-enc1"
RESERVE = 24 << 30
MAX_INPUTS = cache.LEARN + cache.TEST


def _pin(value):
    return type(value) is str and re.fullmatch(cache.DIGEST, value) is not None


def _catalog(pcm, layout, overlap):
    require(
        type(pcm) is dict
        and 1 <= len(pcm) <= MAX_INPUTS
        and type(layout) is list
        and len(layout) == 1536
        and type(overlap) is dict,
        "vn99e_inventory",
    )
    for k, x in pcm.items():
        require(
            _pin(k)
            and type(x) is np.ndarray
            and x.flags.c_contiguous
            and not x.flags.writeable
            and type(x.base) is bytes
            and x.dtype.metadata is None
            and x.size <= 112000
            and cache.vp.signal_digest(x) == k,
            "vn99e_signal",
        )
    ordered = {}
    missing = []
    present = dict.fromkeys(inputs.VIEWS, 0)
    for i, row in enumerate(layout):
        require(
            type(row) is dict
            and row.keys() == {"slot", "key", *inputs.VIEWS}
            and type(row["slot"]) is int
            and row["slot"] == i
            and (row["key"] is None or _pin(row["key"])),
            "vn99e_slot",
        )
        if row["key"] is None:
            missing.append(i)
        for name in inputs.VIEWS:
            part = row[name]
            if part is None:
                continue
            require(
                row["key"] is not None
                and type(part) is dict
                and part.keys() == {"key", "start", "end", "closed"}
                and _pin(part["key"])
                and part["key"] in pcm
                and type(part["start"]) is type(part["end"]) is int
                and part["start"] >= 0
                and part["start"] % inputs.voice.FRAME == 0
                and part["end"] - part["start"] == pcm[part["key"]].size
                and (
                    part["closed"] is None
                    if name == "native"
                    else type(part["closed"]) is bool
                ),
                "vn99e_interval",
            )
            ordered[part["key"]] = None
            present[name] += 1
    require(
        list(ordered) == list(pcm)
        and overlap.get("activity_source") == inputs.ACTIVITY_SOURCE
        and overlap.get("independent_validation") is False
        and type(overlap.get("scheduled")) is int
        and overlap["scheduled"] == len(layout)
        and encode(overlap.get("missing_positions")) == encode(missing)
        and encode(overlap.get("present")) == encode(present),
        "vn99e_schedule",
    )
    return list(ordered)


def _source():
    require(
        all(
            Path(m.__file__).resolve().parent == exp.LAB
            for m in (
                exp,
                gpu,
                stage,
                project,
                cache,
                cache.vp,
                inputs,
                inputs.ft97,
                bank,
            )
        ),
        "vn99e_source",
    )
    return project._source()


def _restore(root, baseline):
    require(isinstance(root, Path) and _pin(baseline), "vn99e_baseline")
    stage.private(root, folder=True)
    source = _source()
    pcm, layout, overlap = inputs.load(root, baseline)
    keys = _catalog(pcm, layout, overlap)
    expected = dict(
        schema="vn99-encoder-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        baseline=baseline,
        order=sha(encode(keys)),
        layout=sha(encode(layout)),
        overlap=overlap,
        unique=len(keys),
        size=cache.SIZE,
        shape=cache.SHAPE,
        dtype="<f2",
        weights=gpu.si.TURBO,
        packages=gpu._packages(),
        source=source,
    )
    require(source == _source(), "vn99e_source")
    return list(pcm.values()), keys, deepcopy(expected)


def _check(obj, expected):
    n = expected["unique"]
    fields = ("load", "samples", "pins", "latency_ns", "resources")
    require(
        type(obj) is dict
        and obj.keys() == set(expected).union(fields)
        and encode({k: obj[k] for k in expected}) == encode(expected),
        "vn99e_metadata",
    )
    load, samples, pins, times, cost = (obj[k] for k in fields)
    # Different PCM keys can encode to identical bytes. Authenticate each index.
    require(
        type(load) is dict
        and load.keys() == {"before", "ready", "load_ms"}
        and type(load["load_ms"]) in (int, float)
        and 0 < load["load_ms"] < 600000
        and type(samples) is list
        and all(type(r) is list and len(r) == 2 and type(r[0]) is int for r in samples)
        and [r[0] for r in samples] == [*range(0, n, 10), n]
        and type(pins) is list
        and len(pins) == n
        and all(map(_pin, pins))
        and type(times) is list
        and len(times) == n
        and all(type(t) is int and t > 0 for t in times)
        and _times(cost)["wall_ns"] >= sum(times),
        "vn99e_measurements",
    )
    gpu._budget(load["before"], True)
    gpu._budget(load["ready"], False)
    for _, value in samples:
        gpu._budget(value, False)
    return pins


def _verify(root, folder, seal, keys, expected):
    before = bank._snapshot(folder)
    require(
        before[1].keys() == {cache.HEADER, *(cache._key(i) for i in range(len(keys)))},
        "vn99e_files",
    )
    raw = stage.locked(folder / cache.HEADER, seal)
    obj = stage.record(raw, "vn99e_json")
    require(encode(obj) == raw, "vn99e_canonical")
    pins = _check(obj, expected)
    for i in range(len(keys)):
        cache.fetch(folder, pins, i)
    # The initial PCM has been released before replaying both FT97 schedules.
    again, restored = _restore(root, expected["baseline"])[1:]
    require(
        keys == again
        and encode(restored) == encode(expected)
        and stage.locked(folder / cache.HEADER, seal) == raw
        and before == bank._snapshot(folder),
        "vn99e_drift",
    )
    return pins, before


def authenticated(root: Path, baseline: str, seal: str):
    """Return ordered PCM keys, bounded feature seals and the static header."""
    require(isinstance(root, Path) and _pin(baseline) and _pin(seal), "vn99e_pin")
    stage.private(root, folder=True)
    folder = root / ASSETS
    before = bank._snapshot(folder)
    stage.locked(folder / cache.HEADER, seal)
    keys, expected = _restore(root, baseline)[1:]
    pins, checked = _verify(root, folder, seal, keys, expected)
    require(checked == before, "vn99e_drift")
    return keys, pins, expected


def run(root: Path, baseline: str):
    stage.private(root, folder=True)
    folder = root / ASSETS
    require(not os.path.lexists(folder), "vn99e_new")
    pcm, keys, expected = _restore(root, baseline)
    require(
        shutil.disk_usage(root).free > RESERVE + len(keys) * cache.SIZE,
        "vn99e_capacity",
    )
    weights = gpu.si.weights(root)
    gpu._environment()
    with stage.pending(root, folder) as tmp:
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        model, load = gpu._model(root)
        try:
            require(
                model.model.n_mels == 128 and model.feature_extractor.hop_length == 160,
                "vn99e_mel",
            )
            # The WLA1 helper prints progress every 250 signals.
            with redirect_stdout(io.StringIO()):
                measured = cache._rows(tmp, pcm, model)
            cost = dict(
                wall_ns=time.perf_counter_ns() - start,
                cpu_ns=time.process_time_ns() - cpu,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        finally:
            del model
        require([sha(x) for x in pcm] == keys, "vn99e_pcm")
        del pcm
        raw = encode(dict(**expected, load=load, resources=cost, **measured))
        seal = sha(raw)
        publish(tmp / cache.HEADER, raw)
        require(weights == gpu.si.weights(root), "vn99e_weights")
        _, before = _verify(root, tmp, seal, keys, expected)
        require(shutil.disk_usage(root).free > RESERVE, "vn99e_capacity")
    # Rename changes directory times. Children must remain the exact same files.
    after = bank._snapshot(folder)
    require(
        before[0][:2] == after[0][:2]
        and before[1] == after[1]
        and stage.locked(folder / cache.HEADER, seal) == raw,
        "vn99e_commit",
    )
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("--verify", action="append")
    a = parser.parse_args(argv)
    try:
        if a.verify is None:
            pin = run(a.root, a.baseline)
        else:
            require(len(a.verify) == 1, "vn99e_verify")
            pin = a.verify[0]
            authenticated(a.root, a.baseline, pin)
        print(pin)
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
