"""WN8. Two independent Turbo passes over fixed synthetic, closed windows."""

import importlib.metadata as meta
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import profile_stage as store
import wake_encoder_inputs as inputs
import whisper_cache as turbo

fa = turbo.fa
REPORT = "index.json"
CHANNELS = 1280
CADENCE = 10
VAD = inputs.front.old.data.old.front.hf.VAD


def source():
    return dict(
        plan=inputs.source(),
        files={
            name: exp.digest(exp.LAB / (name + ".py"))
            for name in (
                "wake_encoder_cache",
                "factor_reads",
                "polarity_encoder",
                "whisper_cache",
                "measure",
                "profile_stage",
                "solo_island",
            )
        },
        worker=exp.digest(exp.ROOT / fa.nbest.WORKER),
        weights=fa.si.TURBO,
        vad=VAD,
    )


def runtime(root):
    pins = {**fa.VERSIONS, "onnxruntime": inputs.front.old.data.old.front.ORT}
    fw = meta.distribution("faster-whisper")
    require(
        pins["onnxruntime"] == "1.24.3"
        and pins["numpy"] == np.__version__
        and {name: meta.version(name) for name in pins} == pins
        and exp.digest(Path(fw.locate_file("faster_whisper/assets/silero_vad_v6.onnx")))
        == fa.VAD
        and exp.digest(root / "assets/models/vad/silero_vad.onnx") == VAD,
        "wn8_environment",
    )
    return dict(
        versions=pins,
        fw_vad=fa.VAD,
        device=0,
        threads=2,
        precision="float16",
        model=fa.nbest.MODEL,
    )


def _folder(root, purpose, replica):
    require(
        purpose in inputs.COUNTS and type(replica) is int and replica in (1, 2),
        "wn8_target",
    )
    return root / f"wn8-{purpose}-enc{replica}"


def _name(i):
    return f"{i:05}.f16le"


def _decode(raw, steps):
    require(
        type(raw) is bytes
        and type(steps) is int
        and 1 <= steps <= 1000
        and len(raw) == 2 * steps * CHANNELS,
        "wn8_shape",
    )
    y = np.frombuffer(raw, dtype="<f2").reshape(steps, CHANNELS)
    require(np.isfinite(y).all(), "wn8_finite")
    return y


def extract(model, clip, pin):
    require(inputs.key(clip) == pin, "wn8_original")
    start = time.perf_counter_ns()
    full = turbo.matrix(model, clip)
    steps = len(clip) // 320
    raw = full[: steps * 2 * CHANNELS]
    elapsed = (time.perf_counter_ns() - start) / 1e6
    require(len(full) == turbo.SIZE and inputs.key(clip) == pin, "wn8_mutation")
    _decode(raw, steps)
    return raw, elapsed


def _produce(folder, model, slots, replica):
    n = len(slots)
    rows = [None] * n
    cost = []
    meter = []
    for step, i in enumerate(range(n) if replica == 1 else reversed(range(n))):
        if step % CADENCE == 0:
            sample = fa._sample()
            meter.append([step, sample])
            if sample[1] >= 74:
                time.sleep(0.65)
        part, index, pin, clip = slots[i]
        raw, ms = extract(model, clip, pin)
        cost.append(ms)
        store.publish(folder / _name(i), raw)
        rows[i] = [part, index, pin, len(clip) // 320, sha(raw)]
        if (step + 1) % 500 == 0:
            print("encoded", step + 1, file=sys.stderr, flush=True)
    meter.append([n, fa._sample()])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rows, dict(encode_ms=measure.percentiles(cost), samples=meter, rss_kib=rss)


def _cost(n, load, perf):
    require(
        type(load) is dict
        and load.keys() == {"before", "ready", "load_ms"}
        and type(load["load_ms"]) is float
        and math.isfinite(load["load_ms"])
        and load["load_ms"] > 0,
        "wn8_load",
    )
    fa._budget(load["before"], True)
    fa._budget(load["ready"], False)
    require(
        type(perf) is dict
        and perf.keys() == {"encode_ms", "samples", "rss_kib"}
        and type(perf["rss_kib"]) is int
        and perf["rss_kib"] > 0,
        "wn8_cost",
    )
    q = perf["encode_ms"]
    require(
        type(q) is dict
        and q.keys() == {"n", "p50", "p95", "p99"}
        and type(q["n"]) is int
        and q["n"] == n,
        "wn8_count",
    )
    values = [q[k] for k in ("p50", "p95", "p99")]
    require(
        all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values)
        and values == sorted(values),
        "wn8_times",
    )
    indices = [*range(0, n, CADENCE), n]
    samples = perf["samples"]
    require(type(samples) is list and len(samples) == len(indices), "wn8_cadence")
    for i, entry in zip(indices, samples, strict=True):
        require(
            type(entry) is list
            and len(entry) == 2
            and type(entry[0]) is int
            and entry[0] == i,
            "wn8_sample",
        )
        fa._budget(entry[1], False)


def _report(git, before, runtime, inventory, replica, rows, load, perf):
    require(
        type(git) is str
        and re.fullmatch("[0-9a-f]{40}", git)
        and type(rows) is list
        and len(rows) == inventory["count"],
        "wn8_origin",
    )
    _cost(len(rows), load, perf)
    return encode(
        dict(
            schema="nexa-synthetic-wn8-encoder-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized=False,
            producer=git,
            source=before,
            runtime=runtime,
            inventory=inventory,
            replica=replica,
            reversed=replica == 2,
            frames=rows,
            semantic_sha256=sha(encode(rows)),
            load=load,
            performance=perf,
        )
    )


def _inspect(folder, pin, identity, slots, keep):
    store.private(folder, folder=True)
    raw = store.locked(folder / REPORT, pin)
    r = store.record(raw, "wn8_json")
    rows = r["frames"]
    require(
        _report(*identity, rows, r["load"], r["performance"]) == raw
        and len(rows) == len(slots),
        "wn8_receipt",
    )
    require(
        {p.name for p in folder.iterdir()} == {REPORT, *map(_name, range(len(rows)))},
        "wn8_files",
    )
    retained = []
    for i, (row, (part, idx, key, clip)) in enumerate(zip(rows, slots, strict=True)):
        size = len(clip) // 320
        require(
            type(row) is list
            and len(row) == 5
            and encode(row[:4]) == encode([part, idx, key, size])
            and key == inputs.key(clip)
            and type(row[4]) is str
            and re.fullmatch("[0-9a-f]{64}", row[4]),
            "wn8_link",
        )
        values = _decode(store.locked(folder / _name(i), row[4]), size)
        if keep:
            retained.append(values.astype(np.float32, order="C"))
    require(store.locked(folder / REPORT, pin) == raw, "wn8_replaced")
    return r["semantic_sha256"], retained


def _start(root, purpose, agenda):
    store.private(root, folder=True)
    stamps = fa.si.weights(root)
    before = source()
    env = runtime(root)
    bank = inputs.population(root, purpose)
    inventory = bank.inventory()
    require(sha(encode(inventory)) == agenda, "wn8_preflight")
    return stamps, before, env, inventory, bank


def _end(root, stamps, before, env):
    inputs.unchanged(root)
    require(
        fa.si.weights(root) == stamps and source() == before and runtime(root) == env,
        "wn8_changed",
    )


def verified(root, purpose, agenda, pins, producer, *, keep=None):
    require(keep is None or type(keep) is int and keep in (1, 2), "wn8_keep")
    pins = inputs.journey.wn6.fit.pins(pins)
    stamps, before, env, inventory, bank = _start(root, purpose, agenda)
    seals = []
    selected = None
    for i, pin in enumerate(pins, 1):
        seal, values = _inspect(
            _folder(root, purpose, i),
            pin,
            (producer, before, env, inventory, i),
            bank.slots,
            i == keep,
        )
        seals.append(seal)
        if i == keep:
            selected = values
    require(seals[0] == seals[1], "wn8_drift")
    _end(root, stamps, before, env)
    for i, pin in enumerate(pins, 1):
        store.locked(_folder(root, purpose, i) / REPORT, pin)
    return bank, selected, seals[0]


def run(root, purpose, agenda, i):
    out = _folder(root, purpose, i)
    require(not os.path.lexists(out), "wn8_occupied")
    git = exp.source()
    stamps, before, env, inventory, bank = _start(root, purpose, agenda)
    need = sum(len(clip) // 320 * CHANNELS * 2 for *_, clip in bank.slots)
    require(shutil.disk_usage(root).free > (60 << 30) + need, "wn8_capacity")
    fa._environment()
    model, load = fa._model(root)
    require(
        model.model.n_mels == 128 and model.feature_extractor.hop_length == 160,
        "wn8_mels",
    )
    with store.pending(root, out) as tmp:
        rows, perf = _produce(tmp, model, bank.slots, i)
        del model
        ident = (git["git"], before, env, inventory, i)
        raw = _report(*ident, rows, load, perf)
        pin = sha(raw)
        store.publish(tmp / REPORT, raw)
        _inspect(tmp, pin, ident, bank.slots, False)
        _end(root, stamps, before, env)
        require(git == exp.source() and bank.inventory() == inventory, "wn8_order")
    return pin


def main():
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("purpose", choices=inputs.COUNTS)
    p.add_argument("--agenda", required=True)
    p.add_argument("--producer")
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replica", type=int, choices=(1, 2))
    modes.add_argument("--verify", nargs=2)
    args = p.parse_args()
    try:
        require((args.producer is None) == (args.verify is None), "wn8_args")
        agenda = inputs.front.old.pin(args.agenda)
        if args.verify is None:
            print(run(args.root, args.purpose, agenda, args.replica))
        else:
            print(
                verified(args.root, args.purpose, agenda, args.verify, args.producer)[2]
            )
    except KeyboardInterrupt:
        print("wn8_interrupted", file=sys.stderr)
        return 130
    except Exception as error:
        safe = isinstance(error, exp.Invalid) and re.fullmatch(
            r"(?:wn8|fa1)_[a-z0-9_]{1,32}", str(error)
        )
        print(str(error) if safe else "wn8_encoder_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
