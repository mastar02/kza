"""SS98-A. Two sealed, independently generated orders of the same synthetic mix."""

from collections import Counter
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import time

import numpy as np

import experiment as exp
from experiment import Invalid, require
from fresh_bank import to_wave
from hybrid_run import encode, sha
import onset_evidence as onset
import profile_stage as store
import separation_model as model
from separation_signal import project
import voice_design_adapter as adapter
import voice_design_bank as bank


SIZE = {"ba1": 1204, "vd86": 1536}
PLAN = "0362234b6b1009fe6f4082a55f1c6d1ba833cf62ef608802224790032818d84d"
ORDERS = ("forward", "reverse")
INDEX = "index.json"
MANIFEST = "manifest.jsonl"
TORCH = "2.11.0+cpu"
THREADS = 2


def _out(root, suite, arm, baseline):
    require(
        isinstance(root, Path)
        and type(suite) is str
        and suite in SIZE
        and type(arm) is str
        and arm in model.WEIGHTS,
        "ss98_mode",
    )
    store.private(root, folder=True)
    bank._pin(baseline)
    return root / f"ss98-{suite}-{arm}"


def _proof(root, suite, baseline):
    folder = root / ("ft97-" + suite)
    stamp, raw = onset._sealed(folder, baseline)
    index = store.record(raw, "ss98_proof")
    files = [index["activity"][s + ".jsonl"] for s in onset.SUITES[suite][1]]
    return stamp, bank._pin(index["seal"]), list(map(bank._pin, files))


def _load(root, suite, baseline):
    _, source, activity = _proof(root, suite, baseline)
    slots, events, _, _ = onset.verified(root, suite, source, activity, verify=baseline)
    require(len(events) == len(slots) == SIZE[suite], "ss98_slots")
    return slots, events


def _source():
    require(exp.digest(exp.LAB / "SEPARATION_STUDY.md") == PLAN, "ss98_plan")
    return dict(
        **exp.source(),
        files={
            name: exp.digest(exp.LAB / (name + ".py"))
            for name in (
                "separation_bank",
                "separation_model",
                "separation_signal",
                "signal_views",
                "onset_evidence",
                "voice_design_bank",
                "voice_design_adapter",
                "sherpa_inputs",
                "fresh_bank",
                "profile_stage",
                "hybrid_run",
                "experiment",
            )
        },
    )


def _stamps(root, suite, baseline):
    stamp, seal, activity = _proof(root, suite, baseline)
    state = store.private(root, folder=True)
    _, raw_stamp, _, pins = onset._input(root, suite, seal)
    return (
        stamp,
        seal,
        activity,
        raw_stamp,
        onset._snapshot(root, suite, state, pins),
        _source(),
    )


def _runtime():
    import torch

    require(
        str(torch.__version__) == TORCH and not torch.cuda.is_initialized(),
        "ss98_runtime",
    )
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    require(torch.get_num_threads() == THREADS, "ss98_threads")


def _capacity(root, slots):
    need = sum(2 * (x.size * 2 + 8192) for _, x, _ in slots if x is not None)
    require(shutil.disk_usage(root).free > need + (16 << 30), "ss98_capacity")


def _recipe(suite, arm, baseline, source):
    return dict(
        schema="nexa-synthetic-ss98-adapter-v1",
        suite=suite,
        arm=arm,
        baseline=baseline,
        plan=PLAN,
        samples_per_second=16000,
        torch=TORCH,
        threads=THREADS,
        source=source,
        model_sha256=model.WEIGHTS[arm][1],
        scheduled=SIZE[suite],
        synthetic_only=True,
        offline_full_wave=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        functional_success_measured=False,
    )


def _ordered(slots, direction):
    return range(len(slots)) if direction == "forward" else reversed(range(len(slots)))


def _name(i):
    return f"blind-ss98-{i:04d}"


def _manifest(slots, rows, direction):
    return b"".join(
        encode(
            dict(
                schema="nexa-synthetic-v1",
                split="blind",
                id=_name(i),
                sha256=rows[i]["sha256"],
                samples=slots[i][1].size,
            )
        )
        for i in _ordered(slots, direction)
        if rows[i] is not None
    )


def _make(root, tmp, slots, recipe):
    rows = [None] * len(slots)
    timing = {}
    for direction in ORDERS:
        folder = tmp / direction
        folder.mkdir(mode=0o700)
        start = time.perf_counter_ns()
        reader = model.load(root, recipe["arm"])
        clock = time.process_time_ns()
        load_ns = time.perf_counter_ns() - start
        ns = []
        for n, i in enumerate(_ordered(slots, direction), 1):
            _, x, m = slots[i]
            if x is None:
                continue
            # Own a read-only copy, never lend the bank to inference.
            sample = np.frombuffer(x.tobytes(), dtype="<f4")
            before = time.perf_counter_ns()
            separated = reader(sample)
            wav, detail = project(sample, separated)
            _decision(recipe["arm"], detail)
            ns.append(time.perf_counter_ns() - before)
            require(sample.tobytes() == x.tobytes(), "ss98_mutation")
            item = dict(
                id=_name(i), original=m["sha256"], sha256=sha(wav), decision=detail
            )
            if direction == "forward":
                rows[i] = item
            else:
                require(encode(rows[i]) == encode(item), "ss98_nonrepeatable")
            store.publish(folder / (_name(i) + ".wav"), wav)
            if n % 32 == 0 or n == len(slots):
                print("SS98", direction, n, len(slots), flush=True)
        del reader
        require(ns, "ss98_no_audio")
        store.publish(folder / MANIFEST, _manifest(slots, rows, direction))
        timing[direction] = dict(
            load_ns=load_ns,
            wall_ns=time.perf_counter_ns() - start,
            cpu_ns=time.process_time_ns() - clock,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            inference_and_projection_ns=ns,
        )
    raw = encode(
        dict(
            **recipe,
            rows=rows,
            timing=timing,
            counts=Counter(r["decision"]["status"] for r in rows if r is not None),
        )
    )
    store.publish(tmp / INDEX, raw)
    return sha(raw)


def _score(value, ppm):
    require(type(value) is str and len(value) <= 32, "ss98_number")
    try:
        number = float.fromhex(value)
    except (ValueError, OverflowError):
        raise Invalid("ss98_number") from None
    require(
        0 <= number <= 1
        and not value.startswith("-")
        and number.hex() == value
        and type(ppm) is int
        and round(number * 1_000_000) == ppm,
        "ss98_number",
    )
    return number


def _decision(arm, d):
    require(
        type(d) is dict
        and d.keys()
        == {
            "choice",
            "best_hex",
            "next_hex",
            "best_ppm",
            "next_ppm",
            "limited",
            "flipped",
            "status",
        },
        "ss98_fields",
    )
    status, k = d["status"], d["choice"]
    top = _score(d["best_hex"], d["best_ppm"])
    count = 1 if arm == "enhance" else 2
    if count == 1:
        require(d["next_hex"] is None and d["next_ppm"] is None, "ss98_single")
        second = None
    else:
        second = _score(d["next_hex"], d["next_ppm"])
        require(second <= top, "ss98_order")
    require(
        status in ("selected", "silent", "empty", "weak", "tie")
        and type(d["limited"]) is type(d["flipped"]) is bool,
        "ss98_detail",
    )
    # Replay the FP64 predicates, even when the printed scores round to a tie.
    if status == "selected":
        require(
            type(k) is int
            and 0 <= k < count
            and top >= 0.65
            and (count == 1 or top - second >= 0.05),
            "ss98_choice",
        )
    else:
        require(
            k is None
            and not d["limited"]
            and not d["flipped"]
            and (
                (status in ("silent", "empty") and top == 0)
                or (status == "weak" and top < 0.65)
                or (
                    status == "tie"
                    and count == 2
                    and top >= 0.65
                    and top - second < 0.05
                )
            ),
            "ss98_fallback",
        )


def _read(folder, slots, recipe, pin):
    stamp = adapter._snapshot(folder)
    raw = store.locked(folder / INDEX, bank._pin(pin))
    obj = store.record(raw, "ss98_index")
    rows, timing = obj["rows"], obj["timing"]
    require(
        type(rows) is list
        and len(rows) == len(slots)
        and type(timing) is dict
        and timing.keys() == set(ORDERS),
        "ss98_inventory",
    )
    source = dict(recipe["source"])
    producer = obj["source"]["git"]
    require(
        type(producer) is str and re.fullmatch("[0-9a-f]{40}", producer),
        "ss98_producer",
    )
    source["git"] = producer
    pcm = []
    names = {MANIFEST}
    for i, (r, (_, x, m)) in enumerate(zip(rows, slots, strict=True)):
        if x is None:
            require(r is None, "ss98_hole")
            pcm.append(None)
            continue
        name = _name(i)
        require(
            type(r) is dict
            and r.keys() == {"id", "original", "sha256", "decision"}
            and r["id"] == name
            and r["original"] == m["sha256"]
            and m["samples"] == x.size,
            "ss98_slot",
        )
        _decision(recipe["arm"], r["decision"])
        filename = name + ".wav"
        names.add(filename)
        wav = store.locked(folder / "forward" / filename, bank._pin(r["sha256"]))
        require(
            len(wav) == 44 + 2 * x.size
            and to_wave(wav[44:]) == wav
            and store.locked(folder / "reverse" / filename, r["sha256"]) == wav,
            "ss98_wave",
        )
        y = bank._decode(wav[44:])
        if r["decision"]["status"] != "selected":
            require(x.tobytes() == y.tobytes(), "ss98_original")
        else:
            require(abs(y).max() <= 31130 / 32768, "ss98_ceiling")
        pcm.append(np.frombuffer(y.tobytes(), dtype="<f4"))
    require(len(names) > 1, "ss98_empty")
    for direction in ORDERS:
        t = timing[direction]
        ns = t["inference_and_projection_ns"]
        require(
            type(ns) is list
            and len(ns) == len(names) - 1
            and t.keys()
            == {
                "load_ns",
                "wall_ns",
                "cpu_ns",
                "peak_rss_kib",
                "inference_and_projection_ns",
            }
            and all(
                type(v) is int and v > 0
                for v in [
                    *ns,
                    t["wall_ns"],
                    t["load_ns"],
                    t["cpu_ns"],
                    t["peak_rss_kib"],
                ]
            )
            and sum(ns) + t["load_ns"] <= t["wall_ns"],
            "ss98_cost",
        )
        require(
            stamp[2][direction][1].keys() == names
            and store.locked(folder / direction / MANIFEST)
            == _manifest(slots, rows, direction),
            "ss98_manifest",
        )
    counts = Counter(r["decision"]["status"] for r in rows if r is not None)
    require(
        encode(dict(recipe, source=source, rows=rows, timing=timing, counts=counts))
        == raw
        and stamp == adapter._snapshot(folder),
        "ss98_drift",
    )
    return pcm, obj


def verified(root, suite, arm, baseline, pin):
    """Rebuild both sealed manifests and their baseline. Does not repeat inference."""
    try:
        out = _out(root, suite, arm, baseline)
        before = _stamps(root, suite, baseline)
        prior = adapter._snapshot(out)
        slots, events = _load(root, suite, baseline)
        views, index = _read(out, slots, _recipe(suite, arm, baseline, _source()), pin)
        require(
            before == _stamps(root, suite, baseline)
            and prior == adapter._snapshot(out),
            "ss98_changed",
        )
        return slots, events, views, index
    except (KeyError, ValueError, TypeError, ArithmeticError, OSError, IndexError):
        raise Invalid("ss98_verify") from None


def run(root, suite, arm, baseline, verify=None):
    if verify is not None:
        verified(root, suite, arm, baseline, verify)
        return verify
    out = _out(root, suite, arm, baseline)
    require(not os.path.lexists(out), "ss98_exists")
    _runtime()
    before = _stamps(root, suite, baseline)
    slots, _ = _load(root, suite, baseline)
    _capacity(root, slots)
    recipe = _recipe(suite, arm, baseline, _source())
    with store.pending(root, out) as tmp:
        pin = _make(root, tmp, slots, recipe)
        _read(tmp, slots, recipe, pin)
        require(before == _stamps(root, suite, baseline), "ss98_changed")
    return pin


def main(argv=None):
    mask = os.umask(0o077)
    try:
        parser = exp.Parser(allow_abbrev=False, description=__doc__)
        parser.add_argument("root", type=Path)
        parser.add_argument("suite", choices=SIZE)
        parser.add_argument("arm", choices=model.WEIGHTS)
        parser.add_argument("baseline")
        parser.add_argument("--verify", action="append")
        args = parser.parse_args(argv)
        [pin] = args.verify or [None]
        print(run(args.root, args.suite, args.arm, args.baseline, pin))
        return 0
    except (Exception, KeyboardInterrupt, SystemExit):
        print("ss98_bank_failure", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
