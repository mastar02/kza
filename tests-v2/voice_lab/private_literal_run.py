"""WN10-R. Pair the isolated CPU reviewer against WN9 on synthetic windows only."""

from collections import Counter
from pathlib import Path
import os
import platform
import resource
import signal
import sys
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import private_literal_inputs as data
import profile_stage as store
import wake_literal as baseline
import wake_literal_score as judge

LIMIT_NS = 900_000_000
FILES = ("wn10-review1.json", "wn10-review2.json")
ML = exp.ROOT / "workers/nexa-ml/src/nexa_ml"


def _worker():
    # Import the optional runtime only on a Linux laboratory machine.
    import onnxruntime as ort
    import numpy as np
    import nexa_ml.literal_mass as mass
    import nexa_ml.literal_probe as ml
    import nexa_ml.offline as offline
    import nexa_ml.trial_voice as trial

    require(
        ort.__version__ == "1.32.0"
        and np.__version__ == "2.5.5"
        and all(
            Path(m.__file__).resolve() == ML / (m.__name__.split(".")[-1] + ".py")
            for m in (ml, mass, offline, trial)
        )
        and ml._masses is mass.masses
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ.get("HF_HUB_OFFLINE") == "1"
        and platform.machine() == "x86_64"
        and sys.platform == "linux",
        "wn10_environment",
    )
    return ml, dict(
        ort=ort.__version__,
        numpy=np.__version__,
        provider="CPUExecutionProvider",
        python=platform.python_version(),
        intra=2,
        inter=1,
    )


def _source():
    return dict(
        inputs=data.source(),
        files={
            p.name: exp.digest(p)
            for p in (
                Path(__file__),
                Path(baseline.__file__),
                Path(judge.__file__),
                ML / "literal_probe.py",
                ML / "literal_mass.py",
                ML / "trial_voice.py",
                ML / "offline.py",
            )
        },
    )


def _label(value):
    require(
        type(value) is list
        and len(value) == 2
        and all(type(i) is int for i in value)
        and 0 <= value[0] <= 4
        and 0 <= value[1] <= 3
        and bool(value[0]) == bool(value[1]),
        "wn10_label",
    )
    return value


def _decode(ml, value, size):
    require(
        type(value) is ml.LiteralReading
        and type(value.samples) is int
        and value.samples == size,
        "wn10_reading",
    )
    return _label([value.label, value.band])


def _original(ml, slot, prob):
    token = sha(prob.tobytes())
    n = len(slot[3])
    want = baseline.masses(prob)
    got = ml._masses(prob)
    require(encode(want) == encode(got) and sha(prob.tobytes()) == token, "wn10_mass")
    vote = _decode(ml, ml._reading(n, got), n)
    for band, floor in enumerate((0.0001, 0.01, 0.1), 1):
        choice = judge._choice(want, floor)
        code = 0 if choice is None else judge._CLASSES.index(choice) + 1
        require(code == (vote[0] if vote[1] >= band else 0), "wn10_gate")
    return vote


def _report(identity, slots, refs, raw, i, rss):
    require(
        type(i) is int
        and i in (1, 2)
        and type(rss) is int
        and 0 < rss < 2**53
        and type(raw) is list
        and len(raw) == len(slots) == len(refs) == data.SIZE,
        "wn10_inputs",
    )
    proof = []
    cost = []
    changes = Counter()
    counts = Counter()
    for slot, a, row in zip(slots, refs, raw, strict=True):
        bank, pos, pin, clip = slot
        require(
            type(row) is list
            and len(row) == 3
            and encode(row[0]) == encode([bank, pos, pin, len(clip)]),
            "wn10_order",
        )
        choice = _label(row[1])
        elapsed = row[2]
        require(type(elapsed) is int and 0 < elapsed < 2**53, "wn10_cost")
        proof.append([row[0], _label(a), choice])
        cost.append(elapsed)
        for j in (1, 2, 3):
            left = a[0] if a[1] >= j else 0
            right = choice[0] if choice[1] >= j else 0
            counts[f"old_{j}"] += int(bool(left))
            counts[f"new_{j}"] += int(bool(right))
            changes[f"changed_{j}"] += int(left != right)
        counts[bank] += 1
    first = 0 if i == 1 else len(cost) - 1
    cold = cost.pop(first)
    perf = measure.percentiles([t / 1e6 for t in cost])
    return dict(
        schema="wn10-synthetic-parity-v1",
        identity=identity,
        replica=i,
        rows=raw,
        semantic_sha256=sha(encode(proof)),
        counts=dict(counts),
        differences=dict(changes),
        needs_analysis=bool(changes["changed_2"] or changes["changed_3"]),
        cold_ns=cold,
        warm_ms=perf,
        warm_max_ns=max(cost),
        warm_expired=sum(t >= LIMIT_NS for t in cost),
        rss_kib=rss,
        synthetic_only=True,
        production_authorized=False,
        physical_actions_measured=False,
        independent_validation=False,
    )


def _run(root, ml, slots, i):
    reader = ml.LiteralProbe(root / "assets" / "char")
    rows = [None] * len(slots)
    # Include model load in the first call. Time without stopping and report
    # missed 900 ms deadlines separately. An RPC must discard these outcomes.
    order = range(len(slots))
    for seen, k in enumerate(order if i == 1 else reversed(order), 1):
        bank, pos, pin, clip = slots[k]
        start = time.perf_counter_ns()
        read = reader.evaluate(clip, stop=lambda: False)
        elapsed = time.perf_counter_ns() - start
        require(data.prior.inputs.key(clip) == pin, "wn10_pcm")
        rows[k] = [[bank, pos, pin, len(clip)], _decode(ml, read, len(clip)), elapsed]
        if seen % 250 == 0:
            print("measured", seen, file=sys.stderr, flush=True)
    return rows


def _check_pair(records):
    a, b = records
    require(
        encode([a["replica"], b["replica"]]) == encode([1, 2])
        and encode(a["identity"]) == encode(b["identity"])
        and a["semantic_sha256"] == b["semantic_sha256"]
        and encode(a["counts"]) == encode(b["counts"])
        and len(a["rows"]) == len(b["rows"]) == data.SIZE
        and all(
            encode(left[:2]) == encode(right[:2])
            for left, right in zip(a["rows"], b["rows"], strict=True)
        )
        and encode(a["differences"]) == encode(b["differences"]),
        "wn10_diverged",
    )
    return a["semantic_sha256"]


def _measure(root, pin, i, seal=None):
    require(type(i) is int and i in (1, 2), "wn10_copy")
    git = exp.source()
    ml, runtime = _worker()
    provenance = _source()
    name = root / FILES[i - 1]
    identity = dict(
        checkout=git["git"],
        source=provenance,
        resources=runtime,
        pin=pin,
        prior=data.SIGNATURE,
    )
    slots, values = data.verified(root, pin, i)
    refs = [_original(ml, s, p) for s, p in zip(slots, values, strict=True)]
    if seal is None:
        require(not os.path.lexists(name), "wn10_occupied")
        raw = _run(root, ml, slots, i)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    else:
        saved = store.locked(name, data.prior.front.old.pin(seal))
        old = store.record(saved, "wn10_record")
        raw, rss = old["rows"], old["rss_kib"]
    report = _report(identity, slots, refs, raw, i, rss)
    require(git == exp.source() and provenance == _source(), "wn10_source_changed")
    data.prior.front.paths(root)
    body = encode(report)
    if seal is None:
        require(len(body) <= store.LIMIT, "wn10_limit")
        store.publish(name, body)
        require(store.locked(name, sha(body)) == body, "wn10_publication")
        return sha(body)
    require(saved == body == store.locked(name, seal), "wn10_reconstruction")
    return report


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--inputs", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--replica", type=int, choices=(1, 2))
    group.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    try:
        store.private(args.root, folder=True)
        if args.verify:
            records = [
                _measure(args.root, args.inputs, i, seal)
                for i, seal in enumerate(args.verify, 1)
            ]
            print(_check_pair(records))
        else:
            print(_measure(args.root, args.inputs, args.replica))
    except Exception:
        print("wn10_measure_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
