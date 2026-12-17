"""WN9-E. Frozen Spanish posteriors of the WN8 synthetic transfer windows."""

import math
import os
from pathlib import Path
import re
import resource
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
import wake_encoder_votes as votes

front = inputs.front
PLAN = "1d1581fa85d7c6146f61c1bc7b8df7455e5561b6d6a4473c04d3a054c8d096c5"
AGENDA = "c95780db5958fd7a3b5ef4c46d9e4246c7d09578a5db4cdbc332dd485a7553a0"
SIZE = 2567
STEP = 64
INDEX = "index.json"


def source():
    require(
        exp.digest(exp.LAB / "WAKE_LITERAL_TRANSFER.md") == PLAN
        and inputs.COUNTS["transfer"] == SIZE
        and front.WIDTH == 41
        and votes.inputs is inputs,
        "wn9_plan",
    )
    return dict(
        transfer=PLAN,
        inputs=inputs.source(),
        checks=exp.digest(Path(votes.__file__)),
        extractor=exp.digest(Path(__file__)),
    )


def _start(root):
    store.private(root, folder=True)
    before = source()
    session, runtime = front.engine(root)
    bank = inputs.population(root, "transfer")
    require(sha(encode(bank.inventory())) == AGENDA, "wn9_inventory")
    votes._population(bank)
    return session, runtime, before, bank


def _end(root, before, bank):
    require(sha(encode(bank.inventory())) == AGENDA, "wn9_changed")
    inputs.unchanged(root)
    front.paths(root)
    require(source() == before, "wn9_changed")


def _folder(root, i):
    require(type(i) is int and i in (1, 2), "wn9_replica")
    return root / f"wn9-ctc{i}"


def _blocks(slots, values):
    """One canonical byte order, regardless of inference order."""
    require(len(values) == len(slots) == SIZE, "wn9_count")
    parts = {}
    records = []
    for start in range(0, SIZE, STEP):
        data = bytearray()
        rows = []
        name = f"block-{start:04}.f32le"
        for (part, index, pin, clip), x in zip(
            slots[start : start + STEP], values[start : start + STEP], strict=True
        ):
            require(inputs.key(clip) == pin, "wn9_window")
            steps = front.char.steps(len(clip))
            front._prob(x, steps)
            raw = x.tobytes()
            data.extend(raw)
            rows.append([part, index, pin, steps, sha(raw)])
        parts[name] = bytes(data)
        require(len(data) <= store.LIMIT, "wn9_size")
        records.append([name, sha(parts[name]), rows])
    return parts, records


def _report(git, runner, env, i, records, performance, rss):
    require(
        type(git) is str
        and re.fullmatch("[0-9a-f]{40}", git)
        and type(i) is int
        and i in (1, 2),
        "wn9_producer",
    )
    require(
        type(rss) is int
        and 0 < rss < 2**53
        and type(performance) is dict
        and performance.keys() == {"n", "p50", "p95", "p99"}
        and type(performance["n"]) is int
        and performance["n"] == SIZE,
        "wn9_cost",
    )
    q = [performance[k] for k in ("p50", "p95", "p99")]
    require(
        all(type(v) in (int, float) and 0 <= v <= 2**53 and math.isfinite(v) for v in q)
        and q == sorted(q),
        "wn9_cost",
    )
    return encode(
        dict(
            schema="nexa-synthetic-wn9-ctc-v1",
            producer=git,
            source=runner,
            replica=i,
            runtime=env,
            threads=2,
            assets=front.PINS,
            agenda=AGENDA,
            frames=records,
            semantic_sha256=sha(encode(records)),
            columns=41,
            performance=performance,
            rss_kib=rss,
            synthetic_only=True,
            independent_validation=False,
            production_authorized=False,
        )
    )


def _inspect(folder, pin, slots, identity):
    store.private(folder, folder=True)
    raw = store.locked(folder / INDEX, front.old.pin(pin))
    row = store.record(raw, "wn9_record")
    require(
        raw == _report(*identity, row["frames"], row["performance"], row["rss_kib"]),
        "wn9_proof",
    )
    values = []
    require(len(slots) == SIZE, "wn9_count")
    for start in range(0, SIZE, STEP):
        data = store.locked(folder / f"block-{start:04}.f32le")
        offset = 0
        for _, _, _, clip in slots[start : start + STEP]:
            steps = front.char.steps(len(clip))
            size = steps * 41 * 4
            require(offset + size <= len(data), "wn9_short")
            values.append(
                np.frombuffer(
                    data, dtype="<f4", count=steps * 41, offset=offset
                ).reshape(steps, 41)
            )
            offset += size
        require(offset == len(data), "wn9_extra")
    files, actual = _blocks(slots, values)
    require(
        {p.name for p in folder.iterdir()} == {INDEX, *files}
        and encode(actual) == encode(row["frames"])
        and store.locked(folder / INDEX, pin) == raw,
        "wn9_link",
    )
    return row["semantic_sha256"], values


def verified(root, pins, producer, *, replica=1):
    _folder(root, replica)
    fixed = inputs.journey.wn6.fit.pins(pins)
    _, runtime, runner, bank = _start(root)
    results = []
    for i, pin in enumerate(fixed, 1):
        results.append(
            _inspect(_folder(root, i), pin, bank.slots, (producer, runner, runtime, i))
        )
    (a, x), (b, y) = results
    require(
        a == b and all(p.tobytes() == q.tobytes() for p, q in zip(x, y, strict=True)),
        "wn9_diverged",
    )
    _end(root, runner, bank)
    for i, pin in enumerate(fixed, 1):
        store.locked(_folder(root, i) / INDEX, pin)
    return bank, results[replica - 1][1], a


def _infer(session, slots, i):
    require(type(i) is int and i in (1, 2) and len(slots) == SIZE, "wn9_count")
    values = [None] * SIZE
    times = []
    for n, k in enumerate(range(SIZE) if i == 1 else reversed(range(SIZE)), 1):
        _, _, pin, clip = slots[k]
        require(inputs.key(clip) == pin, "wn9_window")
        t = time.perf_counter_ns()
        values[k] = front.posterior(session, clip)
        times.append((time.perf_counter_ns() - t) / 1e6)
        if n % 500 == 0:
            print("encoded", n, file=sys.stderr, flush=True)
    return values, measure.percentiles(times)


def run(root, i):
    folder = _folder(root, i)
    require(not os.path.lexists(folder), "wn9_occupied")
    git = exp.source()
    session, runtime, runner, bank = _start(root)
    values, cost = _infer(session, bank.slots, i)
    files, records = _blocks(bank.slots, values)
    _end(root, runner, bank)
    require(git == exp.source(), "wn9_changed")
    identity = (git["git"], runner, runtime, i)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        rss = (rss + 1023) // 1024
    raw = _report(*identity, records, cost, rss)
    pin = sha(raw)
    with store.pending(root, folder) as scratch:
        for name, body in {**files, INDEX: raw}.items():
            store.publish(scratch / name, body)
        _inspect(scratch, pin, bank.slots, identity)
    _inspect(folder, pin, bank.slots, identity)
    return pin


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--replica", choices=(1, 2), type=int)
    m.add_argument("--verify", nargs=2)
    p.add_argument("--producer")
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        require((args.verify is None) == (args.producer is None), "wn9_mode")
        if args.verify is None:
            print(run(args.root, args.replica))
        else:
            print(verified(args.root, args.verify, args.producer)[2])
    except KeyboardInterrupt:
        print("wn9_interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        codes = {
            "wn9_" + k
            for k in "inventory replica cost changed window short extra proof link producer count record occupied diverged mode plan size".split()
        }
        print(
            str(exc)
            if type(exc) is exp.Invalid and str(exc) in codes
            else "wn9_failed",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
