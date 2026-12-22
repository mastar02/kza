"""CP225. Verify eight same-clip CP223 runs before comparing costs on CPU.

No ASR invocation. The scorer is a descendant of the measurement checkout.
Reconstruct the producer identity only when all producer files still match.
Inputs in CLI order: cpu, mixed, base, wla2; forward then reverse per mode.
"""

from itertools import product
import os
from pathlib import Path
import sys

import experiment as exp
from experiment import require
import feature_budget as budget
import feature_cost
from hybrid_run import encode, sha

PRODUCER = "21cba3b94b12298f68ebf5309ecb959bfb299d02"
RUNS = tuple(product(("cpu", "mixed", "base", "wla2"), ("forward", "reverse")))
OUT = "cp225-contrast"
store = budget.ct.store
sealed = budget.bank.replay.ft97._sealed


def _environment(root):
    state, info = budget._scope(root)
    here = Path(__file__).resolve(strict=True).parent
    runner = here.parents[1]
    git = budget.edge.fixture.git
    files = {p.name: p for p in (Path(__file__), Path(feature_cost.__file__))}
    require(
        len(files) == 2
        and all(
            p.resolve(strict=True) == p and p.parent == here for p in files.values()
        )
        and feature_cost.budget is budget
        and git(runner, "merge-base", PRODUCER, "HEAD") == PRODUCER,
        "cp225_runner",
    )
    # _scope requires a clean checkout with this top-level directory.
    # Also bind the exact inventory of producer modules before reconciling
    # the on-disk SHA values with each receipt. The scorer is separate.
    paths = sorted(f"tests-v2/voice_lab/{k}" for k in info["modules"])
    require(
        len(paths) == 15
        and sorted(git(runner, "ls-files", "--", *paths).splitlines()) == paths
        and not git(runner, "diff", "--name-only", PRODUCER, "HEAD", "--", *paths),
        "cp225_parent",
    )
    evidence = dict(
        runner=info["runner"], modules={k: exp.digest(p) for k, p in files.items()}
    )
    return (state, exp.stamps(files)), dict(info, runner=PRODUCER), evidence


def _collect(root, pins):
    return {
        k: sealed(root / budget._TARGET.format(*k), pin)
        for k, pin in zip(RUNS, pins, strict=True)
    }


def _read(raw, mode, order, source, grid, pcm, prior):
    d = store.record(raw, "cp225_receipt")
    require(
        type(d) is dict
        and {"payload", "result", "source", "inventory"} <= d.keys()
        and encode(d["source"]) == encode(source)
        and encode(d["inventory"]) == encode(grid)
        and encode(d) == raw,
        "cp225_origin",
    )
    # Reconstruct even the deltas whose reference rows do not occur in
    # CP223. feature_cost checks the full schema and exact cell labels.
    calculated = budget._score(d["payload"], pcm, mode, order, prior)
    require(encode(d["result"]) == encode(calculated), "cp225_result")
    return d


def _report(root, pins):
    snapshot, source, scorer = _environment(root)
    raw = _collect(root, pins)
    groups, all_pcm, grid = budget.bank.inventory(root)
    pcm = budget.cap._eligible(groups, all_pcm, grid)

    def references():
        return {
            o: budget._reference(root, pcm, grid, source, o) for o in budget.cap.ORDERS
        }

    refs = references()
    receipts = {
        (m, o): _read(data, m, o, source, grid, pcm, refs[o][1])
        for (m, o), (_, data) in raw.items()
    }
    results = feature_cost.report(pcm, receipts)
    require(
        raw == _collect(root, pins)
        and refs == references()
        and encode(grid) == encode(budget.bank.fingerprint(groups, all_pcm))
        and _environment(root) == (snapshot, source, scorer),
        "cp225_changed",
    )
    return encode(
        dict(
            schema="nexa-synthetic-cp225-v1",
            scorer=scorer,
            source=source,
            runs={"-".join(k): p for k, p in zip(RUNS, pins, strict=True)},
            references=budget.REFERENCE,
            results=results,
        )
    )


def run(root, pins, verify=None):
    store.private(root, folder=True)
    require(type(pins) in (list, tuple) and len(pins) == len(RUNS), "cp225_runs")
    pins = tuple(pins)
    for pin in pins:
        budget.ct.bank._pin(pin)
    require(len(set(pins)) == len(RUNS), "cp225_unique")
    budget.reader._cpu(budget.cap.COMPUTE)
    require(
        all(
            os.environ.get(k) == "1"
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        "cp225_cpu",
    )
    out = root / OUT
    if verify is None:
        require(not os.path.lexists(out), "cp225_exists")
    else:
        budget.ct.bank._pin(verify)
        old = sealed(out, verify)
    raw = _report(root, pins)
    pin = sha(raw)
    if verify is None:
        store.store_new(root, out, {budget.bank.replay.SUMMARY: raw})
        require(sealed(out, pin)[1] == raw, "cp225_written")
    else:
        require(
            pin == verify and old == sealed(out, verify) and old[1] == raw,
            "cp225_replay",
        )
    return pin


def main(argv=None):
    p = exp.Parser(allow_abbrev=False, description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pins", nargs=len(RUNS))
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        require(not args.verify or len(args.verify) == 1, "cp225_options")
        result = run(args.root, args.pins, args.verify[0] if args.verify else None)
    except (
        exp.Invalid,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RecursionError,
        OverflowError,
    ):
        print("cp225_invalid", file=sys.stderr)
        return 1
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
