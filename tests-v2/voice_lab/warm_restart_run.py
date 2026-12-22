"""HF415. Offline trial with sealed synthetic inputs. No production path."""

from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import re
import sys

import continuity_run as prior
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import warm_restart_twins as twins

PLAN = "1a38bbc1a455db7cfb68b8e68b5f4fa090558362db3376df7272bc03bfacc796"
SOURCE = "53adc8d64795bc0f1bc1fadb69c8bad1a5ca0a95"
PINS = (
    "91c9807e1b833d1b78442258ebeb838552bb617b5ffff8ee27c693fcaa6706d1",
    "8b707669be005e44529006188d26935d8bc8b5c679bd2204ce52101715c77d18",
)
NORM = "451fe2f0648a04d48ec36e7821ebe0bd4aa0e8338e825fcb954c36475a39b472"
FILES = (
    "WARM_RESTART.md",
    "warm_restart_score.py",
    "warm_restart_twins.py",
    "warm_restart_run.py",
)


def _source():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(
            os.environ.get(k) == "1"
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        "hf415_cpu",
    )
    import warm_restart_score as score

    for module, name in (
        (score, FILES[1]),
        (twins, FILES[2]),
        (sys.modules[__name__], FILES[3]),
        (prior, "continuity_run.py"),
        (twins.c, "continuity_twins.py"),
        (twins.t, "quiet_tones.py"),
    ):
        require(Path(module.__file__) == exp.LAB / name, "hf415_module")
    sources = {}
    for name in FILES:
        p = exp.LAB / name
        require(p.resolve(strict=True) == p, "hf415_path")
        sources[name] = exp.digest(p)
    require(sources[FILES[0]] == PLAN, "hf415_plan")
    return sources


def baseline(root, cases, identity):
    folder = root / "hf402-first"
    store.private(folder, folder=True)
    old_meta = deepcopy(identity)
    old_meta["source"]["git"] = SOURCE
    result = None
    for direction, pin in zip(prior.ORDERS, PINS, strict=True):
        raw = store.locked(folder / (direction + ".json"), pin)
        old = store.record(raw, "hf415_hf402")
        doc = prior.document(cases, old_meta, direction, saved=old["rows"])
        require(
            encode(doc) == raw
            and doc["normalized_sha256"] == NORM
            and not doc["reports"]["veto"],
            "hf415_prior",
        )
        rows = doc["rows"] if direction == "forward" else doc["rows"][::-1]
        if result is None:
            result = rows
        else:
            require(encode(result) == encode(rows), "hf415_both")
    cells, _ = prior.twins.measure(cases, False, saved=result)
    return cells, result


@contextmanager
def bound(root, out):
    sources = _source()
    files = tuple(root / "hf402-first" / (d + ".json") for d in prior.ORDERS)
    dirs = (root, out, files[0].parent)
    before = {p: store.private(p, folder=True) for p in dirs}
    stamps = exp.stamps({p: p for p in files})
    cases, identity, state = prior._inputs(root)
    base, rows = baseline(root, cases, identity)
    meta = dict(input=identity, prior=list(PINS), runners=sources)

    def check():
        require(
            sources == _source()
            and all(
                os.path.samestat(store.private(p, folder=True), b)
                for p, b in before.items()
            )
            and exp.stamps({p: p for p in files}) == stamps
            and all(exp.digest(p) == pin for p, pin in zip(files, PINS, strict=True)),
            "hf415_changed",
        )
        prior._unchanged(root, identity, state)

    check()
    yield (meta, cases, base, rows), check
    check()


def document(context, direction, *, workers=None, saved=None):
    import warm_restart_score as score

    require(direction in prior.ORDERS, "hf415_direction")
    meta, cases, base, original = context
    reverse = direction == "reverse"
    cells, rows, counts = twins.traverse(
        cases, base, original, reverse, workers=workers, saved=saved
    )
    report = score.report(cells)
    require(
        report["n"] == 104
        and report["pairs"] == 52
        and set(report["arms"]) == set(counts),
        "hf415_counts",
    )
    for arm in counts:
        require(
            all(
                v["scored"] == 128 * (int(arm) - twins.c.COUNTS[h])
                for h, v in counts[arm].items()
            )
            and type(report["arms"][arm]["veto"]) is list,
            "hf415_silence",
        )
    return dict(
        schema="hf415-reset-v1",
        order=direction,
        identity=meta,
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        artificial=counts,
        report=report,
        normalized_sha256=sha(encode(rows[::-1] if reverse else rows)),
        rows=rows,
    )


def verify(context, direction, raw):
    old = store.record(raw, "hf415_record")
    require(type(old) is dict and "rows" in old, "hf415_receipt")
    doc = document(context, direction, saved=old["rows"])
    require(encode(doc) == raw, "hf415_verify")
    return doc


def run(root, series, direction, pins):
    require(
        type(series) is str
        and re.fullmatch("[a-z][a-z0-9]{0,22}", series)
        and all(type(p) is str and re.fullmatch("[a-f0-9]{64}", p) for p in pins)
        and (
            (direction is None and len(pins) == 2)
            or (direction in prior.ORDERS and len(pins) <= 1)
        ),
        "hf415_args",
    )
    folder = root / f"hf415-{series}"
    with bound(root, folder) as (context, check):

        def read(d, pin):
            return verify(context, d, store.locked(folder / (d + ".json"), pin))

        if direction is None:
            a, b = (read(d, p) for d, p in zip(prior.ORDERS, pins, strict=True))
            require(
                a["normalized_sha256"] == b["normalized_sha256"]
                and encode(a["rows"]) == encode(b["rows"][::-1])
                and all(encode(a[k]) == encode(b[k]) for k in ("report", "artificial")),
                "hf415_repeat",
            )
            return a["normalized_sha256"]
        if pins:
            read(direction, pins[0])
            return pins[0]
        path = folder / (direction + ".json")
        require(not os.path.lexists(path), "hf415_occupied")
        _, stream, heads, *_ = prior.q.t.q.qf.load_models(root / "assets")
        raw = encode(document(context, direction, workers=(stream, heads)))
        require(0 < len(raw) <= store.LIMIT, "hf415_limit")
        verify(context, direction, raw)
        check()
        store.publish(path, raw)
        require(store.locked(path) == raw, "hf415_publish")
        return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--series", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--order", choices=prior.ORDERS)
    mode.add_argument("--compare", nargs=2)
    p.add_argument("--verify", action="append")
    old = os.umask(0o077)
    try:
        opts = p.parse_args(argv)
        require(
            not (opts.compare and opts.verify)
            and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(
                os.environ.get(k) == "1"
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            ),
            "hf415_environment",
        )
        print(
            run(opts.root, opts.series, opts.order, opts.compare or opts.verify or [])
        )
        return 0
    except Exception:
        print("HF415 run failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())
