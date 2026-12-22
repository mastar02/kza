"""WK414. Read only authenticated synthetic secondary receipts and count deadlines."""

import os
from pathlib import Path
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import secondary_budget as budget
import secondary_confirm as old

HISTORY = "216b98bfb241504b71a86017bafc8231ccda027b"
PIN = "fee7ee83b348b2523be9ff761bd2549742327fb3e4e38e7db51fda9b4c5cce86"
PLAN = "62d3c7402536145d0300acb774732564be59cf8b7d53d190a9b688f9ea4ae88c"
FILES = (
    "SECONDARY_BUDGET.md",
    "secondary_budget.py",
    "test_secondary_budget.py",
    "secondary_budget_run.py",
    "test_secondary_budget_run.py",
)
FOLDER = "wk414-secondary"
REPORT = "report.json"
WAITS = (0, 100, 300, 800, 1500, 1800)


def _source():
    info = old.earlier._source()
    driver = info["driver"]
    git = old.old.SOURCE.fj.git
    paths = {name: exp.LAB / name for name in FILES}
    changes = git(
        exp.ROOT, "diff", "--no-renames", "--name-status", HISTORY, driver
    ).splitlines()
    require(
        git(exp.ROOT, "merge-base", HISTORY, driver) == HISTORY
        and len(changes) == len(FILES)
        and set(changes) == {"A\ttests-v2/voice_lab/" + name for name in FILES}
        and Path(budget.__file__) == paths[FILES[1]]
        and Path(__file__) == paths[FILES[3]]
        and all(p.resolve(strict=True) == p for p in paths.values())
        and exp.digest(paths[FILES[0]]) == PLAN
        and budget.ARMS == old.ARMS
        and budget.WAITS_MS == WAITS
        and budget.original is old.census,
        "wk414_source",
    )
    return dict(
        driver=driver,
        parent=HISTORY,
        receipt=PIN,
        plan=PLAN,
        modules={k: exp.digest(p) for k, p in paths.items()},
    )


def _origin(index):
    doc = store.record(index, "wk414_history")
    src = doc["source"]
    files = {}
    for module in (old, old.wire, old.census, old.second):
        p = Path(module.__file__)
        require(p.parent == exp.LAB and p.resolve(strict=True) == p, "wk414_module")
        files[p.stem] = exp.digest(p)
    require(
        sha(index) == PIN
        and encode(doc) == index
        and doc["order"] == list(old.FILES)
        and doc["target"] == old.earlier._identity(81)
        and src["driver"] == HISTORY
        and src["plan"] == old.PLAN
        and src["parent"] == old.BASE
        and src["modules"] == files
        and src["prior_code"] == old.earlier._source()["modules"],
        "wk414_origin",
    )
    return src


def _integer_map(value):
    return (
        type(value) is int
        and value >= 0
        or (
            type(value) is dict
            and all(type(k) is str and _integer_map(v) for k, v in value.items())
        )
    )


def _checks(old_report, results):
    require(
        _integer_map(results)
        and results.keys() == {"arms"}
        and list(results["arms"]) == list(old.ARMS),
        "wk414_population",
    )
    for arm, cell in results["arms"].items():
        ref = old_report["arms"][arm]
        require(
            encode(ref["veto"]) == encode(cell["veto"])
            and list(cell["groups"]) == list(budget.GROUPS),
            "wk414_preserve",
        )
        base = results["arms"][arm.split("-")[0] + "-parakeet"]
        for name, row in cell["groups"].items():
            prev = ref["groups"][name]
            n = row["measured"]
            require(
                all(row[k] == prev[k] for k in budget._DENOMINATORS)
                and row["closed"] == n + row["cancelled"] <= row["n"]
                and row["stages"]["timely_hit"] == prev["timely_hit"]
                and row["stages"]["timely_complete"] == prev["timely_complete"]
                and list(row["wait_ms"]) == list(map(str, WAITS)),
                "wk414_counts",
            )
            base_group = base["groups"][name]
            _delta(row["stages"], row["vs_parakeet"], base_group["stages"], n)
            prior = None
            for wait, d in row["wait_ms"].items():
                require(
                    d["available"] + d["missing"] + d["timeout"] == n
                    and d["complete"]
                    <= d["hit"]
                    <= d["opened_available"]
                    <= d["available"]
                    and d["common_complete"]
                    <= d["common_hit"]
                    <= d["hit"]
                    <= prev["timely_hit"]
                    and d["common_hit"] <= d["common_available"] <= d["available"]
                    and all(
                        d["available_" + k] <= d[k] == row["stages"][k]
                        for k in ("contact", "exposure")
                    )
                    and (wait != "1800" or d["available"] == 0),
                    "wk414_clock",
                )
                _delta(
                    {k: v for k, v in d.items() if k != "vs_parakeet"},
                    d["vs_parakeet"],
                    base_group["wait_ms"][wait],
                    n,
                )
                if prior is not None:
                    require(
                        d["missing"] == prior["missing"]
                        and all(
                            d[k] <= prior[k]
                            for k in d
                            if k not in ("timeout", "vs_parakeet")
                        ),
                        "wk414_monotone",
                    )
                prior = d


def _delta(values, changes, reference, n):
    require(values.keys() == changes.keys(), "wk414_fields")
    for k, v in values.items():
        gain, loss = changes[k]["gained"], changes[k]["lost"]
        require(
            0 <= gain <= v <= n and loss <= n - v and v - gain + loss == reference[k],
            "wk414_reconcile",
        )


def _rebuild(root, source, cache):
    origin = _origin(cache[old.INDEX])
    grid, evidence, context = old._load(root, origin)
    # Calling with target=None and a complete cache cannot reach the mock
    # executor. This rebuilds the original report and all 18 input bindings.
    require(
        cache == old._build(root, origin, grid, evidence, context, None, cache),
        "wk414_receipts",
    )
    original = store.record(cache[old.REPORT], "wk414_report")
    files = {k: cache[k] for k in old.FILES}
    _, _, scores, _ = old.wire.evaluate(*grid, evidence, None, stored=files)
    cases, entries, _, reads = grid
    result = budget.report(cases, entries, reads, evidence, scores)
    _checks(original, result)
    require(sha(encode(list(evidence.items()))) == context["evidence"], "wk414_mutated")
    return encode(
        dict(
            schema="nexa-wk414-budget-v1",
            source=source,
            **old.STATUS,
            strict_limit=True,
            wait_ms=list(WAITS),
            conditional_on_no_preemption=True,
            cancelled_without_witness=14,
            prior_baseline=old.BASELINE,
            prior_primary=old.PRIMARY,
            **result,
        )
    )


def run(root, *, verify=None):
    require(verify is None or old.earlier.saved.provenance.digest(verify), "wk414_pin")
    before = store.private(root, folder=True)
    parent = root / old.FOLDER
    out = root / FOLDER
    snapshot = old.earlier.src.files._snapshot
    if verify is None:
        require(not os.path.lexists(out), "wk414_new")
    else:
        prior = snapshot(out)
        require(list(out.iterdir()) == [out / REPORT], "wk414_files")
        cached = store.locked(out / REPORT, verify)
    start = snapshot(parent), old._snapshot(root)
    source = _source()
    cache = old._stored(parent, PIN)
    raw = _rebuild(root, source, cache)
    require(
        0 < len(raw) <= store.LIMIT
        and source == _source()
        and start == (snapshot(parent), old._snapshot(root))
        and cache == old._stored(parent, PIN)
        and os.path.samestat(before, store.private(root, folder=True)),
        "wk414_changed",
    )
    if verify is None:
        store.store_new(root, out, {REPORT: raw})
    else:
        require(prior == snapshot(out) and raw == cached, "wk414_replay")
    require(
        store.locked(out / REPORT) == raw and list(out.iterdir()) == [out / REPORT],
        "wk414_result",
    )
    return sha(raw)


class Parser(exp.Parser):
    def error(self, message):
        raise exp.Invalid("wk414_arguments")


def main(argv=None):
    p = Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="append")
    previous = os.umask(0o077)
    try:
        args = p.parse_args(argv)
        [pin] = args.verify or [None]
        print(run(args.root, verify=pin))
        return 0
    except (Exception, KeyboardInterrupt):
        print("WK414 measurement failed", file=sys.stderr)
        return 2
    finally:
        os.umask(previous)


if __name__ == "__main__":
    raise SystemExit(main())
