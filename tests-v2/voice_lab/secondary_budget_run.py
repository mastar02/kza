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
_PRIOR_COUNTS = (*budget._DENOMINATORS, *budget._RECORDED, *budget._BOTH)
_GROUP_FIELDS = (*budget._DENOMINATORS, "stages", "vs_parakeet", "wait_ms")
_MEASURED = ("timely", "missing_start", "missing_end", "late")
_MASKS = (
    *((k, k) for k in budget._BOTH),
    ("contact", "available_contact"),
    ("exposure", "available_exposure"),
    ("timely_hit", "hit"),
    ("timely_complete", "complete"),
)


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


def _counts(row, fields):
    return type(row) is dict and all(
        type(row.get(k)) is int and row[k] >= 0 for k in fields
    )


def _panel(row, fields):
    return budget.wk._mapping(row, fields) and _counts(row, fields)


def _veto(value):
    return type(value) is dict and all(
        type(k) is str and type(v) is int and v > 0 for k, v in value.items()
    )


def _nested(s):
    # Admission here requires both passes. A plan additionally requires
    # an action, whereas a timely hit can also be a query.
    return (
        s["both_exact"] <= min(s["primary_exact"], s["witness_exact"], s["words_agree"])
        and s["exact_read"] <= min(s["both_exact"], s["reads_used"])
        and s["exact_gate"] <= min(s["exact_read"], s["gate_passed"])
        and s["exact_admitted"] <= min(s["exact_gate"], s["admitted"])
        and s["exact_plan"] <= min(s["exact_admitted"], s["plan_confirmed"])
        and s["exact_plan_played"] <= min(s["exact_plan"], s["playback_complete"])
        and s["exact_timely_hit"] <= min(s["both_exact"], s["timely_hit"])
        and s["exact_timely_complete"]
        <= min(s["exact_timely_hit"], s["timely_complete"])
    )


def _delta(values, changes, reference, n, same):
    require(
        budget.wk._mapping(changes, values)
        and all(_panel(d, ("gained", "lost")) for d in changes.values()),
        "wk414_fields",
    )
    for k, v in values.items():
        gain, loss = changes[k]["gained"], changes[k]["lost"]
        require(
            gain <= v <= n
            and loss <= n - v
            and (not same or gain == loss == 0)
            and (k.startswith("common_") or v - gain + loss == reference[k]),
            "wk414_reconcile",
        )


def _common(d, base):
    # Both sides of _waiting are restricted to this pair's intersection.
    # The Parakeet self-comparison instead covers its entire available set.
    changes = d["vs_parakeet"]
    common = d["common_available"]
    added, removed = changes["available"]["gained"], changes["available"]["lost"]
    require(
        common == d["available"] - added == base["available"] - removed
        and changes["common_available"] == {"gained": 0, "lost": 0},
        "wk414_common",
    )
    prior = {}
    for k in ("hit", "complete"):
        field = "common_" + k
        gain, loss = changes[field]["gained"], changes[field]["lost"]
        prior[k] = d[field] - gain + loss
        # Any success on both sides was necessarily inside common support.
        require(
            d[field] - gain == d[k] - changes[k]["gained"]
            and d[field] + loss <= common
            and 0 <= d[k] - d[field] <= added
            and 0 <= base[k] - prior[k] <= removed,
            "wk414_common",
        )
    # A complete reply requires a hit on that same side of the partition,
    # including positions where only one of the witnesses was available.
    require(
        prior["complete"] <= prior["hit"]
        and d["complete"] - d["common_complete"] <= d["hit"] - d["common_hit"]
        and base["complete"] - prior["complete"] <= base["hit"] - prior["hit"],
        "wk414_common",
    )


def _waits(row, base, same):
    n, stages = row["measured"], row["stages"]
    prior = None
    for wait, d in row["wait_ms"].items():
        require(
            budget.wk._mapping(d, (*budget._WAIT, "vs_parakeet"))
            and _counts(d, budget._WAIT),
            "wk414_fields",
        )
        available = d["available"]
        require(
            available + d["missing"] + d["timeout"] == n
            and d["complete"] <= d["hit"] <= d["opened_available"] <= available
            and row["timely"] + available - n <= d["opened_available"] <= row["timely"]
            and d["common_complete"] <= d["complete"] <= stages["timely_complete"]
            and d["common_complete"]
            <= d["common_hit"]
            <= d["hit"]
            <= stages["timely_hit"]
            and d["common_hit"] <= d["common_available"] <= available
            and all(d[k] == stages[k] for k in ("contact", "exposure"))
            and all(
                max(0, stages[k] + available - n) <= d[key] <= min(available, stages[k])
                for k, key in _MASKS
            )
            and (wait != "1800" or available == 0),
            "wk414_clock",
        )
        reference = base["wait_ms"][wait]
        _delta({k: d[k] for k in budget._WAIT}, d["vs_parakeet"], reference, n, same)
        _common(d, reference)
        if prior is not None:
            require(
                d["missing"] == prior["missing"]
                and all(d[k] <= prior[k] for k in budget._WAIT if k != "timeout"),
                "wk414_monotone",
            )
        prior = d


def _checks(old_report, results):
    require(
        budget.wk._mapping(results, ("arms",))
        and budget.wk._mapping(results["arms"], old.ARMS)
        and tuple(results["arms"]) == old.ARMS
        and type(old_report) is dict
        and budget.wk._mapping(old_report.get("arms"), old.ARMS),
        "wk414_population",
    )
    for arm, cell in results["arms"].items():
        ref = old_report["arms"][arm]
        require(
            budget.wk._mapping(cell, ("groups", "veto"))
            and budget.wk._mapping(ref, ("groups", "veto"))
            and type(ref["groups"]) is dict
            and _veto(ref["veto"])
            and _veto(cell["veto"])
            and budget.wk._mapping(cell["groups"], budget.GROUPS),
            "wk414_fields",
        )
        require(
            ref["veto"] == cell["veto"] and tuple(cell["groups"]) == budget.GROUPS,
            "wk414_preserve",
        )
        baseline = arm.split("-")[0] + "-parakeet"
        base = results["arms"][baseline]
        for name, row in cell["groups"].items():
            prev = ref["groups"].get(name)
            require(
                budget.wk._mapping(row, _GROUP_FIELDS)
                and _counts(row, budget._DENOMINATORS)
                and _counts(prev, _PRIOR_COUNTS)
                and _panel(row["stages"], budget._STAGES)
                and type(row["wait_ms"]) is dict,
                "wk414_fields",
            )
            n, stages = row["measured"], row["stages"]
            require(
                all(row[k] == prev[k] for k in budget._DENOMINATORS)
                and row["closed"] == n + row["cancelled"] <= row["n"]
                and n == sum(row[k] for k in _MEASURED)
                and all(stages[k] == prev[k] for k in budget._RECORDED)
                and stages["admitted_any"] == prev["admitted"]
                and all(stages[k] <= prev[k] for k in budget._BOTH)
                and _nested(stages)
                and all(type(k) is str for k in row["wait_ms"])
                and list(row["wait_ms"]) == list(map(str, WAITS)),
                "wk414_counts",
            )
            base_group = base["groups"][name]
            _delta(stages, row["vs_parakeet"], base_group["stages"], n, arm == baseline)
            _waits(row, base_group, arm == baseline)


def _cancelled(entries, evidence, original):
    # Count actual closures outside the 117 measured rows, even if a
    # cancelled control shares its audio digest with a measured position.
    cancelled = [e for e in entries if e["outcome"] == "cancelled"]
    count = len(cancelled)
    keys = {e["key"] for e in cancelled}
    closed = [e["key"] for e in entries if e["clip"] is not None]
    require(
        count == len(keys) == 14
        and all(
            e["origin"] == "unpublished"
            and e["cohort"] == "control"
            and e["clip"] is not None
            for e in cancelled
        )
        and keys.isdisjoint(evidence)
        and len(closed) == count + len(evidence)
        and set(closed) == keys | evidence.keys()
        and type(original.get("cancelled_without_witness")) is int
        and original["cancelled_without_witness"] == count,
        "wk414_cancelled",
    )
    for cell in original["arms"].values():
        g = cell["groups"]
        c = g["cancelled"]
        require(
            _counts(c, ("n", "closed", "cancelled", "measured"))
            and _counts(g["all"], ("cancelled",))
            and _counts(g["controls"], ("cancelled",))
            and c["n"]
            == c["closed"]
            == c["cancelled"]
            == g["all"]["cancelled"]
            == g["controls"]["cancelled"]
            == count
            and c["measured"] == 0,
            "wk414_cancelled",
        )
    return count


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
            cancelled_without_witness=_cancelled(entries, evidence, original),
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
