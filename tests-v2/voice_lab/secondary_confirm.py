"""WK366. Isolated FT63 replay of additional P12 publications under secondary admission.

The historical hit is a comparison, never an input to admission. Each mock
house receives its own synthetic FJ1 state. Verify with no binary, model or
action dispatcher. No raw case field is copied into the public counters.
"""

import os
from pathlib import Path
import sys

import delivery_lost_run as earlier
import delivery_lost_switch as old
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import secondary_evidence as second
import secondary_outcomes as census
import secondary_wire as wire

BASE = "2a8b647c45b5a1490227827594fc93f8468d59bc"
PLAN = "e68e3ed2338899fb44c420709d8c202fc8d1d53f926c8abc8a606dc3bebc734d"
PRIOR = "802a2711c26b4b599346bb8ead52974509d70b5dca5e9d8cfcfcba662297720f"
HOUSE = "d4c7aa06c14f9e0f7398fec229053bfee294ad35a58844c22d0eaaa73ec51af9"
PRIMARY = "wla1-cohere"
BASELINE = "base-parakeet"
ORDERS = ("forward", "reverse")
SIDES = ("parakeet", "cohere", "nano")
ARMS = tuple(p + "-" + q for p in ("base", "wla1", "wla2") for q in SIDES)
FILES = tuple(f"{o}-{arm}.jsonl" for o in ORDERS for arm in ARMS)
FOLDER = "wk366-secondary"
INDEX = "index.json"
REPORT = "summary.json"
STATUS = dict(
    **earlier.STATUS,
    conditional_on_publication=True,
    frozen_witness=True,
    measured_wall_clock=False,
    house_version=81,
    simulated_wake_kind=5,
    policy="PJ87",
    witness_limit_ms=1800,
    delay_after_capture_ms=240,
    trigger_offset_ms=2000,
)
SIZES = dict(
    all=(1204, 131, 117),
    controls=(982, 74, 60),
    references=(80, 25, 25),
    variants=(142, 32, 32),
    f02=(6, 2, 2),
    f02_variants=(22, 4, 4),
)


def _source():
    head = earlier._source()
    git = old.SOURCE.fj.git
    paths = {"tests-v2/voice_lab/SECONDARY_CONFIRM.md"}
    signatures = {}
    for unit, name in (
        (second, "secondary_evidence"),
        (wire, "secondary_wire"),
        (census, "secondary_outcomes"),
        (sys.modules[__name__], "secondary_confirm"),
    ):
        p = exp.LAB / (name + ".py")
        require(Path(unit.__file__) == p == p.resolve(strict=True), "wk366_module")
        signatures[name] = exp.digest(p)
        paths.update(f"tests-v2/voice_lab/{prefix}{p.name}" for prefix in ("", "test_"))
    current = head["driver"]
    changes = git(
        exp.ROOT, "diff", "--no-renames", "--name-status", BASE, current
    ).splitlines()
    require(
        earlier.src is old.SOURCE
        and git(exp.ROOT, "merge-base", BASE, current) == BASE
        and len(changes) == len(paths)
        and set(changes) == {"A\t" + k for k in paths}
        and exp.digest(exp.LAB / "SECONDARY_CONFIRM.md") == PLAN
        and old.PRIMARY == PRIMARY + "-exact"
        and old.pair.POLICY["81"] == "PJ87"
        and earlier._identity(81)["binary"] == HOUSE
        and wire.ORDERS == ORDERS
        and wire.ARMS == ARMS
        and wire.RECEIPTS == FILES,
        "wk366_driver",
    )
    return dict(
        driver=current,
        parent=BASE,
        plan=PLAN,
        modules=signatures,
        prior_code=head["modules"],
    )


def _snapshot(root):
    return old._snapshot(root), earlier.src.files._snapshot(root / old.OUTPUT)


def _compare(root, origin, grid, vetoes, evidence):
    raw = old._locked(root / old.OUTPUT, PRIOR)
    past = store.record(raw, "wk366_prior")
    require(
        type(past) is dict
        and past.get("schema") == "nexa-wk352-switch-v1"
        and raw == encode(past)
        and past["version"] == 81
        and past["policy"] == "PJ87"
        and past["inputs"] == old.INPUTS
        and past["source"]["driver"] == BASE
        and past["source"]["wk334"] == origin["prior_code"]
        and past["primary"] == old.PRIMARY
        and encode(past["original_vetoes"]) == encode(vetoes)
        and encode({k: past[k] for k in old.STATUS}) == encode(old.STATUS),
        "wk366_policy",
    )
    # Recover both the actual FT63 rows and PJ87's release-specific scoring.
    # Check the old exact-word screen against the SAME Cohere texts and keys.
    receipt = old.pair._stored(root / old.pair.DIRECTORY, old.REPLIES)
    doc = store.record(receipt[old.pair.INDEX], "wk366_345")
    source = doc["source"]
    require(
        source["driver"] == old.SCORER
        and source["original"]["driver"] == old.pair.DRIVER
        and source["original"]["modules"] == origin["prior_code"]
        and doc["policy"] == old.pair.POLICY
        and doc["original"]["81"]
        == dict(index=old.SIMULATION, target=earlier._identity(81)),
        "wk366_release",
    )
    batches, _, cache = old.pair._recover(root, 81, source, grid, vetoes)
    require(batches == doc["batches"], "wk366_scripts")
    scores, _ = old.pair.wire.verify(*grid, cache, 81)
    cases, entries, _, reads = grid
    history = {
        k: {"cohere": v["witnesses"]["cohere"]["text"]} for k, v in evidence.items()
    }
    screen = old._mask(entries, history, reads, "wla1", "cohere", "exact")
    require(
        encode(old.effects.report(cases, entries, scores, screen))
        == encode(past["results"][old.PRIMARY]),
        "wk366_baseline",
    )
    return old.INPUTS


def _load(root, source):
    grid, vetoes = earlier.src.load(root)
    _, entries, pcm, _ = grid
    evidence = second.load(root, entries, pcm)
    require(
        list(evidence) == [e["key"] for e in entries if e["origin"] == "new"]
        and len(evidence) == 117,
        "wk366_population",
    )
    context = dict(
        prior=PRIOR,
        inputs=_compare(root, source, grid, vetoes, evidence),
        evidence=sha(encode(list(evidence.items()))),
        original_vetoes=vetoes,
    )
    return grid, evidence, context


def _cost(evidence):
    result = {}
    for reader in SIDES:
        wall = [v["witnesses"][reader]["latency_ms"] for v in evidence.values()]
        require(
            len(wall) == 117
            and all(type(x) in (int, float) and 0 <= x < 1e12 for x in wall),
            "wk366_times",
        )
        wall.sort()
        result[reader] = dict(
            n=len(wall),
            over_1800=sum(x > 1800 for x in wall),
            **{f"p{q}_ms": wall[(q * len(wall) + 99) // 100 - 1] for q in (50, 95, 99)},
        )
    return result


def _counts(report):
    require(
        type(report) is dict
        and report.keys() == {"primary", "baseline", "arms"}
        and report["primary"] == PRIMARY
        and report["baseline"] == BASELINE
        and list(report["arms"]) == list(ARMS),
        "wk366_report",
    )
    for cell in report["arms"].values():
        require(
            type(cell) is dict
            and cell.keys() == {"groups", "veto"}
            and old._counts(cell)
            and all(type(v) is int and v > 0 for v in cell["veto"].values()),
            "wk366_counters",
        )
        for group, size in SIZES.items():
            t = cell["groups"][group]
            require(
                (t["n"], t["closed"], t["measured"]) == size
                and t["timely_complete"] <= t["timely_hit"] <= t["measured"],
                "wk366_groups",
            )


def _build(root, source, grid, evidence, context, target, cache):
    if cache is None:
        binary, stamp = target

        def execute(body):
            return earlier.echo.execute(root, binary, stamp, body)

        stored = None
    else:
        require(target is None, "wk366_cached")
        execute = None
        stored = {k: cache[k] for k in FILES}
    files, inputs, scores, _ = wire.evaluate(*grid, evidence, execute, stored)
    require(
        tuple(files) == tuple(inputs) == FILES
        and all(earlier.saved.provenance.digest(x) for x in inputs.values()),
        "wk366_files",
    )
    cases, entries, _, reads = grid
    report = census.report(cases, entries, reads, evidence, scores)
    _counts(report)
    require(
        context["evidence"] == sha(encode(list(evidence.items()))), "wk366_mutation"
    )
    model = earlier._identity(81)
    slots = {}
    for i, k in enumerate(FILES):
        output = sha(files[k])
        slots[k] = dict(
            n=117,
            batch=inputs[k],
            receipt=output,
            binding=sha(encode([model, source, context, i, k, inputs[k], output])),
        )
    files[REPORT] = encode(
        dict(
            schema="nexa-wk366-secondary-v1",
            **STATUS,
            **report,
            cancelled_without_witness=14,
            witness_latency=_cost(evidence),
        )
    )
    files[INDEX] = encode(
        dict(
            schema="nexa-wk366-index-v1",
            **STATUS,
            target=model,
            source=source,
            inputs=context,
            order=list(FILES),
            slots=slots,
            outputs={k: sha(v) for k, v in files.items()},
        )
    )
    require(
        all(type(v) is bytes and 0 < len(v) <= store.LIMIT for v in files.values()),
        "wk366_bytes",
    )
    return files


def _stored(folder, pin):
    return earlier.saved._stored(folder, pin, False, names=(*FILES, REPORT))


def run(root, *, wt=None, verify=None):
    require(
        (verify is None and isinstance(wt, Path))
        or (wt is None and earlier.saved.provenance.digest(verify)),
        "wk366_mode",
    )
    node = store.private(root, folder=True)
    out = root / FOLDER
    if verify is None:
        require(not os.path.lexists(out), "wk366_new")
        cache = None
        target = earlier._target(wt, 81)
    else:
        prior = earlier.src.files._snapshot(out)
        cache = _stored(out, verify)
        target = None
    before = _snapshot(root)
    source = _source()
    grid, evidence, context = _load(root, source)
    require(before == _snapshot(root), "wk366_inputs")
    files = _build(root, source, grid, evidence, context, target, cache)
    require(
        before == _snapshot(root)
        and source == _source()
        and os.path.samestat(node, store.private(root, folder=True)),
        "wk366_changed",
    )
    seal = sha(files[INDEX])
    if verify is None:
        require(target == earlier._target(wt, 81), "wk366_binary")
        store.store_new(root, out, files)
    else:
        require(
            seal == verify
            and cache == files
            and prior == earlier.src.files._snapshot(out),
            "wk366_replay",
        )
    require(_stored(out, seal) == files, "wk366_receipt")
    return seal


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--wt", type=Path, action="append")
    modes.add_argument("--verify", action="append")
    old_mode = os.umask(0o077)
    try:
        args = p.parse_args(argv)
        [wt] = args.wt or [None]
        [pin] = args.verify or [None]
        print(run(args.root, wt=wt, verify=pin))
        return 0
    except (Exception, KeyboardInterrupt):
        print("WK366 measurement failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old_mode)


if __name__ == "__main__":
    raise SystemExit(main())
