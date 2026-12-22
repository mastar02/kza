"""AR378. Withdraw room confidence in an isolated synthetic house.

Replay all twelve AR369 batches per variant to keep the full downstream
calendar and prior vetoes. The paired decision uses winners only. The
reserve measures an acoustic objection, never an action or permission.
"""

import os
from pathlib import Path
import sys

import array_admission_run as old
import array_effects as effects
import array_house as house
import array_house_exec as simulator
import array_rival_effects as paired
import array_rival_origin as origin
import array_rival_reserve as reserve
import array_rivals as rule
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_inputs import git
import profile_stage as store
import voice_design_bank as bank

PLAN = "00a24d86512bf213c4de53c022411da714ddb3787403c0b51f33cf1e62820097"
CALIBRATION = "c67a06e00bce5d660003ba2df3f72a09d4ae5364"
# Frozen before the first counterfactual house run.
REPLAY = {
    "flags": "0aa4afbbef9c79635a9be3b20c2b2be90775ec8932a60212954a7711e4776842",
    "tune": "1552147969e19dde59ba533495a699beedc3cdfe6b84600c5582fd8e78217d42",
    "one": "3308ca35dd9864d79b987238b43308117eb8fc2518b1cf8447a121515dfbfc19",
    "two": "78f60adb3add2af3113208690b01f40b03816e6483f6b14b5675b83ee7392e8e",
    "reserve": "185a9728756d5f7eedbd08f70eabdd2097ce579d21ca52c94b17f90c14e0ba39",
}
INDEX = "index.json"
REPORT = "summary.json"
OUT = "ar378-corroborate"
MODES = ("one", "two")
ORDER = tuple(f"{m}-{k}" for m in MODES for k in old.SEQUENCE)
STATUS = dict(
    synthetic=True,
    independent_validation=False,
    physical_actions_measured=False,
    deployment_authorized_by_report=False,
    automatic_promotion=False,
    measured_wall_clock=False,
    private_audio=False,
    actions_in_holdout=False,
    live_availability=False,
    primary="two",
    model_scope="winner",
)


def _source():
    current = exp.source()["git"]
    modules = {}
    plan = exp.LAB / "ARRAY_CORROBORATE.md"
    paths = {"tests-v2/voice_lab/ARRAY_CORROBORATE.md"}
    for k, m in (
        ("rivals", rule),
        ("rival_origin", origin),
        ("rival_reserve", reserve),
        ("rival_effects", paired),
        ("corroborate", sys.modules[__name__]),
    ):
        p = exp.LAB / ("array_" + k + ".py")
        require(Path(m.__file__) == p == p.resolve(strict=True), "ar378_module")
        modules[k] = exp.digest(p)
        paths.update(
            "tests-v2/voice_lab/" + prefix + p.name for prefix in ("", "test_")
        )
    changes = git(
        exp.ROOT, "diff", "--name-status", "--no-renames", origin.PARENT, current
    ).splitlines()
    require(
        len(changes) == len(paths)
        and set(changes) == {"A\t" + p for p in paths}
        and git(exp.ROOT, "merge-base", origin.PARENT, CALIBRATION) == origin.PARENT
        and git(exp.ROOT, "merge-base", CALIBRATION, current) == CALIBRATION
        and not git(
            exp.ROOT,
            "diff",
            "--name-only",
            CALIBRATION,
            current,
            "--",
            *[
                "tests-v2/voice_lab/array_" + k + ".py"
                for k in ("rivals", "rival_origin", "rival_reserve")
            ],
        )
        and exp.digest(plan) == PLAN
        and old.HOUSE == simulator.PIN
        and old.SEQUENCE == old.FILES[:6] + old.FILES[6:][::-1]
        and origin.MODES == MODES
        and house.RECEIPTS == old.FILES
        and Path.cwd() == exp.ROOT,
        "ar378_source",
    )
    return dict(
        driver=current,
        parent=origin.PARENT,
        calibration=CALIBRATION,
        plan=PLAN,
        modules=modules,
    )


def _snapshot(root):
    return (
        old._snapshot(root),
        bank._snapshot(root / old.FOLDER),
        bank._snapshot(root / origin.PRIOR),
        bank._snapshot(root / reserve.ar.OUTPUT),
    )


def _load(root):
    grid, context, results, prior = origin.baseline(root)
    rows = origin.measure(root, grid, rule.assess)
    counts = origin.acoustic(*grid[:2], rows)
    other = reserve.analyze(root, rule.assess)
    require(
        sha(encode(rows)) == REPLAY["flags"]
        and sha(encode(counts)) == REPLAY["tune"]
        and sha(encode(other)) == REPLAY["reserve"],
        "ar378_acoustics",
    )
    evidence = dict(
        house_index=origin.INDEX,
        objection=origin.OBJECTION,
        reserve=reserve.SUMMARY,
        inputs=context,
        measurements=REPLAY,
        executable=old.HOUSE,
    )
    return grid, results, prior, rows, counts, other, evidence


def _check(report):
    require(type(report) is dict and report.keys() == set(house.ARMS), "ar378_panel")
    sizes = dict(old.SIZES, other_implicit=24)
    for cell in report.values():
        require(
            type(cell) is dict
            and cell.keys() == {"groups", "veto"}
            and type(cell["groups"]) is dict
            and cell["groups"].keys() == sizes.keys()
            and type(cell["veto"]) is dict,
            "ar378_groups",
        )
        for k, n in sizes.items():
            values = cell["groups"][k]
            require(
                type(values) is dict
                and values["n"] == n
                and all(type(v) is int and 0 <= v <= n for v in values.values()),
                "ar378_counters",
            )
        counts = cell["groups"]["all"]
        require(
            encode(cell["veto"])
            == encode({k: counts[k] for k in paired._VETO if counts[k]}),
            "ar378_veto",
        )


def _decision(mode, tune, other, prior, after, report):
    # Preserve original and remaining AR369 vetoes separately. Even when
    # the delta is clean, inherited exposures remain blockers to adoption.
    _check(report)
    counts = {
        "origin_" + profile: d["all"]["clear_source_" + mode]
        for profile, d in other["any_run"].items()
    }
    counts["origin_tune"] = tune["any"]["all"]["clear_source_" + mode]
    require(all(type(n) is int and n >= 0 for n in counts.values()), "ar378_counts")
    arms = {}
    for arm, delta in report.items():
        off = delta["groups"]["off_here"]
        label = arm + "-winner"
        original = prior[label]["groups"]["off_here"]
        now = after[label]["groups"]["off_here"]
        require(
            original["wrong_destination"] == off["wrong_off_before"] == 3
            and off["wrong_off_removed"] <= 3
            and off["wrong_off_clarified"] <= off["wrong_off_removed"]
            and off["wrong_off_not_removed"] + off["wrong_off_removed"] == 3,
            "ar378_baseline",
        )
        remaining = now["wrong_destination"]
        blockers = dict(delta["veto"])
        if remaining:
            blockers["still_wrong_destination"] = remaining
        if off["wrong_off_not_removed"]:
            blockers["not_removed"] = off["wrong_off_not_removed"]
        arms[arm] = dict(
            blockers=blockers,
            prior_veto=prior[label]["veto"],
            remaining_veto=after[label]["veto"],
        )
    return dict(
        origin_objections={k: v for k, v in counts.items() if v},
        arms=arms,
        discard_increment=any(counts.values())
        or any(bool(a["blockers"]) for a in arms.values()),
        unresolved=any(bool(a["remaining_veto"]) for a in arms.values()),
    )


def _prepare(grid, rows, mode):
    cases, slots, pcm, tapes, metadata = grid
    changed = origin.intervene(slots, rows, mode)
    data = (cases, changed, pcm, tapes, metadata)
    digest = house._stamp(*data)
    expected = origin.check_scripts(grid, changed, rows, mode)
    require(sha(encode(expected)) == REPLAY[mode], "ar378_batches")
    return data, digest, expected


def _run_one(root, mode, prepared, target, cache):
    data, digest, expected = prepared
    if cache is None:
        binary, stamp = target
        saved = None
        order = iter(old.SEQUENCE)

        def execute(body):
            name = next(order)
            require(sha(body) == expected[name], "ar378_order")
            return simulator.execute(root, binary, stamp, body)
    else:
        require(target is None, "ar378_replay")
        saved = {k: cache[mode + "-" + k] for k in old.FILES}
        execute = None
    files, inputs, results = house.evaluate(*data, execute, saved)
    require(
        (cache is not None or next(order, None) is None)
        and inputs == expected
        and tuple(files) == old.FILES
        and house._stamp(*data) == digest,
        "ar378_traversal",
    )
    return files, inputs, results


def _build(root, source, loaded, target, cache):
    grid, base, original, rows, tune, other, evidence = loaded
    cases, slots, _, _, metadata = grid
    before = sha(encode([rows, original, sorted(base.items()), evidence]))
    prepared = {m: _prepare(grid, rows, m) for m in MODES}
    outputs, bindings, results = {}, {}, {}
    for mode in MODES:
        data, digest, expected = prepared[mode]
        files, inputs, after = _run_one(root, mode, prepared[mode], target, cache)
        current = effects.report(cases, data[1], after, metadata)
        old._counts(current)
        delta = paired.report(cases, slots, data[1], metadata, base, after)
        require(
            digest == house._stamp(*data)
            and inputs == expected
            and current == effects.report(cases, data[1], after, metadata),
            "ar378_mutation",
        )
        decision = _decision(mode, tune, other, original, current, delta)
        results[mode] = dict(winners=delta, all_arms=current, decision=decision)
        for k in old.SEQUENCE:
            name = mode + "-" + k
            out = sha(files[k])
            pos = len(outputs)
            bindings[name] = dict(
                ordinal=pos,
                grid=digest,
                batch=inputs[k],
                output=out,
                binding=sha(
                    encode([source, evidence, mode, digest, pos, k, inputs[k], out])
                ),
            )
            outputs[name] = files[k]
    require(
        tuple(outputs) == ORDER
        and old.GRID == house._stamp(*grid)
        and before == sha(encode([rows, original, sorted(base.items()), evidence]))
        and REPLAY["tune"] == sha(encode(tune))
        and REPLAY["reserve"] == sha(encode(other)),
        "ar378_drift",
    )
    outputs[REPORT] = encode(
        dict(
            schema="nexa-ar378-report-v1",
            **STATUS,
            acoustic=tune,
            reserve=other,
            original=original,
            results=results,
        )
    )
    outputs[INDEX] = encode(
        dict(
            schema="nexa-ar378-index-v1",
            **STATUS,
            receipts=bindings,
            order=list(ORDER),
            source=source,
            evidence=evidence,
            outputs={k: sha(v) for k, v in outputs.items()},
        )
    )
    require(
        all(type(v) is bytes and 0 < len(v) <= store.LIMIT for v in outputs.values()),
        "ar378_size",
    )
    return outputs


def _stored(out, seal):
    snap = bank._snapshot(out)
    require(snap[1].keys() == {*ORDER, REPORT, INDEX}, "ar378_inventory")
    raw = store.locked(out / INDEX, bank._pin(seal))
    doc = store.record(raw, "ar378_json")
    require(
        type(doc) is dict
        and doc.get("schema") == "nexa-ar378-index-v1"
        and raw == encode(doc)
        and doc.get("order") == list(ORDER)
        and type(doc.get("outputs")) is dict
        and doc["outputs"].keys() == {*ORDER, REPORT},
        "ar378_index",
    )
    files = {
        k: store.locked(out / k, bank._pin(doc["outputs"][k])) for k in (*ORDER, REPORT)
    }
    require(snap == bank._snapshot(out), "ar378_read")
    files[INDEX] = raw
    return files


def run(root, *, verify=None):
    parent = store.private(root, folder=True)
    out = root / OUT
    if verify is None:
        require(not os.path.lexists(out), "ar378_exists")
        cache = None
        target = simulator.target()
    else:
        stamp = bank._snapshot(out)
        cache = _stored(out, verify)
        target = None
    source = _source()
    initial = _snapshot(root)
    loaded = _load(root)
    require(_snapshot(root) == initial, "ar378_inputs")
    files = _build(root, source, loaded, target, cache)
    require(
        initial == _snapshot(root)
        and _source() == source
        and os.path.samestat(parent, store.private(root, folder=True)),
        "ar378_changed",
    )
    seal = sha(files[INDEX])
    if cache is None:
        require(target == simulator.target(), "ar378_target")
        store.store_new(root, out, files)
    else:
        require(
            seal == verify and files == cache and stamp == bank._snapshot(out),
            "ar378_reconstruction",
        )
    require(_stored(out, seal) == files, "ar378_files")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--acquire", action="count", default=0)
    modes.add_argument("--verify", action="append")
    oldmask = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        [seal] = args.verify or [None]
        require(args.acquire == int(seal is None), "ar378_options")
        print(run(args.root, verify=seal))
        return 0
    except (Exception, KeyboardInterrupt):
        print("AR378 measurement failed", file=sys.stderr)
        return 2
    finally:
        os.umask(oldmask)


if __name__ == "__main__":
    raise SystemExit(main())
