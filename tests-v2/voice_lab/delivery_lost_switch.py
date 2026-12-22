"""WK352. Count additional full-switch readings over sealed synthetic receipts.

No recognition, simulation, real devices or household audio. The only data
passed to the proposal function are the two observed strings (or None for
missing witnesses). Reference labels and simulated effects only score the result.
"""

import os
from pathlib import Path
import sys

import delivery_lost_pair as pair
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import lost_archive
import lost_switch_effects as effects
import lost_switch_words as words
import lost_words
import profile_stage as stage
import voice_design_words as vd

BASE = "40c795abf90f424226af118ef1e99cd1c3af4c19"
PLAN = "606129adfb35825e082d6cf36163c1a56b244e3a840571c2bfd29b69b65fe01b"
SIMULATION = "7c295ebc8f3c36d4c82b80d8009a456fc367118b90ffada94e108317c5a91b44"
REPLIES = "4acf300cfd0749fb914079fc678f3ba9445d5d769e30611205eba5b76609bbfd"
SCORER = "8ac7625fd8b37dd5d931231456541447adad6863"
SOURCE = pair.prior.src
ORDERS = ("forward", "reverse")
ARMS = ("base", "wla1", "wla2")
WITNESSES = (
    "turbo",
    "moon",
    "ctces",
    "rnnte",
    "canary",
    "omni",
    "nano",
    "cohere",
    "adapted",
)
MODES = ("semantic", "exact")
PRIMARY = "wla1-cohere-exact"
OUTPUT = "wk352-switch"
REPORT = "summary.json"
STATUS = dict(
    **pair._STATUS, historical_once=True, clock_is_oracle=True, additional_only=True
)
INPUTS = dict(
    inventory=SOURCE.INVENTORY,
    readings=SOURCE.REPORT,
    archive=SOURCE.source.ARCHIVE,
    simulator=SIMULATION,
    comparison=REPLIES,
)
SIZES = dict(
    all=(1204, 131),
    references=(80, 25),
    variants=(142, 32),
    controls=(982, 74),
    f02=(6, 2),
)


def _variants():
    for arm in ARMS:
        yield arm, "solo", "solo"
        for other in WITNESSES:
            for mode in MODES:
                yield arm, other, mode


def _changes(head):
    git = SOURCE.fj.git
    require(git(exp.ROOT, "merge-base", BASE, head) == BASE, "wk352_parent")
    paths = {"tests-v2/voice_lab/LOST_SWITCH.md"}
    for name in ("delivery_lost_switch", "lost_switch_words", "lost_switch_effects"):
        paths.update(
            f"tests-v2/voice_lab/{prefix}{name}.py" for prefix in ("", "test_")
        )
    diff = git(
        exp.ROOT, "diff", "--name-status", "--no-renames", BASE, head
    ).splitlines()
    require(
        len(diff) == len(paths) and set(diff) == {"A\t" + p for p in paths},
        "wk352_tree",
    )


def _source():
    source = pair.prior._source()
    head = source["driver"]
    _changes(head)
    modules = {}
    for m, name in (
        (sys.modules[__name__], "delivery_lost_switch"),
        (effects, "lost_switch_effects"),
        (words, "lost_switch_words"),
        (lost_archive, "lost_archive"),
        (lost_words, "lost_words"),
        (pair, "delivery_lost_pair"),
        (pair.wire, "lost_prompt_wire"),
        (vd, "voice_design_words"),
        (vd.measure, "measure"),
    ):
        p = exp.LAB / (name + ".py")
        require(Path(m.__file__) == p == p.resolve(strict=True), "wk352_module")
        modules[p.name] = exp.digest(p)
    require(
        pair.POLICY["81"] == "PJ87"
        and pair.ACQUISITIONS[81] == SIMULATION
        and WITNESSES == ("turbo", *lost_archive.sv.ENGINES)
        and ORDERS == SOURCE.lost_grid.ORDERS
        and ARMS == SOURCE.lost_grid.ARMS
        and exp.digest(exp.LAB / "LOST_SWITCH.md") == PLAN,
        "wk352_protocol",
    )
    return dict(
        driver=head, parent=BASE, plan=PLAN, modules=modules, wk334=source["modules"]
    )


def _evidence(root, source):
    # Recompute the .81 branch only, preserving the exact WK334 bytes first.
    saved = pair._stored(root / pair.DIRECTORY, REPLIES)
    idx = stage.record(saved[pair.INDEX], "wk352_index")
    prov = idx["source"]
    require(
        prov["driver"] == SCORER
        and prov["original"]["driver"] == pair.DRIVER
        and prov["original"]["modules"] == source["wk334"]
        and idx["policy"] == pair.POLICY
        and idx["original"]["81"]
        == dict(index=SIMULATION, target=pair.prior._identity(81)),
        "wk352_policy",
    )
    grid, vetoes = SOURCE.load(root)
    cases, entries, pcm, reads = grid
    batches, _, stored = pair._recover(root, 81, prov, grid, vetoes)
    require(batches == idx["batches"], "wk352_batches")
    scores, _ = pair.wire.verify(*grid, stored, 81)
    observed = pair.prior.score.report(cases, entries, scores)["groups"]
    prior = stage.record(saved[pair.EFFECTS], "wk352_effects")
    require(
        encode(observed) == encode(prior["by_release"]["81"])
        and encode(prior["original_vetoes"]) == encode(vetoes),
        "wk352_replay",
    )
    history = lost_archive.load(root, entries, pcm)
    inventory = SOURCE._doc(
        root / SOURCE.source.FOLDER / SOURCE.source.INDEX, SOURCE.INVENTORY
    )
    require(
        sha(encode(history)) == INPUTS["archive"]
        and len(history) == 117
        and encode(SOURCE.source._panels(entries, history))
        == encode(inventory["historical"]),
        "wk352_texts",
    )
    return entries, history, reads, cases, scores, vetoes


def _decide(primary, witness, mode):
    # No row, reference, goal, score, timing or cohort is in scope.
    result = words.compare(primary, witness)
    literal = result["primary"]
    actual = literal is not None
    available = witness is not None
    require(
        type(result) is dict
        and result.keys()
        == {"primary", "witness", "same_words", "semantic", "exact", "available"}
        and all(
            v is None or type(v) is str and v in vd._SWITCHES
            for v in (literal, result["witness"])
        )
        and type(result["same_words"]) is bool
        and result["available"] is available
        and (available or result["witness"] is None and not result["same_words"])
        and result["semantic"] is (actual and literal == result["witness"])
        and result["exact"] is (result["semantic"] and result["same_words"])
        and mode in ("solo", *MODES)
        and (mode != "solo" or witness is None),
        "wk352_word",
    )
    if mode == "solo":
        return True, literal
    return available, literal if result[mode] else None


def _metrics(primary, witness, reference, drift):
    ref = lost_words._Reading(reference)
    left = lost_words._Reading(primary)
    lost = not ref.markers <= left.markers
    if witness is not None:
        lost |= not ref.markers <= lost_words._Reading(witness).markers
    return dict(exact=left.words == ref.words, lost_negation=lost, read_drift=drift)


def _mask(entries, history, reads, arm, other, mode):
    orders = {o: {} for o in ORDERS}
    for e in entries:
        pin = e["clip"]
        if pin is None:
            continue
        k = e["key"]
        witness = None
        if other != "solo" and k in history:
            witness = history[k][other]
            require(type(witness) is str, "wk352_absence")
        primary = {o: reads[o][arm][pin]["text"] for o in ORDERS}
        drift = primary["forward"] != primary["reverse"]
        for order, text in primary.items():
            available, proposal = _decide(text, witness, mode)
            metrics = _metrics(text, witness, e["reference"], drift)
            orders[order][k] = dict(available=available, proposal=proposal, **metrics)
    return dict(arm=arm, orders=orders)


def _counts(data):
    if type(data) is int:
        return data >= 0
    return type(data) is dict and all(
        type(k) is str and _counts(v) for k, v in data.items()
    )


def _contrast(entries, history, reads, cases, scores):
    results = {}
    for arm, other, mode in _variants():
        key = "-".join((arm, other, mode))
        mask = _mask(entries, history, reads, arm, other, mode)
        report = effects.report(cases, entries, scores, mask)
        require(
            _counts(report)
            and all(
                (report["groups"][g]["n"], report["groups"][g]["closed"]) == size
                for g, size in SIZES.items()
            )
            and report["groups"]["all"]["available"] == (131 if mode == "solo" else 117)
            and type(report["veto"]) is dict,
            "wk352_counts",
        )
        results[key] = report
    require(len(results) == 57 and PRIMARY in results, "wk352_matrix")
    return results


def _snapshot(root):
    return (
        SOURCE.snapshot(root),
        SOURCE.files._snapshot(root / "wk334-house-81"),
        SOURCE.files._snapshot(root / pair.DIRECTORY),
    )


def _build(root):
    stamp = _snapshot(root)
    source = _source()
    entries, history, reads, cases, scores, vetoes = _evidence(root, source)
    results = _contrast(entries, history, reads, cases, scores)
    raw = encode(
        dict(
            schema="nexa-wk352-switch-v1",
            **STATUS,
            inputs=INPUTS,
            source=source,
            version=81,
            policy="PJ87",
            original_vetoes=vetoes,
            primary=PRIMARY,
            results=results,
        )
    )
    require(
        0 < len(raw) <= stage.LIMIT
        and stamp == _snapshot(root)
        and source == _source(),
        "wk352_changed",
    )
    return raw


def _locked(folder, pin):
    stage.private(folder, folder=True)
    require([p.name for p in folder.iterdir()] == [REPORT], "wk352_files")
    return stage.locked(folder / REPORT, pin)


def run(root, verify=None):
    node = stage.private(root, folder=True)
    folder = root / OUTPUT
    if verify is None:
        require(not os.path.lexists(folder), "wk352_existing")
    else:
        SOURCE.source.digest(verify)
        previous = _locked(folder, verify)
    data = _build(root)
    pin = sha(data)
    require(os.path.samestat(node, stage.private(root, folder=True)), "wk352_root")
    if verify is None:
        stage.store_new(root, folder, {REPORT: data})
    else:
        require(pin == verify and previous == data, "wk352_repeat")
    require(_locked(folder, pin) == data, "wk352_final")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="append")
    old = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        require(args.verify is None or len(args.verify) == 1, "wk352_once")
        print(run(args.root, None if args.verify is None else args.verify[0]))
        return 0
    except (Exception, KeyboardInterrupt):
        print("WK352 contrast failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())
