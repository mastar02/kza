"""LP288. Complete shorter native leads without crossing the 4 s review budget."""

import os
from pathlib import Path
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import residual_inventory as selector
import soft_attack as soft

PLAN = "aebd096df8c8bc234b0b254fc370da57cd72e653a4f0f2c47ea671d3c43836ce"
lp = soft.lp
prior = soft.capture
bank = lp.bank
replay = bank.replay
TARGETS = (
    prior.TARGETS[1],
    (
        "f08e02dad6be22faa4f33f64a151ac20c8a3a889",
        "8c0c205ddd7ba8a802f194ae86f708c30329fd29bff1a1709f8da973ba777585",
    ),
)
ADDITIONS = {
    "vd54": (
        "018beaf3541d1640772a0477ae17b2e83d1109c95c71688b42e7dc8fe9d8e1e4",
        "854cddde17342dcedffd580e7544e578a264f978654b2f280b0fe18f6ce52b18",
    ),
    "ba1": (
        "61a2ccea6fbd01f6b04b1c2a7e2caf5f8bf9e65c23e266860d3ea1117b98f3c0",
        "806764c26a4074ee86aca96187e1ab0042e9ced898aae787e3e09e8e999a7263",
    ),
    "vd86": (
        "57af09666da385bbfc4c09756fc1bdd2ed16bec85e364a46454c735b9e6bb450",
        "1e31d57f7608c52df49ce6bdd5664b1b5cf13e5c922a6c1b520cd6cbb4b66865",
    ),
}


def _specs(root):
    require(
        isinstance(root, Path) and tuple(ADDITIONS) == tuple(prior.identities()),
        "lp288_root",
    )
    specs = {}
    for suite, (code, _, first, _) in prior.identities().items():
        pins = (first, *ADDITIONS[suite])
        dirs = tuple(
            replay._path(root, f"lp157-{a}{code}{s}")
            for a, s in (("b", "x"), ("b", "p"), ("c", "p"))
        )
        specs[suite] = tuple(zip(dirs, pins, strict=True))
    return specs


def _scope():
    require(
        lp.FLAGS.get("synthetic_only") is True
        and all(
            lp.FLAGS.get(k) is False
            for k in (
                "independent_validation",
                "physical_actions_measured",
                "functional_success_measured",
                "production_authorized_by_report",
                "room_scored",
                "eos_observed",
                "native_closure_observed",
            )
        )
        and lp.FLAGS.get("changed_native_starts_only") is True
        and selector.edge is bank.selector
        and selector.edge.wire is replay.wire,
        "lp288_scope",
    )


def _source(root, binary, compute):
    _scope()
    before, identity = soft._source(root, binary, compute)
    files = {
        Path(f).name: Path(f)
        for f in (__file__, selector.__file__, replay.LAB / "RESIDUAL_READS.md")
    }
    require(
        len(files) == 3
        and all(
            f == f.resolve(strict=True) == replay.LAB / k for k, f in files.items()
        ),
        "lp288_files",
    )
    stamps = exp.stamps(files)
    digests = {k: exp.digest(f) for k, f in files.items()}
    require(
        digests["RESIDUAL_READS.md"] == PLAN and exp.stamps(files) == stamps,
        "lp288_plan",
    )
    specs = _specs(root)
    shots = tuple(
        replay.ft97.bank._snapshot(p) for rows in specs.values() for p, _ in rows
    )
    contrasts = {k: tuple((p.name, h) for p, h in v) for k, v in specs.items()}
    return (before, stamps, shots), dict(
        identity,
        protocol=PLAN,
        targets=TARGETS,
        contrasts=contrasts,
        modules={**identity["modules"], **digests},
    )


def _join(suite, slots, left, right, changes, pcm):
    changed = changes.get("candidate_vs_current", [])
    drift = changes.get("historical_drift", [])
    for indices in (changed, drift):
        require(
            type(indices) is list
            and all(
                type(i) is int and 0 <= i < len(slots) and slots[i][1] is not None
                for i in indices
            )
            and indices == sorted(set(indices)),
            "lp288_indices",
        )
    require(set(changed).isdisjoint(drift), "lp288_drift")
    selected = selector.select(suite, slots, left, right, pcm)
    require([i for i, _, _ in selected] == changed, "lp288_population")
    return tuple((i, slots[i], tags, parts) for i, tags, parts in selected), drift


def _suite(suite, specs, origin, root, pcm):
    slots, events, activity, _ = replay.frames.verified(root, suite, replay.PINS[suite])
    data = b"".join(replay.frames.blocks(suite, slots, events, activity))
    require((len(data), sha(data)) == replay.frames._STREAMS[suite], "lp288_stream")
    layout = replay.wire.layout(data)
    protocol = replay._base(suite, dict(origin, driver=bank.DRIVER), data)
    del data, activity
    ((a, old), (b, new), (c, proof)) = specs
    first, left, _ = replay._read(a, old, protocol, layout)
    second, right, _ = replay._read(b, new, protocol, layout)
    require(
        tuple((t["git"], t["sha256"]) for t in (first, second)) == TARGETS,
        "lp288_binary",
    )
    report = replay.effects.compare(suite, slots, events, left, right)
    raw = encode(
        dict(
            report,
            protocol=protocol,
            current=first,
            candidate=second,
            inputs=[old, new],
        )
    )
    require(soft.sealed(c, proof)[1] == raw, "lp288_comparison")
    rows, drift = _join(suite, slots, left, right, report["changes"], pcm)
    require(report["matches_historical_projection"] is (not drift), "lp288_projection")
    return rows, drift


def _grid(groups, pcm, drift):
    return dict(table=bank.fingerprint(groups, pcm), historical_drift=drift)


def _inputs(root):
    origin = replay._sources()
    groups, pcm, drift = {}, {}, {}
    for suite, specs in _specs(root).items():
        groups[suite], drift[suite] = _suite(suite, specs, origin, root, pcm)
    require(replay._sources() == origin, "lp288_driver")
    return groups, pcm, drift


def inventory(root, binary, compute):
    initial = _source(root, binary, compute)
    pin = sha(encode(_grid(*_inputs(root))))
    require(_source(root, binary, compute) == initial, "lp288_inputs")
    return pin


def _seals(raw):
    pins = lp.cpu._field(raw, "seals")
    require(type(pins) is dict and pins.keys() == set(soft.COLUMNS), "lp288_seals")
    return tuple(lp.reader.bank._pin(pins[c]) for c in soft.COLUMNS)


def run(root, binary, compute, grid_pin, verify=None):
    require(
        type(compute) is str and compute in lp.cpu.COMPUTE and isinstance(root, Path),
        "lp288_args",
    )
    pin = lp.reader.bank._pin(grid_pin)
    initial = _source(root, binary, compute)
    folder = root / f"lp288-{compute}"
    if verify is None:
        require(not os.path.lexists(folder), "lp288_exists")
        prefix = ()
    else:
        previous = soft.sealed(folder, lp.reader.bank._pin(verify))
        prefix = _seals(previous[1])
    groups, pcm, drift = _inputs(root)
    table = _grid(groups, pcm, drift)
    require(sha(encode(table)) == pin, "lp288_grid")
    _scope()
    header = dict(
        **lp.FLAGS,
        source=initial[1],
        inventory=table,
        experiment="lp288",
        repeats_are_independent=False,
        simulated_margins=[],
    )
    tapes, loads, peaks, seals = lp.cpu._traverse(root, header, pcm, folder, prefix)
    result = lp._evaluate(root, binary, groups, pcm, tapes, loads, peaks)
    lp.cpu._check_files(folder, seals)
    require(
        sha(encode(_grid(groups, pcm, drift))) == pin
        and sha(encode(table)) == pin
        and _source(root, binary, compute) == initial,
        "lp288_recheck",
    )
    raw = encode(
        dict(schema="nexa-synthetic-lp288-v1", **header, seals=seals, **result)
    )
    receipt = sha(raw)
    if verify is None:
        lp.reader.store.store_new(root, folder, {replay.SUMMARY: raw})
    else:
        require(verify == receipt and previous[1] == raw, "lp288_verify")
    require(soft.sealed(folder, receipt)[1] == raw, "lp288_receipt")
    return receipt


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("compute", choices=lp.cpu.COMPUTE)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--inventory", action="store_true")
    choice.add_argument("--grid")
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        call = args.root, args.binary, args.compute
        if args.inventory:
            require(args.verify is None, "lp288_mode")
            seal = inventory(*call)
        else:
            seal = run(*call, args.grid, args.verify)
    except Exception as exc:
        legal = set(
            "args root scope files plan indices drift population stream binary comparison projection driver inputs seals exists grid recheck verify receipt mode".split()
        )
        code = exc.args[0] if type(exc) is Invalid and len(exc.args) == 1 else None
        print(
            code
            if type(code) is str and code in {"lp288_" + k for k in legal}
            else "lp288_invalid",
            file=sys.stderr,
        )
        return 2
    print(seal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
