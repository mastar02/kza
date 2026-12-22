"""CP290. Pair sealed CP289 synthetic windows without loading a decoder."""

import os
from pathlib import Path
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import silent_budget as short
import silent_outcomes as scoring

lp = short.cap.edge
ct = lp.reader
fixture = lp.fixture
PLAN = "27ea87829ce8fb532841d213a3d0243cd13624fbc74a5fdf96ed6af929af97a2"
RUNNER = "06d3a9d5761ffc78fa8988b8bfe6731e21ff7b8b"
PUBLISHED = {
    "feature_pass.py": "e44e2456eb2b059ba9239218ef44847e610a2a5b7df9bd5d5a0b1fbd8b815b98",
    "silent_reader.py": "d04b635bb90c6246306c9352b05e2a09172981da17b601da693c1fcfd517a85b",
    "silent_encoder.py": "9a291e451897bf7769aa9cbdab663658928ae8f319fa00089c483bcf9ce12c00",
    "silent_budget.py": "12cc7add4efeaf7bd6abffaddb1390c9521c14ada28710079b22c50b62d6cc57",
    "silent_cost.py": "840d63ff14d7fdd3273e743851d8e447a72d3488a3babaaa0bc17d71d57bf6fc",
    "SILENT_PADDING.md": "e20b98226587109b4c1912c411e6fa0a112f628acf60f7e23dbb15134b87e520",
}


def _source(root, binary):
    here = lp.bank.replay.LAB
    files = {
        "silent_join.py": Path(__file__),
        "silent_outcomes.py": Path(scoring.__file__),
        "SILENT_OUTCOMES.md": here / "SILENT_OUTCOMES.md",
    }
    require(
        all(p == p.resolve(strict=True) == here / k for k, p in files.items())
        and scoring.lp is lp
        and scoring.WIDTHS == short.cost.WIDTHS == (3000, 500, 800, 1500)
        and ct.ARMS == short.ref.ARMS
        and ct.ORDERS == short.cap.ORDERS,
        "cp290_scope",
    )
    before = exp.stamps(files)
    stamp, identity, modules = short._source(root, binary)
    local = {k: exp.digest(p) for k, p in files.items()}
    require(
        modules == PUBLISHED
        and local["SILENT_OUTCOMES.md"] == PLAN
        and exp.stamps(files) == before,
        "cp290_source",
    )
    return (before, stamp), identity, local


def _bound(root, arm, pin, pcm, grid, source):
    # Replay the CP289 report and both RW286 receipts against the very same
    # inventory. The acquisition driver and its replay share the CP289 SHA.
    record = short.sealed(root / f"cp289-{arm}", pin)
    raw = record[1]
    data = ct.store.record(raw, "cp290_pair")
    controls = data["controls"]
    pins = tuple(ct.bank._pin(controls[o]) for o in ct.ORDERS)
    require(len(set(pins)) == 2, "cp290_control")
    payloads, marks = short._references(root, arm, pins, source, pcm, grid)
    columns = {}
    for width, order in short.SCHEDULE:
        key = short._code(width, order)
        payloads[width, order] = columns[key] = data["columns"][key]
    report = short.cost.report(pcm, payloads)
    old = dict(source, runner=RUNNER, replay=dict(source["replay"], driver=RUNNER))
    expected = dict(
        schema="nexa-synthetic-cp289-v1",
        **short.FLAGS,
        source=old,
        modules=PUBLISHED,
        protocol=short.PLAN,
        model_sha256=source["binaries"][arm],
        arm=arm,
        threads=4,
        schedule=short.SCHEDULE,
        controls=dict(zip(ct.ORDERS, pins, strict=True)),
        grid_sha256=lp.GRID,
        inventory=grid,
        columns=columns,
        report=report,
    )
    require(encode(expected) == raw, "cp290_pair")
    return (record[0], marks), payloads, report, expected["controls"]


def _load(root, pins, pcm, grid, source):
    tapes = {w: {o: {} for o in ct.ORDERS} for w in scoring.WIDTHS}
    stamps, costs, refs = {}, {}, {}
    for arm, pin in pins.items():
        stamps[arm], payloads, costs[arm], refs[arm] = _bound(
            root, arm, pin, pcm, grid, source
        )
        for (w, o), p in payloads.items():
            tapes[w][o][arm] = p["rows"]
    return stamps, tapes, costs, refs


def _assess(root, binary, groups, pcm, tapes):
    receipts, columns = {}, {}
    for width, tape in tapes.items():
        signed = fixture.prior.link.inspect(root, binary, fixture.BINARY, pcm, tape)
        columns[width] = fixture.prior.observer._columns(pcm, tape, signed)
        for key, proof in signed.items():
            require(
                encode(receipts.setdefault(key, proof)) == encode(proof), "cp290_repeat"
            )
    frozen = sha(encode([columns, receipts]))
    result = scoring.report(groups, pcm, columns, receipts)
    require(sha(encode([columns, receipts])) == frozen, "cp290_changed")
    return dict(
        distinct_texts=len(receipts),
        receipt_sha256=sha(encode(receipts)),
        report=result,
    )


def run(root, binary, base, wla1, wla2, verify=None):
    require(isinstance(root, Path) and root.is_absolute(), "cp290_path")
    pins = {
        a: ct.bank._pin(p) for a, p in zip(ct.ARMS, (base, wla1, wla2), strict=True)
    }
    require(len(set(pins.values())) == 3, "cp290_pins")
    folder = root / "cp290"
    if verify is None:
        require(not os.path.lexists(folder), "cp290_exists")
    else:
        prior = short.sealed(folder, ct.bank._pin(verify))
    initial = _source(root, binary)
    _, source, modules = initial
    series = lp.bank.inventory(root)
    pcm = short._inventory(*series)
    groups, _, grid = series
    stamps, tapes, costs, refs = _load(root, pins, pcm, grid, source)
    frozen = sha(encode([tapes, costs, refs]))
    stats = _assess(root, binary, groups, pcm, tapes)
    require(
        sha(encode([tapes, costs, refs])) == frozen
        and list(short._inventory(*series)) == list(pcm)
        and _load(root, pins, pcm, grid, source)[0] == stamps
        and _source(root, binary) == initial,
        "cp290_changed",
    )
    raw = encode(
        dict(
            schema="nexa-synthetic-cp290-v1",
            **short.FLAGS,
            source=source,
            modules=modules,
            protocol=PLAN,
            cp289=pins,
            rw286=refs,
            inventory=grid,
            grid_sha256=lp.GRID,
            cp289_cost=costs,
            **stats,
        )
    )
    pin = sha(raw)
    if verify is None:
        ct.store.store_new(root, folder, {lp.bank.replay.SUMMARY: raw})
        require(short.sealed(folder, pin)[1] == raw, "cp290_written")
    else:
        require(
            pin == verify and prior[1] == raw and short.sealed(folder, pin) == prior,
            "cp290_replay",
        )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    for arm in ct.ARMS:
        parser.add_argument(arm)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        pin = run(**vars(args))
    except Exception as exc:
        codes = {
            "cp290_" + n
            for n in "scope source control pins path pair repeat changed exists input written replay".split()
        }
        msg = exc.args[0] if type(exc) is Invalid and len(exc.args) == 1 else None
        print(
            msg if type(msg) is str and msg in codes else "cp290_invalid",
            file=sys.stderr,
        )
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
