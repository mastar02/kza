"""LP206. Rebuild both sets of synthetic CPU observations without starting ASR."""

import os
from pathlib import Path
import sys

import edge_ladder as ladder
import edge_margin as acquisition
import edge_repeat as repeat
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
from voice_design_capture import BAD

lp = acquisition.lp
replay = lp.bank.replay
OUTER = "6480f2eb62f527cee3ca17c24d6c3dfba11e828c"
INNER = "fd6010602ea00f06fbd16a613186c42f46b73371"
MARGINS = ("s1", "s2", "s3")


def _source(root, binary, compute):
    before, source, files = acquisition._source(root, binary, compute)
    require(
        source["runner"] == source["replay"]["driver"]
        and source["runner"] not in (OUTER, INNER)
        and ladder.scoring is lp.scoring
        and lp.FLAGS.get("synthetic_only") is True
        and all(
            lp.FLAGS.get(k) is False
            for k in (
                "production_authorized_by_report",
                "physical_actions_measured",
                "functional_success_measured",
                "independent_validation",
                "native_closure_observed",
            )
        )
        and acquisition.FRAMES == dict(current=1, candidate=2),
        "lp206_source",
    )
    # Only the current driver checkout changes. Check all historical reader
    # modules against Git as well as the hashes embedded in the 12 columns.
    monitored = set(source["modules"]) | set(source["replay"]["files"])
    for rev, names in ((OUTER, monitored), (INNER, monitored | set(files))):
        require(
            names
            and not replay.git(
                replay.DRIVER,
                "diff",
                "--name-only",
                rev,
                "HEAD",
                "--",
                *(f"tests-v2/voice_lab/{n}" for n in sorted(names)),
            ),
            "lp206_producer",
        )
    paths = {
        "edge_compare.py": Path(__file__),
        "edge_ladder.py": Path(ladder.__file__),
        "edge_repeat.py": Path(repeat.__file__),
    }
    require(
        all(p == p.resolve(strict=True) == replay.LAB / k for k, p in paths.items()),
        "lp206_modules",
    )
    stamps = exp.stamps(paths)
    modules = {k: exp.digest(p) for k, p in paths.items()}
    require(stamps == exp.stamps(paths), "lp206_changed")
    return (before, stamps), source, files, modules


def _historical(source, revision):
    return dict(source, runner=revision, replay=dict(source["replay"], driver=revision))


def _outer(root, binary, folder, raw, source, outer):
    groups, pcm, grid = outer
    header = dict(
        **lp.FLAGS,
        source=_historical(source, OUTER),
        inventory=grid,
        experiment="lp200",
    )
    tapes, loads, peaks, seals = lp.cpu._traverse(
        root, header, pcm, folder, acquisition._pins(raw)
    )
    result = lp._evaluate(root, binary, groups, pcm, tapes, loads, peaks)
    require(
        encode(dict(schema="nexa-synthetic-lp200-v1", **header, seals=seals, **result))
        == raw,
        "lp206_outer",
    )
    lp.cpu._check_files(folder, seals)
    return tapes, result


def _inner(root, folder, raw, source, files, inner):
    _, pcm, grid = inner
    header = acquisition._header(_historical(source, INNER), files, grid)
    checked, tapes, cost = acquisition._collect(
        root, folder, header, pcm, acquisition._pins(raw)
    )
    require(raw == checked, "lp206_inner")
    return tapes, cost


def _receipts(root, binary, pcm, tapes):
    before = sha(encode(tapes))
    receipts = lp.fixture.prior.link.inspect(
        root, binary, lp.fixture.BINARY, pcm, tapes
    )
    columns = lp.fixture.prior.observer._columns(pcm, tapes, receipts)
    require(before == sha(encode(tapes)), "lp206_read")
    return receipts, columns


def _score(root, binary, outer, inner, a, b, prior):
    changes = repeat.report(outer, inner, a, b)
    old, left = _receipts(root, binary, outer[1], a)
    new, right = _receipts(root, binary, inner[1], b)
    require(
        sha(encode(old)) == prior["receipt_sha256"]
        and all(encode(old[k]) == encode(new[k]) for k in old.keys() & new.keys()),
        "lp206_router",
    )
    veto = {arm: {m: False for m in MARGINS} for arm in lp.reader.ARMS}
    results = {}
    for suite, rows in outer[0].items():
        result = {o: {} for o in lp.reader.ORDERS}
        for order, arm in lp.reader.SCHEDULE:
            x = tuple(lp._score(row, left[order][arm], old) for row in rows)
            y = tuple(lp._score(row, right[order][arm], new) for row in inner[0][suite])
            panel = ladder.report(x, y)
            require(
                encode(panel["s3"]["panel"])
                == encode(prior["contrasts"][suite][order][arm]),
                "lp206_control",
            )

            def unstable(margin):
                return bool(changes[arm][margin][suite]["any_changed"])

            for name in MARGINS:
                veto[arm][name] |= (
                    panel[name]["veto"] or unstable("s0") or unstable(name)
                )
            result[order][arm] = panel
        results[suite] = result
    require(
        all(veto[arm]["s3"] == prior["veto"][arm] for arm in veto), "lp206_prior_veto"
    )
    blocked = {k: any(v[k] for v in veto.values()) for k in MARGINS}
    return dict(
        contrasts=results,
        order_changes=changes,
        reader_veto=veto,
        margin_veto=blocked,
        original_receipt_sha256=sha(encode(old)),
        middle_receipt_sha256=sha(encode(new)),
    )


def run(root, binary, compute, outer_pin, inner_pin, verify=None):
    start = _source(root, binary, compute)
    _, source, files, modules = start
    out = root / ("lp206-contrast-" + compute)
    sealed = replay.ft97._sealed
    if verify is None:
        require(not os.path.lexists(out), "lp206_exists")
    else:
        previous = sealed(out, lp.reader.bank._pin(verify))
    folders = (root / ("lp200-" + compute), root / ("lp206-" + compute))
    pins = (lp.reader.bank._pin(outer_pin), lp.reader.bank._pin(inner_pin))
    require(pins[0] != pins[1], "lp206_same")
    snapshots = [sealed(f, p) for f, p in zip(folders, pins, strict=True)]
    outer, inner = acquisition.inventory(root)
    a, prior = _outer(root, binary, folders[0], snapshots[0][1], source, outer)
    b, cost = _inner(root, folders[1], snapshots[1][1], source, files, inner)
    result = _score(root, binary, outer, inner, a, b, prior)
    raw = encode(
        dict(
            schema="nexa-synthetic-lp206-contrast-v1",
            **lp.FLAGS,
            native_output=False,
            added_ms=dict(s0=0, s1=80, s2=160, s3=240),
            source=source,
            modules={**modules, **files},
            outer_runner=OUTER,
            inner_runner=INNER,
            outer_pin=outer_pin,
            inner_pin=inner_pin,
            outer_grid=outer[2],
            inner_grid=inner[2],
            outer_cost=prior["cost"],
            inner_cost=cost,
            **result,
        )
    )
    for folder, pin, snapshot in zip(folders, pins, snapshots, strict=True):
        require(snapshot == sealed(folder, pin), "lp206_changed")
        lp.cpu._check_files(folder, lp.cpu._field(snapshot[1], "seals"))
    acquisition._check(outer, lp.GRID)
    acquisition._check(inner, acquisition.GRID)
    require(_source(root, binary, compute) == start, "lp206_recheck")
    pin = sha(raw)
    if verify is not None:
        require(
            verify == pin and previous == sealed(out, pin) and previous[1] == raw,
            "lp206_verify",
        )
    else:
        lp.reader.store.store_new(root, out, {replay.SUMMARY: raw})
        require(sealed(out, pin)[1] == raw, "lp206_written")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("compute", choices=lp.cpu.COMPUTE)
    parser.add_argument("outer")
    parser.add_argument("inner")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(
            run(
                args.root,
                args.binary,
                args.compute,
                args.outer,
                args.inner,
                args.verify,
            )
        )
    except (Invalid, *BAD, RuntimeError, OSError, ImportError, BufferError):
        print("lp206_compare_invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
