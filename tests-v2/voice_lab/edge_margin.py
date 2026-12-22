"""LP206. Acquire or verify six synthetic CPU columns for two fixed margins."""

import os
from pathlib import Path
import sys

import edge_middle as crop
import edge_reads as lp
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
from voice_design_capture import BAD

PLAN = "b7b88bc1ebef7d1ae495da1a2e6a7fd1af339d41633cda562e2392bbfed47a8c"
GRID = "e2c6ee76c187260fedac9cfb78e6f98d54724014802d5df759fbae9f2dd19498"
FRAMES = {"current": 1, "candidate": 2}
NAMES = tuple(f"{o}-{a}" for o, a in lp.reader.SCHEDULE)


def _source(root, binary, compute):
    require(type(compute) is str and compute in lp.cpu.COMPUTE, "lp206_compute")
    original, source = lp._source(root, binary, compute)
    here = lp.bank.replay.LAB
    paths = {
        "EDGE_MARGIN.md": here / "EDGE_MARGIN.md",
        "edge_margin.py": Path(__file__),
        "edge_middle.py": Path(crop.__file__),
    }
    require(
        crop.bank is lp.bank
        and crop.selector is lp.bank.selector
        and crop.FRAME == 1280
        and lp.cpu.SCHEDULE == lp.reader.SCHEDULE
        and tuple(f"{o}-{a}" for o, a in lp.cpu.SCHEDULE) == NAMES
        and all(p == p.resolve(strict=True) == here / k for k, p in paths.items()),
        "lp206_scope",
    )
    stamps = exp.stamps(paths)
    files = {k: exp.digest(p) for k, p in paths.items()}
    require(
        files["EDGE_MARGIN.md"] == PLAN and stamps == exp.stamps(paths), "lp206_plan"
    )
    return (original, stamps), source, files


def _check(data, pin):
    groups, pcm, grid = data
    require(
        sha(encode(grid)) == pin
        and encode(lp.bank.fingerprint(groups, pcm)) == encode(grid),
        "lp206_grid",
    )


def inventory(root):
    outer = lp.bank.inventory(root)
    _check(outer, lp.GRID)
    inner = crop.middle(*outer)
    _check(inner, GRID)
    _check(outer, lp.GRID)
    for suite, rows in outer[0].items():
        others = inner[0][suite]
        require(len(rows) == len(others), "lp206_length")
        for (i, slot, tags, ends), (j, paired, labels, spans) in zip(
            rows, others, strict=True
        ):
            left = ends["current"]
            require(
                i == j
                and paired is slot
                and labels == tags
                and left["end"] == ends["candidate"]["end"]
                and left["start"] - ends["candidate"]["start"] == 3 * crop.FRAME
                and all(
                    spans[k]["start"] == left["start"] - n * crop.FRAME
                    and spans[k]["end"] == left["end"]
                    for k, n in FRAMES.items()
                ),
                "lp206_geometry",
            )
    return outer, inner


def _header(source, files, grid):
    return dict(
        **lp.FLAGS,
        experiment="lp206",
        acquisition_only=True,
        native_output=False,
        added_frames=FRAMES,
        outer_inventory_sha256=lp.GRID,
        modules=files,
        source=source,
        inventory=grid,
    )


def _pins(raw):
    pins = lp.cpu._field(raw, "seals")
    require(
        type(pins) is dict and pins.keys() == set(NAMES) and len(NAMES) == 6,
        "lp206_pins",
    )
    return tuple(lp.reader.bank._pin(pins[k]) for k in NAMES)


def _collect(root, folder, header, pcm, prefix):
    tapes, loads, peaks, seals = lp.cpu._traverse(root, header, pcm, folder, prefix)
    cost = lp.cpu.cost.report(pcm, tapes, loads)
    raw = encode(
        dict(
            schema="nexa-synthetic-lp206-columns-v1",
            **header,
            seals=seals,
            process_peak_kib=peaks,
            rss_scope="cumulative_process_peak_at_read_in_acquiring_process",
            cost=cost,
        )
    )
    lp.cpu._check_files(folder, seals)
    return raw, tapes, cost


def run(root, binary, compute, verify=None, prefix=()):
    require(
        type(prefix) is tuple
        and len(prefix) <= len(NAMES)
        and not (prefix and verify is not None),
        "lp206_args",
    )
    start = _source(root, binary, compute)
    folder = root / ("lp206-" + compute)
    sealed = lp.bank.replay.ft97._sealed
    if verify is not None:
        previous = sealed(folder, lp.reader.bank._pin(verify))
        prefix = _pins(previous[1])
    else:
        require(not os.path.lexists(folder), "lp206_exists")
    outer, inner = inventory(root)
    header = _header(start[1], start[2], inner[2])
    raw, _, _ = _collect(root, folder, header, inner[1], prefix)
    _check(outer, lp.GRID)
    _check(inner, GRID)
    require(_source(root, binary, compute) == start, "lp206_source")
    seal = sha(raw)
    if verify is not None:
        require(
            verify == seal and previous == sealed(folder, seal) and previous[1] == raw,
            "lp206_verify",
        )
    else:
        lp.reader.store.store_new(root, folder, {lp.bank.replay.SUMMARY: raw})
        require(sealed(folder, seal)[1] == raw, "lp206_written")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("compute", choices=lp.cpu.COMPUTE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify")
    group.add_argument("--prefix", nargs="+", default=[])
    args = parser.parse_args(argv)
    try:
        print(
            run(args.root, args.binary, args.compute, args.verify, tuple(args.prefix))
        )
    except (Invalid, *BAD, RuntimeError, OSError, ImportError, BufferError):
        print("lp206_invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
