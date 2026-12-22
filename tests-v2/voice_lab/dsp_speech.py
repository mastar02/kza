"""HF211. Read each proposed synthetic interval on all three aligned waves."""

import os
from pathlib import Path
import sys

import dsp_pairs as pairs
import dsp_windows as windows
import edge_reads as lp
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as store
import resume_run as resume
import voice_design_adapter as adapter
from voice_design_capture import BAD

PLAN = "0dbc4f8b97d6a079d21efc45af76038141f9d9c51a245aca41bdeb7aa91baad1"
INDEX = "2b48182baa5500c53c0ad9415694ec244bb6e92aee10a0850a96ef63cec184c0"
MEASURE = "9bbd6498de07f5050d90490b2176b82829ae3ee8272bf758fc4c80baba6a6823"
SELECTION = "74b83d0999c33eb2bc57d3def6308c314294f1c0b8213696770ac9201e19eeed"
GRID = "eb31e2847cdd94108bf41ba775223be8b9ef2dbfd3beaf67125c569b6f859ffd"
FOLDER = "hf208-dsp-recovery"
ORDERS = ("forward", "reverse")
SOURCES = ("native", "bed", "fan")
POLICIES = ("web1", "sp12", "both")
VIEWS = ("raw", "web1", "sp12")
sealed = resume.ft97._sealed


def _snapshot(root, binary, compute):
    require(type(compute) is str and compute in lp.cpu.COMPUTE, "hf211_compute")
    before, origin = lp._source(root, binary, compute)
    here = lp.bank.replay.LAB
    paths = {
        "dsp_speech.py": Path(__file__),
        "dsp_pairs.py": Path(pairs.__file__),
        "dsp_windows.py": Path(windows.__file__),
        "resume_run.py": Path(resume.__file__),
        "DSP_SPEECH.md": here / "DSP_SPEECH.md",
    }
    require(
        resume.ft97 is lp.bank.replay.ft97
        and resume.cs is lp.fixture
        and resume.store is store
        and windows.SOURCES == SOURCES
        and windows.VIEWS == VIEWS
        and windows.POLICIES == POLICIES
        and windows.ORDERS == ORDERS
        and windows.FOLDER == "hf204-dsp"
        and len(windows.SLOTS) == 72
        and all(p == p.resolve(strict=True) == here / k for k, p in paths.items()),
        "hf211_modules",
    )
    stamps = exp.stamps(paths)
    files = {k: exp.digest(p) for k, p in paths.items()}
    state = (
        before,
        stamps,
        adapter._snapshot(root / windows.FOLDER),
        sealed(root / FOLDER, SELECTION)[0],
    )
    require(
        stamps == exp.stamps(paths) and files["DSP_SPEECH.md"] == PLAN, "hf211_plan"
    )
    return state, dict(
        **origin,
        windows=dict(index=INDEX, measure=MEASURE, selection=SELECTION, files=files),
    )


def _load(root):
    raw = sealed(root / FOLDER, SELECTION)[1]
    index = store.locked(root / windows.FOLDER / "index.json", INDEX)
    source = store.record(raw, "hf211_selection")
    bank = store.record(index, "hf211_bank")
    require(
        encode(source) == raw
        and encode(bank) == index
        and source["schema"] == "nexa-synthetic-hf208-v1"
        and source["source"] == MEASURE
        and tuple(source["views"]) == VIEWS
        and tuple(source["policies"]) == POLICIES
        and source["repeated"] is True
        and source["native_output"] is False
        and source["asr_measured"] is False
        and all(
            s["synthetic_only"] is True
            and all(
                s[k] is False
                for k in (
                    "physical_actions_measured",
                    "production_authorized_by_report",
                    "independent_validation",
                )
            )
            for s in (source, bank["recipe"])
        ),
        "hf211_provenance",
    )
    rows = source["rows"]
    pcm = windows.rebuild(root, rows, bank["rows"])
    lengths = []
    for key, x in pcm.items():
        lp.reader.reads._signal(key, x)
        lengths.append((key, x.size))
    require(
        pcm
        and source["distinct"] == len(pcm)
        and source["samples"] == sum(n for _, n in lengths)
        and source["sequence_sha256"] == sha(encode(lengths)),
        "hf211_inventory",
    )
    slots, _, _ = resume._inventory(root, "vd54")
    groups = {s: {p: [] for p in POLICIES} for s in SOURCES}
    for row in rows:
        i, s = row["slot"], row["source"]
        slot = slots[i]
        case, wave, marks = slot
        require(
            wave is not None
            and all(marks[k] == v for k, v in row["marks"].items())
            and (s != "native" or marks["sha256"] == row["waves"]["raw"]),
            "hf211_reference",
        )
        tags = tuple(resume.ft97._groups("vd54", i, slot))
        for policy in POLICIES:
            if policy in row["views"]:
                groups[s][policy].append((i, slot, tags, row["views"][policy]))
    return groups, pcm


def _grid(groups, pcm):
    require(
        tuple(groups) == SOURCES and all(tuple(g) == POLICIES for g in groups.values()),
        "hf211_categories",
    )
    positions = []
    used = set()
    for source, panels in groups.items():
        for policy, items in panels.items():
            prev = -1
            for i, slot, tags, parts in items:
                case, wave, marks = slot
                require(
                    type(i) is int
                    and i > prev
                    and i in windows.SLOTS
                    and set(parts) == set(VIEWS)
                    and tags == tuple(resume.ft97._groups("vd54", i, slot)),
                    "hf211_slot",
                )
                prev = i
                spans = set()
                for arm in VIEWS:
                    p = parts[arm]
                    start, end, key = p["start"], p["end"], p["key"]
                    require(type(key) is str and key in pcm, "hf211_pcm")
                    lp.reader.reads._signal(key, pcm[key])
                    require(
                        type(start) is type(end) is int
                        and 0 <= start < end <= wave.size
                        and 17920 <= end - start == pcm[key].size <= 64000
                        and start % 1280 == end % 640 == 0
                        and p == dict(start=start, end=end, key=key, closed=None),
                        "hf211_span",
                    )
                    spans.add((start, end))
                    used.add(key)
                require(len(spans) == 1, "hf211_alignment")
                positions.append(
                    (
                        source,
                        policy,
                        i,
                        tags,
                        sha(encode(case)),
                        sha(wave),
                        sha(encode(marks)),
                        parts,
                    )
                )
    require(used == pcm.keys() and positions, "hf211_distinct")
    return dict(
        offers=len(positions),
        distinct=len(used),
        positions_sha256=sha(encode(positions)),
        sequence_sha256=sha(encode([(k, v.size) for k, v in pcm.items()])),
    )


def _evaluate(root, binary, groups, pcm, tapes, loads, peaks):
    before = sha(encode((tapes, loads, peaks)))
    cost = lp.cpu.cost.report(pcm, tapes, loads)
    receipts = lp.fixture.prior.link.inspect(
        root, binary, lp.fixture.BINARY, pcm, tapes
    )
    columns = lp.fixture.prior.observer._columns(pcm, tapes, receipts)
    panels = {}
    veto = {arm: bool(c["any_changed"]) for arm, c in cost["stability"].items()}
    for source, policies in groups.items():
        panels[source] = {}
        for policy, items in policies.items():
            by_order = {o: {} for o in ORDERS}
            for order, arm in lp.reader.SCHEDULE:
                rows = tuple(
                    lp._score(item, columns[order][arm], receipts) for item in items
                )
                result = pairs.report(rows)
                veto[arm] |= result["veto"]
                by_order[order][arm] = result
            panels[source][policy] = by_order
    require(before == sha(encode((tapes, loads, peaks))), "hf211_changed")
    return dict(
        panels=panels,
        cost=cost,
        reader_veto=veto,
        veto_any=any(veto.values()),
        process_peak_kib=peaks,
        rss_scope="each_column_cumulative_acquiring_process_peak",
        receipt_sha256=sha(encode(receipts)),
        distinct_texts=len(receipts),
    )


def run(root, binary, compute, verify=None, prefix=()):
    schedule = lp.reader.SCHEDULE
    require(
        type(prefix) is tuple
        and len(prefix) <= len(schedule)
        and not (prefix and verify is not None),
        "hf211_args",
    )
    start = _snapshot(root, binary, compute)
    folder = root / ("hf211-" + compute)
    if verify is not None:
        previous = sealed(folder, lp.reader.bank._pin(verify))
        pins = lp.cpu._field(previous[1], "seals")
        names = tuple(f"{o}-{a}" for o, a in schedule)
        require(type(pins) is dict and pins.keys() == set(names), "hf211_seals")
        prefix = tuple(pins[n] for n in names)
    else:
        require(not os.path.lexists(folder), "hf211_exists")
    prefix = tuple(lp.reader.bank._pin(k) for k in prefix)
    groups, pcm = _load(root)
    grid = _grid(groups, pcm)
    require(sha(encode(grid)) == GRID, "hf211_grid")
    header = dict(
        **lp.cpu.FLAGS,
        experiment="hf211",
        source=start[1],
        inventory=grid,
        results_are_proposals=True,
        native_output=False,
        independent_detectors=False,
    )
    tapes, loads, peaks, seals = lp.cpu._traverse(root, header, pcm, folder, prefix)
    result = _evaluate(root, binary, groups, pcm, tapes, loads, peaks)
    lp.cpu._check_files(folder, seals)
    require(
        _grid(groups, pcm) == grid and _snapshot(root, binary, compute) == start,
        "hf211_recheck",
    )
    raw = encode(
        dict(schema="nexa-synthetic-hf211-v1", **header, seals=seals, **result)
    )
    pin = sha(raw)
    if verify is not None:
        require(
            pin == verify and previous == sealed(folder, pin) and previous[1] == raw,
            "hf211_verify",
        )
    else:
        store.store_new(root, folder, {resume.ft97.SUMMARY: raw})
        require(sealed(folder, pin)[1] == raw, "hf211_written")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("compute", choices=lp.cpu.COMPUTE)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify")
    group.add_argument("--prefix", nargs="+", default=[])
    args = p.parse_args(argv)
    try:
        print(
            run(args.root, args.binary, args.compute, args.verify, tuple(args.prefix))
        )
    except (Invalid, *BAD, RuntimeError, OSError, ImportError, BufferError):
        print("hf211_invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
