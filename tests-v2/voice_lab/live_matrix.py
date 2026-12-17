"""BA14-M. Run only TR1 on the complete, authenticated synthetic replay."""

import itertools
import os
from pathlib import Path
import re
import resource
import subprocess
import sys

import boundary_proof as proof
import bridge_admission_inputs as ba
import experiment as exp
import live_choices
import live_consistency as repeat
import live_effects as effects
import live_report as report
import profile_execute as executor
import profile_stage as stage
import transition_score as tr
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from live_admission import ARMS
from live_inputs import PASSES
from rebind_reads import same


AUDIT = "ba14-rc51ba14r3.json"
PIN = "1d60baa6bc73b8fa4acf3509c6136a93722d48f156cdda5c1addd3bedb09e24f"
READER = "80d1ba3fe53087979c0e2281c663eeb96e25de0f"
BRAIN = {
    "49": "9d8c375f5f6b80a0f26767772f9ebe6974cb0c1e",
    "50": "4af7fe0d2f74095e28ba4170461b92f37707d49c",
}
PLAN = "2b8aeb29aa55560160ae644b4a89df12bff28bc475d2fd53a169ef632fcf0070"
REPORT = "index.json"


def _brain(path, commit):
    def git(*args):
        return subprocess.run(
            ("git", *args),
            cwd=path,
            env=executor._environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=20,
        ).stdout

    require(
        commit in BRAIN.values()
        and path == path.resolve(strict=True)
        and git("rev-parse", "--show-toplevel") == os.fsencode(path) + b"\n"
        and git("rev-parse", "--verify", "HEAD") == commit.encode() + b"\n"
        and not git("status", "--porcelain", "--untracked-files=all"),
        "matrix_brain",
    )


def _source():
    require(exp.digest(exp.LAB / "LIVE_MATRIX.md") == PLAN, "matrix_plan")
    return dict(**stage.tape.source(), matrix_plan=PLAN)


def _column(rows, events):
    slots = [(key, clip) for key, event in events.items() for clip in event["clips"]]
    require(len(rows) == len(slots) > 0, "matrix_slots")
    updated = []
    for (key, clip), row in zip(slots, rows, strict=True):
        require(
            row["id"] == key
            and same(row["clip"], 0)
            and type(row["shadow_ms"]) is int
            and type(clip["shadow_ms"]) is int
            and clip["shadow_ms"] >= 0,
            "matrix_slot",
        )
        # The ASR never consumes or predicts the verifier's processing
        # time. Each new receipt must nonetheless describe its own event.
        copy = row | dict(shadow_ms=clip["shadow_ms"])
        ba._read(copy, events[key], clip)
        updated.append(copy)
    return updated


def columns(root):
    """Authenticate every arm before invoking any mock. Keep controls and misses."""
    stage.private(root, folder=True)
    base = stage.record(stage.locked(root / AUDIT, PIN), "matrix_audit")
    bound = report.sources(root)
    require(
        base["source"]["git"] == READER
        and base["synthetic_only"] is True
        and base["independent_validation"] is False
        and base["production_authorized_by_report"] is False
        and base["replay_seal"] == report.SEAL
        and same(base["source"], bound["source"] | dict(git=READER))
        and all(same(base[k], bound[k]) for k in ("native", "cache_parity", "replay")),
        "matrix_inputs",
    )
    stats, streams, _ = report.streams(root, bound)
    require(same(stats, base["capture"]), "matrix_capture")
    cases, readings, pins = live_choices.load(root, streams)
    require(same(pins, base["mapped_inputs"]), "matrix_reads")
    batches = {}
    for split in ba.GRID:
        rows = {a: _column(readings[split][a], streams[split][a]) for a in ARMS}
        require(
            same(
                {a: len(group) for a, group in rows.items()}, base["mapped_asr"][split]
            ),
            "matrix_count",
        )
        batches[split] = (cases[split], streams[split], rows)
    return batches, base["blockers"]["union"]


def order():
    grid = list(itertools.product(tr.INITIALS, proof.MODES, ARMS))
    require(
        len(set(grid)) == len(grid) == 36 and PASSES == ("forward", "reverse"),
        "matrix_order",
    )
    return [
        (label, i, m, a)
        for label, items in zip(PASSES, (grid, reversed(grid)), strict=True)
        for i, m, a in items
    ]


def _files(grid):
    return {a: f"input-{a}.jsonl" for a in ARMS}, {
        k: "-".join(k) + ".jsonl" for k in grid
    }


def _content(reads):
    return b"".join(map(encode, reads))


def _stage(folder, batch, brain, commit):
    cols = {a: _content(batch[2][a]) for a in ARMS}
    grid = order()
    files, outputs = _files(grid)
    for arm, body in cols.items():
        publish(folder / files[arm], body)
    sealed = {}
    for index, key in enumerate(grid, 1):
        _, initial, mode, arm = key
        src = folder / files[arm]
        dest = folder / outputs[key]
        require(
            stage.locked(src) == cols[arm] and not os.path.lexists(dest),
            "matrix_target",
        )
        _brain(brain, commit)
        executor.trial(brain, src, dest, initial, mode)
        require(stage.locked(src) == cols[arm], "matrix_changed")
        raw = stage.locked(dest)
        repeat.checked(cols[arm], raw, initial, mode)
        sealed[dest.name] = sha(raw)
        if index % 12 == 0:
            print("ba14_mock", index, file=sys.stderr, flush=True)
    _brain(brain, commit)
    return sealed


def _compare(batch, files):
    cases, events, reads = batch
    repeated = {}
    results = {}
    divergent = 0
    blockers = set()
    for initial, mode in itertools.product(tr.INITIALS, proof.MODES):
        timings = {}
        columns = {p: {} for p in PASSES}
        for arm in ARMS:
            body = _content(reads[arm])
            pair = []
            for p in PASSES:
                raw = files[p, initial, mode, arm]
                pair.append(raw)
                columns[p][arm] = repeat.checked(body, raw, initial, mode)
            times = repeat.compare(body, *pair, initial, mode)
            divergent += times["divergent"]
            timings[arm] = times
        repeated.setdefault(initial, {})[mode] = timings
        measurements = {}
        for label in PASSES:
            table = effects.summarize(
                cases, events, reads, columns[label], initial=initial, profile=mode
            )
            require(
                table["production_authorized_by_report"] is False
                and table["independent_validation"] is False
                and table["synthetic_only"] is True
                and table["physical_actions_measured"] is False,
                "matrix_scope",
            )
            measurements[label] = table
            blockers.update(table["paired"]["veto_vs_current"]["blocked_by"])
        if same(measurements["forward"], measurements["reverse"]):
            measurements["reverse"] = None
        else:
            blockers.add("repeat_score")
        results.setdefault(initial, {})[mode] = measurements
    if divergent:
        blockers.add("repeat_receipt")
    return dict(
        repeated=repeated,
        divergent=divergent,
        measurements=results,
        reverse_null_means_identical=True,
        blocked_by=sorted(blockers),
    )


def inspect(folder, batch, commit, split, prior, source, seals):
    """Verify the schedule even if every receipt ultimately leads to a rejection."""
    grid = order()
    cols, files = _files(grid)
    names = set(cols.values()) | set(files.values())
    require(
        len(names) == 75
        and set(seals) == set(files.values())
        and {p.name for p in folder.iterdir()} - {REPORT} == names,
        "matrix_files",
    )
    inputs = {}
    for a, label in cols.items():
        data = stage.locked(folder / label)
        require(data == _content(batch[2][a]), "matrix_column")
        inputs[label] = sha(data)
    outputs = {k: stage.locked(folder / n, seals[n]) for k, n in files.items()}
    results = _compare(batch, outputs)
    central = results["measurements"]["on_off"]["silent"]["forward"]["arms"]
    if (
        split in ("tune", "holdout")
        and central["veto"]["requests"]["first_full_hit"]
        <= central["current"]["requests"]["first_full_hit"]
    ):
        results["blocked_by"] = sorted({*results["blocked_by"], "no_primary_gain"})
    return encode(
        dict(
            schema="nexa-synthetic-live-matrix-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            source=source,
            brain=commit,
            split=split,
            capture_report=PIN,
            prior_blockers=prior,
            input_sha256=inputs,
            output_sha256=seals,
            schedule=list(files.values()),
            outcome=results,
            blockers=sorted(set(prior) | set(results["blocked_by"])),
        )
    )


def run(root, version, split, *, brain=None, verify=None):
    require(
        version in BRAIN and split in ba.GRID and (brain is None) != (verify is None),
        "matrix_mode",
    )
    stage.private(root, folder=True)
    out = root / f"ba14-house-{version}-{split}"
    commit = BRAIN[version]
    if brain is not None:
        require(not os.path.lexists(out), "matrix_existing")
        _brain(brain, commit)
    else:
        require(
            type(verify) is str and re.fullmatch("[a-f0-9]{64}", verify), "matrix_seal"
        )
        stage.private(out, folder=True)
        previous = stage.locked(out / REPORT, verify)
    source = _source()
    batches, blockers = columns(root)
    batch = batches[split]
    if brain is not None:
        with stage.pending(root, out) as folder:
            seals = _stage(folder, batch, brain, commit)
            data = inspect(folder, batch, commit, split, blockers, source, seals)
            require(same(source, _source()), "matrix_changed")
            publish(folder / REPORT, data)
            require(stage.locked(folder / REPORT) == data, "matrix_write")
    else:
        stored = stage.record(previous, "matrix_index")
        seals = stored["output_sha256"]
        data = inspect(out, batch, commit, split, blockers, source, seals)
        require(previous == data and same(source, _source()), "matrix_replay")
    require(stage.locked(out / REPORT) == data, "matrix_write")
    return sha(data)


def main(argv=None):
    parser = exp.Parser(prog="live_matrix.py", description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("version", choices=BRAIN)
    parser.add_argument("split", choices=ba.GRID)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--brain", type=Path)
    group.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        pin = run(
            args.root, args.version, args.split, brain=args.brain, verify=args.verify
        )
    except Exception:
        print("ba14_matrix_failed", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
