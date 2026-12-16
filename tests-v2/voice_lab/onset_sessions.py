"""LP5. Rebuild all simulated sessions for sealed double publications only."""

from __future__ import annotations

import sys
from collections import Counter
from itertools import product
from pathlib import Path

import experiment as exp
import onset_reads as r
import onset_session_score as score
import session_brain as brain
import session_receipts as receipts
from experiment import require
from verifier_io import checked, encode, save, sha

READ_SOURCE = "81fa4076f6e965418fde5e0b90e024bb493ae0f2"
READS = "3dda900afe8f412dacb8177febf24265b1106220a8371d5e826a3b39581bd686"
REPORT = "1987937ad8d39aea52bf1c5e1fb9a25857f4bf4cf4d01b433381266be00ddf59"
SCHEMA = "nexa-synthetic-lp5-v1"
PROFILES = {"silent": None, "turn_off": "turn_off", "turn_on": "turn_on"}
ARMS = ("single", "repeat")


def source():
    current = brain.source()
    files = [
        exp.ROOT / "crates/nexa-brain/tests/voice_lab/session/onset.rs",
        exp.ROOT / "crates/nexa-brain/tests/voice_lab/session/tests/onset.rs",
        *[
            exp.LAB / name
            for name in (
                "onset_reads.py",
                "onset_sessions.py",
                "onset_session_score.py",
                "ONSET_READS.md",
                "ONSET_SESSIONS.md",
                "ONSET_SESSION_SCORE.md",
                "bridge_proof_inputs.py",
                "late_pressure_inputs.py",
                "late_pressure_verify.py",
                "verifier_io.py",
                "phase_repeat_inputs.py",
            )
        ],
    ]
    current["runners"].update(
        {str(p.relative_to(exp.ROOT)): exp.digest(p) for p in files}
    )
    require(current["dirty"] is False, "lp5_dirty")
    return current


def load_reads(directory):
    (report,) = checked(directory / "reads.json", REPORT)
    expected = dict(r.source(), git=READ_SOURCE)
    require(
        report["schema"] == "nexa-synthetic-lp5-r-v1"
        and report["rows"] == READS
        and report["weights"] == r.fa.WEIGHTS
        and report["a"] == r.A[1]
        and report["b"] == r.B[1]
        and report["plan"] == r.PLAN
        and report["sessions"] == 37
        and encode(report["source"]) == encode(expected)
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False,
        "lp5_report",
    )
    return checked(directory / "first.jsonl", READS)


def verify_rows(cases, clips, rows):
    slots = [(key, i) for key in cases for i in (0, 1)]
    require(list(clips) == slots and len(rows) == len(slots) == 74, "lp5_size")
    for k, row in zip(slots, rows, strict=True):
        meta, raw = clips[k]
        (read,) = row["reads"]
        require(
            encode(row) == encode(dict(meta, reads=[r.first(read)]))
            and sha(raw) == row["paired_source"]["pcm"],
            "lp5_input",
        )
    gaps = Counter(
        b["start"] - a["end"] for a, b in zip(rows[::2], rows[1::2], strict=True)
    )
    require(
        gaps == {0: 35, 33280: 2}
        and len({v["paired_source"]["pcm"] for v in rows}) == 67
        and [i for i, v in enumerate(rows) if v["leading_speech_cut"]] == [27, 29],
        "lp5_geometry",
    )


def decisions(rows, tails):
    require(len(tails) == 2 and all(t in r.TAILS for t in tails), "lp5_tail")
    result = {
        (row["id"], row["clip"]): dict(row, command_tail=tails[row["clip"]])
        for row in rows
    }
    require(len(result) == len(rows) == 74, "lp5_rows")
    return result


def simulate(run, path, dest, table, profile, arm, executing):
    digest = run["artifacts"][path.name]
    require(
        exp.digest(path) == digest
        and not path.is_symlink()
        and arm in ARMS
        and profile in PROFILES,
        "lp5_arguments",
    )
    suggestion = PROFILES[profile]
    if executing:
        env = dict(
            NEXA_LAB_DECISIONS=str(path),
            NEXA_LAB_RECEIPTS=str(dest),
            NEXA_LAB_POLICY="onset",
            NEXA_LAB_TREATMENT=arm,
            NEXA_LAB_CONCURRENCY=str(brain.CONCURRENCY),
        )
        if suggestion is not None:
            env["NEXA_LAB_SUGGESTION"] = suggestion
        cmd = [
            "cargo",
            "test",
            "--locked",
            "--offline",
            "-p",
            "nexa-brain",
            "--test",
            "voice_lab",
            "--",
            "--ignored",
            "--exact",
            brain.RUST,
        ]
        exp.stage(run, brain.RUST, cmd, dest, env)
    else:
        require(
            dest.is_file()
            and not dest.is_symlink()
            and dest.stat().st_size < 32 * 2**20,
            "lp5_receipt",
        )
        run["artifacts"][dest.name] = exp.digest(dest)
    main, replays = receipts.load(dest, table, digest, suggestion, "onset", arm)
    require(
        exp.digest(path) == digest
        and exp.digest(dest) == run["artifacts"][dest.name]
        and len(main) == 74
        and len(replays) == (74 if arm == "repeat" else 0),
        "lp5_receipts",
    )
    return main, replays


def compare(work, cases, rows, executing):
    audit = {"artifacts": {}, "steps": []}
    grid = {}
    for a, b in product(r.TAILS, repeat=2):
        key = f"{a}-{b}"
        table = decisions(rows, (a, b))
        path = work / (key + ".decisions.jsonl")
        data = b"".join(map(encode, table.values()))
        if executing:
            save(path, data)
        require(
            path.is_file() and not path.is_symlink() and exp.digest(path) == sha(data),
            "lp5_decisions",
        )
        audit["artifacts"][path.name] = sha(data)
        for profile, arm in product(PROFILES, ARMS):
            cell = f"{key}-{profile}-{arm}"
            dest = work / (cell + ".receipts.jsonl")
            main, replays = simulate(audit, path, dest, table, profile, arm, executing)
            grid[cell] = score.summarize(cases, table, main, replays)
        print("checked", a, b, len(grid), flush=True)
    require(
        len(grid) == 54
        and len(audit["artifacts"]) == 63
        and len(audit["steps"]) == (54 if executing else 0),
        "lp5_grid",
    )
    return grid, audit["artifacts"]


def run(args):
    root = args.root
    out = args.output
    executing = args.verify is None
    require(
        root == exp.outside(root)
        and all(
            t == exp.outside(t) and t.parent == root and t.name.startswith("lp5-")
            for t in (args.reads, out)
        )
        and args.reads != out
        and args.reads.is_dir()
        and (not out.exists() if executing else out.is_dir()),
        "lp5_directories",
    )
    before = source()
    rows = load_reads(args.reads)
    cases, clips = r.restore(root, args.plan, args.a, args.b)
    verify_rows(cases, clips, rows)
    if executing:
        out.mkdir(mode=0o700)
    grid, artifacts = compare(out, cases, rows, executing)
    require(
        load_reads(args.reads) == rows
        and before == source()
        and all(
            not (out / p).is_symlink() and exp.digest(out / p) == v
            for p, v in artifacts.items()
        )
        and all(
            not path.is_symlink() and exp.digest(path) == pin
            for path, pin in ((args.plan, r.PLAN), (args.a, r.A[1]), (args.b, r.B[1]))
        ),
        "lp5_modified",
    )
    report = dict(
        schema=SCHEMA,
        source=before,
        synthetic_only=True,
        production_authorized_by_report=False,
        plan=r.PLAN,
        a=r.A[1],
        b=r.B[1],
        reads=READS,
        report=REPORT,
        profiles=PROFILES,
        tails=list(r.TAILS),
        arms=list(ARMS),
        per_cell=dict(sessions=37, deliveries=74, waves=30),
        concurrency=brain.CONCURRENCY,
        artifacts=artifacts,
        grid=grid,
    )
    data = encode(report)
    target = out / "results.json"
    if executing:
        save(target, data)
    else:
        require(
            target.is_file()
            and not target.is_symlink()
            and sha(data) == args.verify == exp.digest(target),
            "lp5_reproduction",
        )
    require(
        {p.name for p in out.iterdir()} == set(artifacts) | {target.name}, "lp5_outputs"
    )
    print(sha(data))


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    for name in ("root", "plan", "a", "b", "reads", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verify")
    try:
        run(parser.parse_args(argv))
    except Exception:
        print("lp5_simulation_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
