"""OM54. Keep the sealed acquisition and the CPU inference environments separate."""

import os
from pathlib import Path
import re
import subprocess

import experiment as exp
import granite_inputs as inputs
import granite_run as paired
import granite_score as score
import omni_cpu as cpu
import profile_stage as stage
import q17_tape as tape
from experiment import require
from hybrid_run import encode, sha

BOOT = """import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import omni_cpu as reader
raw=reader.worker(Path(sys.argv[2]),sys.argv[3]=="replay",sys.stdin.buffer)
sys.stdout.buffer.write(raw)
"""
PIN = re.compile("[0-9a-f]{64}")


def source():
    src = inputs.source()
    lab = Path(__file__).resolve().parent
    require(
        Path(cpu.__file__).resolve().parent
        == lab
        == Path(inputs.__file__).resolve().parent,
        "om54_path",
    )
    for name in ("omni_cpu.py", "omni_run.py", "OMNI_CTC.md"):
        file = lab / name
        rel = file.relative_to(lab.parents[1]).as_posix()
        base = ["git", "-C", str(lab.parents[1])]
        require(
            file.is_file()
            and not file.is_symlink()
            and exp.version([*base, "hash-object", "--", rel])
            == exp.version([*base, "rev-parse", src["analysis"] + ":" + rel]),
            "om54_file",
        )
        src["files"][name] = exp.digest(file)
    require(src["files"]["OMNI_CTC.md"] == cpu.PLAN, "om54_plan")
    return src


def wire(bank):
    pairs = list(zip(bank.keys, bank.pcm, strict=True))
    header = encode([(key, len(wav)) for key, wav in pairs])
    require(sha(header) == cpu.ORDER, "om54_schedule")
    require(
        all(
            wav.ndim == 1 and wav.dtype.str == "<f4" and sha(wav) == key
            for key, wav in pairs
        ),
        "om54_signal",
    )
    return b"".join([header, *(w.tobytes() for _, w in pairs)])


def isolated(root, bank, replay):
    # Send only the pinned synthetic signals. No shared imports, cache or credentials.
    command = [
        str(root / "omni54-cpu/bin/python"),
        "-BIs",
        "-c",
        BOOT,
        str(Path(__file__).resolve().parent),
        str(root),
        "collect" if replay is None else "replay",
    ]
    run = subprocess.run(
        command,
        cwd=root / "omni54-home",
        env=cpu.environment(root),
        input=wire(bank) + (replay or b""),
        stdout=subprocess.PIPE,
        check=True,
        timeout=2700,
    )
    require(
        0 < len(run.stdout) <= stage.LIMIT and (replay is None or run.stdout == replay),
        "om54_echo",
    )
    return run.stdout


def blockers(reports):
    reasons = set()
    for report in reports:
        for arm, sections in report["arms"].items():
            for name in ("requests", "off_literal"):
                exact = sections[name]["paired"]["delivered"]["exact"]
                if exact["lost"]:
                    reasons.add("lost_request")
                if arm == "current" and exact["gained"] <= exact["lost"]:
                    reasons.add("no_gain_" + name)
                direction = sections[name]["lexical_direction"]["paired"]
                if any(r["gained"] for r in direction.values()):
                    reasons.add("new_direction_error")
            risks = sections["controls"]["paired"]["delivered"]
            if any(
                risks[k]["gained"]
                for k in (
                    "initial_nexa_without_address",
                    "lexical_risk",
                    "lost_no",
                    "lost_cancela",
                    "lost_both",
                )
            ):
                reasons.add("new_control_exposure")
    return reasons


def compare(bank, data):
    # The child replays every token vector against the official decoder in
    # granite_run.validate. Bind each result back to its original delivery.
    cases, runs, tables = bank.batch
    groups, columns = score._prepare(cases, runs, tables)
    n = len(bank.keys)
    require(len(data["records"]) == 2 * n, "om54_length")
    passes, reports, costs = {}, {}, {}
    for j, order in enumerate(tape.PASSES):
        rows = {}
        for pos, i in enumerate(tape.ordering(n, order)):
            row = data["records"][j * n + pos]
            require(
                row["order"] == order
                and row["signal"] == bank.keys[i]
                and type(row["index"]) is int
                and row["index"] == i
                and type(row["position"]) is int
                and row["position"] == pos,
                "om54_record",
            )
            rows[i] = row
        passes[order] = rows
        candidates = {
            a: {k: rows[i]["text"] for k, i in slots.items()}
            for a, slots in bank.slots.items()
        }
        reports[order] = score._report(
            cases,
            runs,
            groups,
            columns,
            candidates,
            kind="omni",
            schema="nexa-omni-paired-score-v1",
            lexical=True,
        )
        require(reports[order]["distinct_intervals"] == n, "om54_intervals")
        costs[order] = paired.costs(rows)
    first, second = passes.values()
    divergent = {
        k: sum(first[i][k] != second[i][k] for i in first)
        for k in ("status", "tokens", "text")
    }
    reasons = set(bank.prior) | blockers(reports.values())
    if any(divergent.values()):
        reasons.add("different_passes")
    if any(m["errors"] for m in costs.values()):
        reasons.add("inference_error")
    return dict(
        divergent=divergent,
        costs=costs,
        blockers=sorted(reasons),
        comparisons={k: sha(encode(v)) for k, v in reports.items()},
        primary=reports["forward"],
    )


def execute(root, label, verify=None):
    stage.private(root, folder=True)
    require(
        type(label) is str and re.fullmatch(r"om54-[a-z0-9]{1,24}", label), "om54_label"
    )
    folder = root / label
    require(
        (verify is None and not os.path.lexists(folder))
        or (type(verify) is str and PIN.fullmatch(verify)),
        "om54_new",
    )
    origin = source()
    config = cpu.contract(root)
    bank = inputs.inventory(root)
    previous = None if verify is None else paired.read(root, folder, verify)[1]
    raw = isolated(root, bank, previous)
    data = stage.record(raw, "om54_result")
    require(raw == encode(data), "om54_format")
    body = encode(
        dict(
            schema="nexa-omni-paired-readings-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            source=origin,
            inputs=bank.identity(),
            config=config,
            load=data["load"],
            readings_sha256=sha(raw),
            **compare(bank, data),
        )
    )
    require(config == cpu.contract(root) and origin == source(), "om54_source_changed")
    pin = sha(body)
    # The decoder and the sealed acquisition live in different processes.
    # Reopen the original evidence after either operation, including replay.
    require(inputs.inventory(root).identity() == bank.identity(), "om54_inputs_changed")
    if verify is None:
        stage.store_new(root, folder, {paired.REPORT: body, paired.ROWS: raw})
    else:
        require(pin == verify, "om54_pin")
    require(paired.read(root, folder, pin) == (body, raw), "om54_written")
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    parser = exp.Parser(allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    opts = parser.parse_args()
    print(execute(opts.root, opts.label, opts.verify))
