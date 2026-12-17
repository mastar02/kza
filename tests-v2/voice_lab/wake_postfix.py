"""WE5. Bind two native synthetic passes to a single BA15 evaluation."""

import json
import os
from pathlib import Path
import re
import sys

import addressed_inputs as bank
import addressed_run as acquisition
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
import profile_stage as stage
import wake_postfix_events as events

PLAN = "e503bc286f384cf680095bb7bc1c895fe4ef7b216dd42f240bd98dab7ef78a43"
NATIVE = "a5f7e27d8341c773257bdc0a570da0616065fa3c"
REPLAY = "d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb"
PIN = re.compile("[a-f0-9]{64}")
RUST = "crates/nexa-audiod/tests/"
PRODUCERS = (
    RUST + "wake_postfix.rs",
    RUST + "voice_lab/wake_postfix.rs",
    RUST + "voice_lab/wake_postfix/bank.rs",
)
ANALYSIS = (
    "WAKE_POSTFIX.md",
    "wake_postfix.py",
    "wake_postfix_events.py",
    "addressed_inputs.py",
    "addressed_run.py",
    "phase_repeat_inputs.py",
    "profile_stage.py",
    "rearm_proof_inputs.py",
    "hybrid_run.py",
    "live_cache.py",
)


def source():
    record = exp.source()
    require(
        Path(__file__).resolve().parent == exp.LAB
        and Path(events.__file__).resolve().parent == exp.LAB,
        "we5_location",
    )
    for name in (*PRODUCERS, *("tests-v2/voice_lab/" + n for n in ANALYSIS)):
        path = exp.ROOT / name
        commit = NATIVE if name in PRODUCERS else record["git"]
        require(
            path.is_file()
            and not path.is_symlink()
            and exp.version(["git", "hash-object", "--", name])
            == exp.version(["git", "rev-parse", commit + ":" + name]),
            "we5_origin",
        )
        record["runners"][name] = exp.digest(path)
    require(record["runners"]["tests-v2/voice_lab/WAKE_POSTFIX.md"] == PLAN, "we5_plan")
    return dict(**record, producer=NATIVE)


def rows(forward, reverse, cases):
    """Require byte equality before parsing. True does not stand for integer 1."""

    def lines(raw):
        require(
            type(raw) is bytes
            and len(raw) <= stage.LIMIT
            and raw.endswith(b"\n")
            and raw.count(b"\n") == len(cases),
            "we5_size",
        )
        return raw[:-1].split(b"\n")

    left, right = lines(forward), lines(reverse)
    require(left == right[::-1], "we5_parity")
    for key, raw in zip(cases, left, strict=True):
        require(0 < len(raw) <= 32768 and raw.isascii(), "we5_line")
        row = parse(raw)
        require(
            row.get("id") == key
            and json.dumps(row, separators=(",", ":"), allow_nan=False).encode() == raw,
            "we5_order",
        )
        yield key, row


def inventory(root):
    cases, runs, ctx = bank.load(root, acquisition.NATIVE, acquisition._spec(REPLAY))
    require(ctx["frames"] == 143349 and len(cases) == 1152, "we5_grid")
    return cases, runs["current"], ctx["seals"]


def analyze(root, data, forward, reverse):
    cases, current, seals = data
    archive = bank.cache._archive(
        root / bank.NATIVE, bank.BANK + ".json", seals["cache"]
    )
    waves = {}
    for record, (key, row) in zip(
        archive["waves"], rows(forward, reverse, cases), strict=True
    ):
        case = cases[key]
        wav = bank.cache.read(root / bank.BANK, key + ".wav", case["sha256"])
        waves[key] = events.validate(row, case, current[key], record, wav[44:])
    return events.summarize(waves)


def execute(root, label, forward, reverse, verify=None):
    require(
        re.fullmatch("[a-z0-9]{1,24}", label)
        and all(PIN.fullmatch(p) for p in (forward, reverse))
        and forward != reverse
        and (verify is None or PIN.fullmatch(verify)),
        "we5_args",
    )
    stage.private(root, folder=True)
    out = root / ("we5-score-" + label)
    if verify is None:
        require(not os.path.lexists(out), "we5_exists")
    else:
        stage.private(out, folder=True)
        stage.locked(out / "index.json", verify)
    pins = dict(forward=forward, reverse=reverse)
    paths = {k: root / f"we5-{label}-{k}.jsonl" for k in pins}
    origin = source()
    traces = {k: stage.locked(path, pins[k]) for k, path in paths.items()}
    data = inventory(root)
    summary = analyze(root, data, **traces)
    report = encode(
        dict(
            schema="nexa-synthetic-wake-postfix-v1",
            source=origin,
            traces=pins,
            inputs=data[2],
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            detection_measured=False,
            acoustic_crossings_measured=True,
            summary=summary,
        )
    )
    seal = sha(report)
    require(inventory(root) == data and source() == origin, "we5_changed")
    for direction, path in paths.items():
        stage.locked(path, pins[direction])
    if verify is None:
        stage.store_new(root, out, {"index.json": report})
    else:
        require(verify == seal, "we5_verify")
    before = stage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {"index.json"}
        and stage.locked(out / "index.json", seal) == report
        and before.st_ctime_ns == stage.private(out, folder=True).st_ctime_ns,
        "we5_report",
    )
    return seal


class Parser(exp.Parser):
    def error(self, message):
        raise exp.Invalid("we5_args")


def main(argv):
    os.umask(0o077)
    try:
        parser = Parser(allow_abbrev=False, add_help=False)
        parser.add_argument("root", type=Path)
        parser.add_argument("label")
        parser.add_argument("forward")
        parser.add_argument("reverse")
        parser.add_argument("--verify")
        print(execute(**vars(parser.parse_args(argv))))
        return 0
    except (Exception, SystemExit):
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
