"""Q17-P. Recompute aggregate agreement only from both sealed Q17 passes."""

from pathlib import Path
import sys

import experiment as exp
import q17
import q17_cpu as cpu
import q17_tape as tape
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse


PLAN = "929bfa87716e42c56ccbf047b686749797de3a016a18902740f2fb4c1fe78434"
ORIGIN = "72b1adb5b01b8d35bfbd754e1abcfb6b719604112630505622312e28c29c77b1"
TAPE = "614bdbd2cea529296b05c1296b2998042a230d101f0f1199d18906a8c066b9c6"
REPORT = "20c77f3b23300bf4ed5c2ece5bb3b28f42efefd73ab04ff6d6b31419238ed642"
READINGS = "q17-readings-rc47q17r1.json"
REFERENCE = "q17-report-rc47q17r1.json"
TARGET = r"q17-pairs-[a-z0-9]{1,25}\.json"
FROZEN = {
    "q17.py": "015e9aded9ae4ae6f5d0d2503e9ea40a39200e0a6f1cb33279e62af45db5b74f",
    "q17_cpu.py": "287b1f8eee4056ad12ee0e77c64e475bcf9cbfb23f89f88c91633c06a549c3df",
    "q17_inputs.py": "74436ca4ba36eba95a68d79352e408ed75f6745b5d246f2c725085f86e582309",
    "q17_tape.py": "ec2e22078ca5da583a9cc095ec644e1bd6a598b341bde422737c77b5f6ab3d80",
    "q17_score.py": "1e84a9249dbcd93eef12a7b75be8694b605783348c42dd514d32a27be24ebd85",
}


def source():
    require(
        exp.digest(exp.LAB / "Q17_PAIRS.md") == PLAN
        and all(exp.digest(exp.LAB / k) == v for k, v in FROZEN.items()),
        "q17p_code",
    )
    return dict(tape.source(), pairs_plan_sha256=PLAN, acquisition_sha256=ORIGIN)


def inputs(root):
    require(all(tape.PIN.fullmatch(p) for p in (TAPE, REPORT)), "q17p_pins")
    return tuple(
        tape.location(root, root / filename, filename.replace(".", r"\."), pin)
        for filename, pin in ((READINGS, TAPE), (REFERENCE, REPORT))
    )


def stable(records, n):
    require(len(records) == 2 * n and n > 0, "q17p_count")
    columns = []
    for index, (a, b) in enumerate(
        zip(records[:n], reversed(records[n:]), strict=True)
    ):
        require(
            a["index"] == b["index"] == index
            and a["status"] == b["status"] == "ok"
            and a["tokens"]
            and a["tokens"][-1] in cpu.EOS
            and a["tokens"] == b["tokens"]
            and a["text"] == b["text"],
            "q17p_unstable",
        )
        columns.append(a["text"])
    return tuple(columns)


def verify_origin(pair, config, data, processor):
    raw, reference = pair
    origin = parse(raw)["source"]
    require(sha(encode(origin)) == ORIGIN, "q17p_origin")
    report = tape.validation(raw, origin, config, data, processor)
    require(q17.payload(report, data, TAPE) == reference, "q17p_reference")
    return stable(report["records"], len(data.pcm))


def payload(src, rows, texts):
    import q17_pairs_score as score

    return encode(
        dict(
            schema="nexa-q17-pairs-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            inference_executed_by_report=False,
            source=src,
            readings_sha256=TAPE,
            reference_sha256=REPORT,
            signals=len(texts),
            waves=len(rows),
            comparison=score.summarize(rows, texts),
        )
    )


def run(root, model, out, verify=None):
    previous = tape.location(root, out, TARGET, verify)
    src = source()
    pair = inputs(root)
    config = cpu.contract(model)
    data = tape.inventory(root)
    texts = verify_origin(pair, config, data, cpu.processor(model))
    raw = payload(src, data.rows, texts)
    require(
        len(raw) <= tape.LIMIT
        and payload(src, data.rows, texts) == raw
        and inputs(root) == pair
        and cpu.contract(model) == config
        and tape.inventory(root).meta == data.meta
        and source() == src,
        "q17p_drift",
    )
    if verify is None:
        publish(out, raw)
    else:
        require(raw == previous, "q17p_recompute")
    require(tape.location(root, out, TARGET, sha(raw)) == raw, "q17p_output")
    return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("root", "model", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.model, args.out, args.verify))
    except Exception:
        print("q17_pairs_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
