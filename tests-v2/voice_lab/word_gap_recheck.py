"""Recalcular en CPU cada frontera y abstención sin volver a transcribir."""

import json
import os
import signal
import sys
from pathlib import Path

import experiment as exp
import phase_repeat_inputs as inventory
import word_gap as lab
import word_gap_inputs as inputs
import word_gap_score as score
import word_gap_signal as audio
from experiment import require
from nbest import fingerprint


def split_check(path, split, reference, engine, pin, saved):
    require(
        not path.is_symlink()
        and exp.outside(path).is_file()
        and exp.digest(path) == saved["views_sha256"],
        "changed_split",
    )
    entries, expected, _, cases = reference
    rows = []
    treated = 0
    with path.open(encoding="utf8") as stream:
        for i, (line, (item, pcm), ref) in enumerate(
            zip(stream, entries(), expected, strict=True)
        ):
            row = inventory.parse(line)
            require(
                row.pop("row_sha256") == fingerprint(row)
                and fingerprint(item) == fingerprint(ref),
                "row_changed",
            )
            require(
                fingerprint(engine(pcm)) == fingerprint(row["boundary"]),
                "placement_not_reproducible",
            )
            lab.verify(row, split, i, treated, ref, pcm, pin)
            rows.append(row)
            treated += row["boundary"]["reason"] == "insert"
    require(
        len(rows) == inventory.COUNTS[split]
        and exp.digest(path) == saved["views_sha256"],
        "incomplete_split",
    )
    checked = dict(
        views_sha256=saved["views_sha256"],
        gpu_sample_max_mib=saved["gpu_sample_max_mib"],
        decodes=len(rows) + 2 * treated,
        **score.summarize(rows, cases),
    )
    require(fingerprint(checked) == fingerprint(saved), "changed_summary")
    return checked


def check(args, progress):
    require(
        args.run.name == "run.json" and not args.run.parent.is_symlink(), "wrong_report"
    )
    saved = inventory.checked(args.run, args.sha256)
    require(
        saved["schema"] == lab.SCHEMA
        and saved["state"] == "complete"
        and saved["stage"] == "done"
        and saved["scope"] == "synthetic_recognition_only"
        and saved["actions_measured"] is False
        and saved["production_authorized_by_report"] is False
        and saved["splits"].keys() == inventory.COUNTS.keys(),
        "wrong_report",
    )
    refs, _, ipa, metadata, stamps = inputs.catalog(args, progress)
    progress["stage"] = "load_ipa"
    info = {}
    engine = audio.Engine(ipa, info)
    pin = fingerprint(dict(metadata, recipe=lab.RECIPE, ipa=info))
    require(
        pin == saved["protocol_sha256"] == fingerprint(saved["protocol"]),
        "different_protocol",
    )
    checked = {}
    for s in inventory.COUNTS:
        progress["stage"] = s
        checked[s] = split_check(
            args.run.with_name(s + ".jsonl"),
            s,
            refs[s],
            engine,
            pin,
            saved["splits"][s],
        )
    _, _, _, after, final_stamps = inputs.catalog(args, progress)
    progress["stage"] = "verification"
    status = score.eligibility(checked)
    require(
        stamps == final_stamps
        and fingerprint(after) == fingerprint(metadata)
        and exp.digest(args.run) == args.sha256
        and fingerprint(status) == fingerprint(saved["eligibility"]),
        "changed_decision",
    )
    return dict(
        state="verified",
        rows=sum(v["rows"] for v in checked.values()),
        inserted={
            k: v["coverage"]["groups"]["all"]["inserted"] for k, v in checked.items()
        },
        merits_further_testing=status["merits_further_testing"],
        actions_measured=False,
        production_authorized_by_report=False,
    )


def main(argv=None):
    parser = lab.arguments(__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args(argv)
    original = os.environ.copy()
    progress = {"stage": "report"}
    try:
        env = exp.environment()
        os.environ.clear()
        os.environ.update(env)
        result = check(args, progress)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (Exception, KeyboardInterrupt):
        print("error", progress["stage"], file=sys.stderr)
        return 2
    finally:
        os.environ.clear()
        os.environ.update(original)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
