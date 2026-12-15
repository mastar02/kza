"""Contrastar los cuatro informes fijados de origen temporal sin decodificar."""

import json
import sys
from pathlib import Path

import contrast_names as plain
import experiment as exp
import nbest
import rate_views as rate
import time_origin as origin
import time_origin_score as score
from experiment import require

COUNTS = {"tune": 112, "guard": 185, "holdout": 152, "controls": 528}
# Freeze the complete reference, including the original run, manifest,
# read inventory and the ordered neutral inputs, independent of the caller.
REFERENCES = {
    "tune": "8d86eb09c5dbb8c8a72875d242645d3cbb4addcd0b40e51812683e2f09e767d5",
    "guard": "6722f92fc3672b87409a052c76c7389ac0bc59642530dcbd2fb5a00e262c7645",
    "holdout": "741c83fb887542e4a59fbdc0ff5a73a03e1be209a6f1fcee424638424d6ad34d",
    "controls": "6ba00c90d92c21336daa8be580c93ca1b30bee7e170a1dc5285fd7f2b4340039",
}


def check_report(split, path, pin):
    require(not path.is_symlink(), "invalid_reference")
    path = exp.outside(path)
    require(path.name == "run.json" and exp.digest(path) == pin, "invalid_reference")
    run = exp.read_json(path)
    config = run["protocol"]
    baseline = config["reference"]
    opts = vars(plain.decoder_options(None, "plain"))
    del opts["assets"]
    require(
        run["schema"] == origin.SCHEMA
        and run["scope"] == "synthetic_recognition_only"
        and run["state"] == "complete"
        and run["stage"] == "done"
        and run["production_authorized_by_report"] is run["actions_measured"] is False
        and "error" not in run
        and run["rows"] == COUNTS[split]
        and config["source"]["dirty"] is False
        and nbest.fingerprint(config["recipe"]) == nbest.fingerprint(origin.RECIPE)
        and nbest.fingerprint(config["options"]) == nbest.fingerprint(opts)
        and nbest.fingerprint(config) == run["protocol_sha256"],
        "wrong_protocol",
    )
    if split == "controls":
        require(baseline["mode"] == "controls", "wrong_split")
    else:
        require(
            baseline["mode"] == "h90"
            and baseline["bank"]["split"] == split
            and baseline["bank"]["manifest_sha256"] == rate.ctc_crops.BANKS[split]
            and baseline["native"]["git"] == rate.H90_GIT
            and baseline["capture"] == rate.H90,
            "wrong_split",
        )
    require(nbest.fingerprint(baseline) == REFERENCES[split], "different_baseline")
    rows = origin.load_rows(path.with_name("views.jsonl"), run)
    require(
        all(r["input"]["id"].startswith(split + "-") for r in rows), "wrong_inventory"
    )
    stats = score.criterion(rows)
    require(
        nbest.fingerprint(run["result"]["criterion"]) == nbest.fingerprint(stats)
        and exp.digest(path) == pin,
        "changed_criterion",
    )
    common = {k: v for k, v in config.items() if k != "reference"} | {
        "model": baseline["model"]
    }
    return nbest.fingerprint(common), stats


def compare(by_split):
    require(by_split.keys() == COUNTS.keys(), "incomplete_evidence")
    results = {}
    for method in score.CANDIDATES:
        data = {k: rows[method] for k, rows in by_split.items()}
        gain = {
            k: data[k]["gained_exact"] - data[k]["lost_exact"]
            for k in ("tune", "holdout")
        }
        blocked = {k: row["blocked_rows"] for k, row in data.items()}
        results[method] = dict(
            net_exact_gain=gain,
            blocked_rows=blocked,
            merits_further_testing=all(n > 0 for n in gain.values())
            and not any(blocked.values())
            and not any(row["lost_exact"] for row in data.values()),
        )
    return results


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for key in COUNTS:
        parser.add_argument(
            "--" + key, required=True, nargs=2, metavar=("RUN_JSON", "SHA256")
        )
    inputs = vars(parser.parse_args(argv))
    try:
        configs = set()
        reports = {}
        for key, (path, pin) in inputs.items():
            common, stats = check_report(key, Path(path), pin)
            configs.add(common)
            reports[key] = stats
        require(len(configs) == 1, "different_conditions")
        summary = dict(
            schema="nexa-synthetic-time-origin-comparison-v1",
            scope="synthetic_recognition_only",
            production_authorized_by_report=False,
            actions_measured=False,
            preregistration=origin.REGISTRATION,
            pins={key: args[1] for key, args in inputs.items()},
            common_sha256=configs.pop(),
            candidates=compare(reports),
            by_split=reports,
        )
    except (
        exp.Invalid,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        KeyboardInterrupt,
    ) as exc:
        print(
            exc.args[0] if isinstance(exc, exp.Invalid) else "invalid_evidence",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
