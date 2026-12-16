"""LL1. Diagnóstico retrospectivo de luz en la cuadrícula sintética de 2.5.33."""

import sys
from collections import Counter
from pathlib import Path

import experiment as exp
import light_losses_inputs as src
import light_losses_score as score
from ablate_transcript import write_rows
from experiment import require
from pair_failure import execute_cli, publish

TOTALS = {"lamp": 70, "room": 40, "other": 112, "control": 982}


def bank(root, split):
    # Check the split before validate_bank looks up any corpus slice.
    directory = root / split
    manifest = directory / "manifest.jsonl"
    src.checked_file(manifest, src.binder.BANKS[split])
    with manifest.open(encoding="utf8") as stream:
        for line in stream:
            row = src.strict.parse(line)
            require(
                row["split"] == split and row["id"].startswith(split + "-"),
                "wrong_bank",
            )
    cases, info = exp.validate_bank(directory)
    require(
        len(cases) == src.BANKS[split]
        and info["manifest_sha256"] == src.binder.BANKS[split],
        "bad_grid",
    )
    return cases, info


def evaluate(root, work):
    sources = src.source()
    pins = src.inventory(root)
    records = []
    by_bank = {}
    for split in src.BANKS:
        cases, info = bank(root, split)
        runs = {m: src.load(root, split, m, cases, info, pins) for m in src.MODES}
        src.paired(runs["cur"], runs["h90"])
        rows = [score.wave(c, runs) for c in cases.values()]
        by_bank[split] = score.summarize(rows)
        records.extend(rows)
    require(Counter(r["cohort"] for r in records) == TOTALS, "unexpected_cohorts")
    pooled = score.summarize(records)
    output = work / "cases.jsonl"
    write_rows(output, records)
    require(src.inventory(root) == pins and src.source() == sources, "inputs_changed")
    for split in src.BANKS:
        bank(root, split)
    return dict(
        schema="nexa-synthetic-light-losses-v1",
        state="complete",
        scope="synthetic_mock_only",
        brain_git=src.BRAIN,
        release_contracts_sha256=src.RELEASE_CONTRACTS,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        asr_measured=False,
        timings_measured=False,
        sources_sha256=sources,
        evidence_sha256={k.relative_to(root).as_posix(): v for k, v in pins.items()},
        cases_sha256=exp.digest(output),
        by_bank=by_bank,
        pooled=pooled,
    )


def run(args):
    require(
        "blind" not in args.lab.parts and "blind" not in args.output.parts,
        "outside_protocol",
    )
    root = exp.outside(args.lab)
    dest = exp.outside(args.output)
    require(
        root == args.lab.absolute()
        and dest == args.output.absolute()
        and root.is_dir()
        and (not dest.is_relative_to(root) or dest.parent == root),
        "bad_location",
    )
    sources = [root / k for k in (*src.BANKS, src.BATCH, "rc26rb1")]
    sources.extend(root / f"rc25pre2-{slot}" for slot in src.INPUT)
    return publish([dest, *sources], lambda work: evaluate(root, work))


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("output", type=Path)
    return execute_cli(run, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
