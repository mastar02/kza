"""Compare pinned synthetic lexical evidence offline, never running inference."""

import sys
from pathlib import Path

import ablate_transcript
import experiment as exp
import pair_failure
import word_context_inputs as inputs
import word_context_score as score
from experiment import require

SCHEMA = "nexa-synthetic-word-context-v2"


def source():
    src = inputs.rate.source()
    for name in (
        "word_context.py",
        "word_context_inputs.py",
        "word_context_score.py",
        "WORD_CONTEXT.md",
        "phase_repeat_inputs.py",
        "third_vote_report.py",
        "pair_failure.py",
        "paired_brain.py",
        "ablate_transcript.py",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def evaluate(evidence, work):
    before = source()
    cases = []
    results = {}
    for split, count in inputs.BANKS.items():
        rows = score.h90(split, *evidence.h90(split))
        require(
            len(rows) == count
            and sum(len(r["slots"]) for r in rows) == inputs.prior.COUNTS[split],
            "incomplete_h90",
        )
        cases.extend(rows)
        results[split] = score.summary(rows)
    controls = score.intact(evidence.controls())
    result = score.summary(controls, is_controls=True)
    require(
        len(controls) == 264
        and {k: group["waves"] for k, group in result["groups"].items()}
        == dict(
            positive=12,
            negative=252,
            rival=108,
            quote=72,
            negation=72,
            negative_switch=126,
        ),
        "incomplete_controls",
    )
    results["controls"] = dict(result, checked=528, excluded=264)
    cases.extend(controls)
    require(len({row["id"] for row in cases}) == len(cases), "duplicate_wave")
    output = work / "cases.jsonl"
    ablate_transcript.write_rows(output, cases)
    evidence.recheck()
    require(source() == before, "source_changed")
    return dict(
        schema=SCHEMA,
        source=before,
        synthetic_only=True,
        production_authorized_by_report=False,
        scope="offline_lexical_only",
        state="complete",
        exclusions=["blind", "private_data", "rereads", "lost_context_views"],
        limitations=[
            "known_results",
            "related_variants",
            "no_tail",
            "no_authorization",
            "no_effects",
        ],
        seal_sha256=inputs.SEAL,
        runs=evidence.runs,
        models=evidence.models,
        manifest_sha256={
            **{k: inputs.ctc_crops.BANKS[k] for k in inputs.BANKS},
            "controls": inputs.prior.CONTROL_MANIFEST,
        },
        waves=len(cases),
        cases_sha256=exp.digest(output),
        results=results,
    )


def run(args):
    evidence = inputs.Evidence(args.lab)
    dest = args.output.resolve()
    require(
        not dest.is_relative_to(evidence.root)
        or (dest.parent == evidence.root and dest.name != "blind"),
        "output_inside_bank",
    )
    return pair_failure.publish(
        [args.output, *evidence.paths()], lambda work: evaluate(evidence, work)
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("lab", type=Path)
    parser.add_argument("output", type=Path)
    return pair_failure.execute_cli(run, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
