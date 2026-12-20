"""FT56-VA. Freeze a synthetic pause policy before evaluating it.

Run first with --inventory and retain the exact JSON line from stdout.
Pass its SHA-256, including the final LF, as --design on a second run.
The inventory always goes through the original FT56-V verifier. A passed
veto checks geometry only and confers no recognition or action authority.
"""

from pathlib import Path
import sys

import causal_budget as budget
import causal_inputs as base
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import profile_stage as stage
from voice_design_pass import PINS


def _source():
    # The consumer can live in a different checkout from the pinned producer.
    return dict(
        causal_select=exp.digest(Path(__file__)),
        causal_budget=exp.digest(Path(budget.__file__)),
        measure=exp.digest(Path(measure.__file__)),
    )


def _passes(row):
    p = row["all"]["paired"]
    return (
        p["first_confirmed_complete"]["lost"] == 0
        and p["first_complete"]["lost"] == 0
        and p["first_uncertain"]["gained"] == 0
        and p["first_confirmed_complete_slower"] == 0
    )


def _rank(row):
    """Weight the faster counts by the quiet budget reduction, requests first."""
    frames = 14 - row["fast_quiet"]
    return (
        row["request"]["paired"]["first_confirmed_complete_faster"] * frames,
        row["all"]["paired"]["first_confirmed_complete_faster"] * frames,
        row["minimum_hits"],
        row["fast_quiet"],
    )


def _design(inv, scores):
    report = budget.report(inv, scores, split="design")
    rows = report["presets"]
    eligible = [row for row in rows if _passes(row)]
    require(
        eligible
        and len({(r["minimum_hits"], r["fast_quiet"]) for r in rows})
        == len(rows)
        == 20,
        "ft56va_candidates",
    )
    winner = max(eligible, key=_rank)
    return dict(
        split="design",
        slots=report["slots"],
        readable_slots=report["readable_slots"],
        report_sha256=sha(encode(report)),
        candidates=[
            dict(
                minimum_hits=r["minimum_hits"],
                fast_quiet=r["fast_quiet"],
                passes_veto=_passes(r),
                rank=list(_rank(r)),
            )
            for r in rows
        ],
        baseline=report["baseline"],
        selected=winner,
    )


def _holdout(inv, scores, selected):
    # Use the exact FT56-VA geometry, invoking just the frozen policy and
    # the 6/14/4 comparator on the evaluation subset. There is no re-ranking.
    cases, sources = budget.sweep._aligned(inv, scores)
    ids = {i for i, case in enumerate(cases) if case["split"] == "evaluation"}
    waves = {i: row for i, row in sources.items() if i in ids}
    requests = {i for i in ids if cases[i]["request"]}
    off = {i for i in requests if cases[i]["goal"] == "f02"}
    groups = dict(
        all=ids,
        request=requests,
        control=ids - requests,
        off_local=off,
        off_literal={i for i in off if cases[i]["cohort"] == "reference"},
    )
    policy = {k: selected[k] for k in ("minimum_hits", "fast_quiet")}
    reference = {i: budget._reference(row[0]) for i, row in waves.items()}
    clips = {i: budget.intervals(row[0], **policy) for i, row in waves.items()}

    def score(spans, **settings):
        return dict(
            lead=6,
            quiet_frames=14,
            keep=4,
            **settings,
            **{
                name: budget._group(subset, waves, spans, reference)
                for name, subset in groups.items()
            },
        )

    result = score(clips, **policy)
    return dict(
        split="evaluation",
        slots=2 * len(ids),
        readable_slots=2 * len(waves),
        baseline=score(reference),
        selected=result,
        passes_veto=_passes(result),
    )


def run(root: Path, pin: str, design: str | None = None) -> dict:
    """Rebuild the design receipt and optionally verify it before the holdout."""
    require(
        type(pin) is str
        and PINS.fullmatch(pin)
        and (design is None or (type(design) is str and PINS.fullmatch(design))),
        "ft56va_pin",
    )
    source = _source()
    verified, inv, _, _ = base.load(root, pin)
    require(verified == pin, "ft56va_inventory")
    folder = root / base.FOLDER
    index = stage.record(stage.locked(folder / base.INDEX, pin), "ft56va_index")
    score_pin = index["files"]["scores.json"]
    require(type(score_pin) is str and PINS.fullmatch(score_pin), "ft56va_score_pin")
    scores = stage.record(
        stage.locked(folder / "scores.json", score_pin), "ft56va_scores"
    )["scores"]
    common = dict(
        schema="nexa-synthetic-ft56va-select-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        source=source,
        inventory=pin,
        scores_sha256=score_pin,
    )
    receipt = dict(common, **_design(inv, scores))
    if design is not None:
        require(sha(encode(receipt)) == design, "ft56va_design")
        receipt = dict(
            common,
            design_sha256=design,
            **_holdout(inv, scores, receipt["selected"]),
        )
    stage.locked(folder / base.INDEX, pin)
    stage.locked(folder / "scores.json", score_pin)
    require(_source() == source, "ft56va_drift")
    return receipt


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--inventory", required=True)
    p.add_argument("--design")
    a = p.parse_args(argv)
    try:
        sys.stdout.buffer.write(encode(run(a.root, a.inventory, a.design)))
    except (Invalid, OSError, *base.capture.BAD):
        print('{"error":"ft56va_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
