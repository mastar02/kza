"""HF32-G. Complete the synthetic HF31-G comparison without merging ordinals.

'groups' is the HF31-G first-publication comparison. Only the previously
unmatched ordinal-1 clips in 'extended' extend it. 'later' separately tests A's
ordinal-2 Commands after a quiet expired FollowUp. A matching later effect
earns no primary credit. 'exposure' counts observations and harm across both
ordinals, at most once per wave and arm. No wake means untested, never denied.
All outputs are aggregate counts, closed categories and evidence digests.
"""

from collections import Counter, defaultdict
from pathlib import Path
import sys

import after_cut_complete_inputs as inputs32
import after_cut_effects as g
import after_cut_extended as x
import after_cut_further as f
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage

PAIR_FILES = {a + n + ".jsonl" for a in "ab" for n in "12"}
LATER_FILES = {f"later{n}.jsonl" for n in (1, 2, 3)}
RISK_FIELDS = """tested admitted rejected no_verdict skipped failed missing_read called
    spoken spoken_rejection post posts receipts post_without_admission wrong_action
    wrong_target wrong_operation_or_parameters control_action unexpected_change
    partial_plan repeated_post changed confirmed other_posts foreign_frames timeout
    """.split()


def _snapshot(folders):
    # Only the harness JSONL files are observations. The runner may also
    # have written resource timings for the four paired runs.
    states = {}
    for folder, names in folders.items():
        stage.private(folder, folder=True)
        allowed = names | (
            {n.replace(".jsonl", ".time") for n in names}
            if names == PAIR_FILES
            else set()
        )
        require(names <= {p.name for p in folder.iterdir()} <= allowed, "hf32g_files")
        files = {k: folder / k for k in names}
        for path in files.values():
            stage.private(path)
        states[folder] = exp.stamps(files | {"directory": folder})
    return states


def _labels(case):
    yield "all"
    yield from g.captures._groups(case)
    if case["action"]:
        yield "actions"
        yield "intent_" + case["expected"]


def _supplement(cases, trials, *, later=False):
    groups = defaultdict(Counter)
    reasons = Counter()
    paths = Counter()
    rows = []
    for i, trial in trials.items():
        obs = trial.outcome
        metrics = g._metrics(obs)
        if later:
            for key in ("correct_action", "exact_posts"):
                metrics["latent_" + key] = metrics.pop(key)
        for label in _labels(cases[trial.clip["id"]]):
            groups[label].update(metrics)
        reasons[obs["reason"] or "none"] += 1
        paths[obs["path"] or "none"] += 1
        rows.append((i, obs))
    n = len(trials)
    require(
        groups["all"]["tested"]
        == n
        == sum(
            groups["all"][k] for k in ("admitted", "rejected", "skipped", "no_verdict")
        ),
        "hf32g_supplement_count",
    )
    summary = dict(
        groups=groups, reasons=reasons, paths=paths, outcomes_sha256=sha(encode(rows))
    )
    if later:
        summary.update(
            arm="a",
            ordinal=2,
            primary_credit=0,
            intermediate=dict(
                expired_followups=n, turns=0, reads=0, spoken=0, posts=0, changes=0
            ),
        )
    return summary


def _exposure(cases, trials):
    groups = defaultdict(Counter)
    for i, case in enumerate(cases.values()):
        observed = g._metrics(trials[i].outcome) if i in trials else {}
        counts = {k: observed.get(k, 0) for k in RISK_FIELDS}
        for label in _labels(case):
            groups[label].update(counts)
            groups[label].update(waves=1, untested=int(i not in trials))
    for row in groups.values():
        require(
            row["waves"] - row["untested"]
            == row["tested"]
            == sum(row[k] for k in ("admitted", "rejected", "skipped", "no_verdict")),
            "hf32g_exposure",
        )
    return groups


def _merge(cases, observed, original, extra, second, census):
    primary = {}
    exposure = {}
    coverage = {}
    for a in "ab":
        first = original[a]
        later = second if a == "a" else {}
        expected = {(i, 1): "no_frozen_match" for i in extra[a]} | {
            (i, 2): "later_turn" for i in later
        }
        require(
            first.missing == expected
            and not (first.trials.keys() & (extra[a].keys() | later.keys())),
            "hf32g_unresolved",
        )
        current = first.trials | extra[a]
        all_trials = current | later
        require(
            not (current.keys() & later.keys())
            and not (all_trials.keys() & set(inputs32.QUARANTINE))
            and len(all_trials) + census[a]["counts"]["no_wake"] == len(cases),
            "hf32g_overlap",
        )
        primary[a] = g.Arm(current, {}, first.seals)
        exposure[a] = _exposure(cases, all_trials)
        coverage[a] = dict(
            waves=len(cases),
            original=len(first.trials),
            extended=len(extra[a]),
            primary_tested=len(current),
            primary_untested=len(cases) - len(current),
            later_only=len(later),
            no_wake=len(cases) - len(all_trials),
            unresolved=0,
        )
    result = g._report(cases, observed, primary["a"], primary["b"])
    require(not result["unresolved"], "hf32g_unresolved")
    return dict(
        groups=result["groups"],
        primary_sha256=sha(encode(result)),
        coverage=coverage,
        exposure=exposure,
        extended={a: _supplement(cases, extra[a]) for a in "ab"},
        later=_supplement(cases, second, later=True),
    )


def compare(
    root: Path,
    *,
    inputs,
    pin,
    outputs,
    proof,
    proof_pin,
    later,
    extended,
    extended_pin,
    extra,
):
    stage.private(root, folder=True)
    inputs, outputs, proof, later, extended, extra = (
        root / p for p in (inputs, outputs, proof, later, extended, extra)
    )
    folders = {
        inputs: {"index.json", "a.jsonl", "b.jsonl"},
        outputs: PAIR_FILES,
        proof: x.INPUTS,
        later: LATER_FILES,
        extended: x.OUTPUTS,
        extra: PAIR_FILES,
    }
    require(
        len(folders) == 6 and root not in folders and pin == f.PREVIOUS, "hf32g_sources"
    )
    before = _snapshot(folders)
    index = g._index(inputs, pin)
    require(
        index["mode"] == "cut"
        and index["comparison"] == f.ORIGINAL
        and g.bind.MANIFEST == g.captures.ba.MANIFEST
        and g.bind.CACHE == g.captures.CACHE
        and g.bind.REVISIONS == [g.captures.A, g.captures.B],
        "hf32g_origin",
    )
    cases, _, events = g.captures._inputs(root)
    require(len(cases) == f.N == g.captures.ba.CASES == 1152, "hf32g_population")
    observed = set(range(len(cases)))
    base = {
        a: g._arm(a, inputs, outputs, index["arms"][a], cases, events, observed)
        for a in "ab"
    }
    baseline = g._report(cases, observed, base["a"], base["b"])
    late_raw, columns, audit, pins, census = inputs32.supplements(
        root,
        proof,
        proof_pin,
        extended,
        extended_pin,
        index,
        inputs,
    )
    second, late_seals = inputs32.series(late_raw, later, "later", cases, events)
    added, more_seals = {}, {}
    for a in "ab":
        added[a], more_seals[a] = inputs32.series(columns[a], extra, a, cases, events)
    results = _merge(cases, observed, base, added, second, census)
    require(before == _snapshot(folders), "hf32g_changed")
    return dict(
        schema="nexa-hf32g-v1",
        synthetic_only=True,
        physical_actions_measured=False,
        independent_validation=False,
        production_authorized_by_report=False,
        verified_waves=len(cases),
        observed_waves=len(observed),
        primary_ordinal=1,
        quarantine=dict(
            ambient_only=audit["quarantined_waves"],
            changes=len(audit["ambient_drain_changes"]),
            arms=Counter(d["arm"] for d in audit["ambient_drain_changes"]),
            legacy_sha256=audit["legacy"],
            observed_sha256=audit["observed"],
        ),
        evidence=dict(
            **pins,
            original_index=pin,
            original_comparison=index["comparison"],
            original_results_sha256=sha(encode(baseline)),
            manifest=g.bind.MANIFEST,
            cache=g.bind.CACHE,
            reads=g.bind.gr.SUMMARY,
            original={a: base[a].seals for a in "ab"},
            extra=more_seals,
            later=late_seals,
            scorer_sha256=exp.digest(Path(__file__)),
            scripts=inputs32._scripts(inputs32, g, x, f, g.bind, g.captures),
        ),
        results_sha256=sha(encode(results)),
        **results,
    )


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    for name in ("inputs", "outputs", "proof", "later", "extended", "extra"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("pin", "proof-pin", "extended-pin"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--verify")
    args = vars(p.parse_args(argv))
    verify = args.pop("verify")
    try:
        raw = encode(compare(**args))
        require(verify is None or sha(raw) == verify, "hf32g_verify")
    except (
        exp.Invalid,
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
        StopIteration,
    ):
        print("HF32-G invalid", file=sys.stderr)
        return 2
    sys.stdout.buffer.write(raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
