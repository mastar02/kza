"""Comprobar publicaciones simultáneas con el observador de retardos sellado."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import array_delay_native as native
import array_validation as validation
import delay_witness as witness
import delay_witness_score as score
import experiment as exp
from experiment import require
from rebind_reads import same

REFERENCE = "ff07a28b0cca43719499a5c7b0935c5bce942710988ae17da2e5b5a018bebb6c"
PRODUCER = "823b436c4400b7254d1f3d9b3792e0dfbf6e4af2"
NATIVE_SHA256 = "c07e1a7b1e63f2627ead6f8a4945e25a20938ef245efb472f535695cf1f10993"
ARMS = native.probe.ARMS
LEVELS = ("gain_1111", "gain_1102", "gain_1120")
OPERATIONS = ("baseline", "candidate")
SLOTS = native.lab.ROOMS


def sources():
    data = exp.source()
    extra = (
        "stable_rank.py",
        "STABLE_RANK.md",
        "array_lab.py",
        "array_validation.py",
        "array_validation_plan.py",
        "array_delay_native.py",
        "array_delay_score.py",
        "array_onnx.py",
        "array_onnx_score.py",
        "array_onnx_p12.py",
        "array_witness.py",
        "array_persistence_score.py",
        "delay_witness.py",
        "delay_witness_score.py",
        "rebind_reads.py",
    )
    paths = [exp.LAB / name for name in extra]
    root = exp.ROOT / "crates/nexa-audiod"
    native_files = [
        root / name
        for name in (
            "src/arbiter.rs",
            "src/arbiter/synthetic_rank.rs",
            "src/arbiter/tests/stable_rank.rs",
            "src/runtime.rs",
            "tests/array_lab.rs",
            "tests/array_lab/measured.rs",
            "tests/array_lab/measured/rank.rs",
            "tests/array_lab/measured/witness.rs",
        )
    ]
    pins = {p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in native_files}
    digest = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
    require(digest == NATIVE_SHA256, "changed_native_recipe")
    data["runners"].update(pins)
    for path in paths:
        data["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return data


def ambiguous(event):
    return event["ambiguous"] is True and event["solo"] is event["recovered"] is False


def tie_only(old, new, times):
    """Require an exact permutation of counters and the same retained measurements."""
    (before,), (after,) = old["publications"], new["publications"]
    a, b = before["room"], after["room"]
    counts = old["counts"]
    swapped = counts | {a: counts[b], b: counts[a]}
    return (
        a != b
        and ambiguous(before)
        and ambiguous(after)
        and times[a] is not None
        and times[a] == times[b]
        and same(new, old | dict(counts=swapped, publications=[before | dict(room=b)]))
    )


def classify_change(trial, arm, old, other, new, keys, times):
    """An old win in the opposite order is the only admissible new capture."""
    for field in ("scores_sha256", "signals"):
        require(same(old[field], new[field]), "changed_evidence")
    if same(old, new):
        return "unchanged"
    before, inverse, after = (x["publications"] for x in (old, other, new))
    if len(after) > 1:
        return "duplicate"
    if not after:
        return "lost" if before else "unexpected"
    event = after[0]
    if not ambiguous(event):
        return "unexpected"
    profile = trial["profile"]
    if (
        profile in LEVELS
        and trial["sample"] == 27
        and arm == "primary"
        and not before
        and same(new, other)
        and event["room"] == SLOTS[trial["rotation"]]
    ):
        return "retained_ambiguous"
    if (
        profile == "disconnected"
        and trial["sample"] in (20, 24)
        and arm == "all_p12"
        and same(new, other)
        and len(before) == 1
        and before[0]["ambiguous"] is False
        and same(new, old | dict(publications=[before[0] | dict(ambiguous=True)]))
    ):
        return "loss_veto"
    if (
        profile == "tie"
        and len(set(keys)) == 1
        and len(before) == len(inverse) == 1
        and ambiguous(inverse[0])
        and inverse[0]["room"] != before[0]["room"]
        and tie_only(old, new, times)
    ):
        return "equal_audio"
    return "unexpected"


def assessments(trial, row):
    """Use the original per-clip verifier and persistence veto, in streaming pairs."""
    collector = validation.Collector()
    collector(row)
    base = trial | dict(profile=trial["profile"].split("_")[0])
    arms = {}
    for arm, data in row["observed"]["arms"].items():
        native.lab.validate_publications(data["counts"], data["publications"])
        arms[arm] = native.lab.classify(base, data)
    plan = {"trials": [trial]}
    return {a: score._assess(plan, [{"arms": arms}], collector, a, 0) for a in ARMS}


def check_record(index, row):
    require(
        set(row) == {"index", "observed"}
        and type(row["index"]) is int
        and row["index"] == index
        and set(row["observed"]) == {"pcm", "arms"}
        and set(row["observed"]["arms"]) == set(ARMS),
        "wrong_row",
    )


def pair(trial, index, old, new, traces, changes):
    keys = old[0]["observed"]["pcm"]
    require(type(keys) is list and len(keys) == 4, "wrong_channels")
    roles = [SLOTS[(trial["rotation"] + r) % 4] for r in range(4)]
    for i in range(2):
        for row in (old[i], new[i]):
            check_record(index + i, row)
            require(row["observed"]["pcm"] == keys, "different_pcm")
        for arm in ARMS:
            before = old[i]["observed"]["arms"][arm]
            other = old[1 - i]["observed"]["arms"][arm]
            after = new[i]["observed"]["arms"][arm]
            require(
                set(before)
                == set(after)
                == {"counts", "signals", "scores_sha256", "publications"},
                "unexpected_arm_fields",
            )
            used = native.probe.applied(
                trial, arm, [traces[k] for k in keys], before.copy()
            )
            times = {
                room: t["first_frame"] for room, t in zip(roles, used, strict=True)
            }
            change = classify_change(trial, arm, before, other, after, keys, times)
            if change != "unchanged":
                changes[arm][change].append(index + i)
    measured = [[assessments(trial, item) for item in branch] for branch in (old, new)]
    for i in range(2):
        for arm in ARMS:
            before, previous = measured[0][i][arm]
            after, current = measured[1][i][arm]
            for phase in ("before", "after"):
                if after[phase] == "wrong_clear" and (
                    before[phase] != "wrong_clear" or previous != current
                ):
                    changes[arm]["new_wrong_clear_" + phase].append(index + i)
    return measured


def summarize(buckets, changes):
    arms = {}
    blockers = []
    for arm in ARMS:
        result = {}
        for label in OPERATIONS:
            groups = {
                name: score.summarize(pairs, name.startswith("control/"))
                for name, pairs in sorted(buckets[arm][label].items())
            }
            totals = Counter()
            for group in groups.values():
                for key in (
                    "n",
                    "order_pairs",
                    "order_mismatches_before",
                    "order_mismatches_after",
                ):
                    totals[key] += group[key]
                for phase in ("before", "after"):
                    for outcome, n in group[phase].items():
                        totals[phase + "/" + outcome] += n
            result[label] = {"groups": groups, "totals": dict(totals)}
            if label == "candidate":
                for k in (
                    "order_mismatches_before",
                    "order_mismatches_after",
                    "after/duplicate",
                ):
                    if totals[k]:
                        blockers.append(f"{arm}/{k}")
        for difference in (
            "unexpected",
            "duplicate",
            "lost",
            "new_wrong_clear_before",
            "new_wrong_clear_after",
        ):
            if changes[arm].get(difference):
                blockers.append(f"{arm}/{difference}")
        result["changed_rows"] = dict(changes[arm])
        result["deltas"] = {
            key: len(changes[arm].get(key, ()))
            for key in (
                "equal_audio",
                "retained_ambiguous",
                "loss_veto",
                "unexpected",
                "duplicate",
                "lost",
                "new_wrong_clear_before",
                "new_wrong_clear_after",
            )
        }
        arms[arm] = result
    return {
        "arms": arms,
        "blockers": blockers,
        "state": "blocked" if blockers else "complete",
    }


def paired_results(trials, reference, candidate, traces):
    groups = {arm: {k: defaultdict(list) for k in OPERATIONS} for arm in ARMS}
    changes = {arm: defaultdict(list) for arm in ARMS}
    require(trials and len(trials) % 2 == 0, "incomplete_pair")
    for i in range(0, len(trials), 2):
        t = trials[i]
        require(t | dict(order=t["order"][::-1]) == trials[i + 1], "unpaired_order")
        name = score.group(t["profile"])
        rows = [[next(source) for _ in range(2)] for source in (reference, candidate)]
        measured = pair(t, i, *rows, traces, changes)
        for label, values in zip(OPERATIONS, measured, strict=True):
            for arm in ARMS:
                groups[arm][label][name].append(tuple(v[arm] for v in values))
    require(
        not any(True for _ in reference) and not any(True for _ in candidate),
        "extra_rows",
    )
    return summarize(groups, changes)


def run(args):
    require(args.producer == PRODUCER, "wrong_native_producer")
    require(
        not any(p.is_symlink() for p in (args.reference, args.candidate, args.output)),
        "invalid_path",
    )
    root, candidate, output = map(
        exp.outside, (args.reference, args.candidate, args.output)
    )
    require(
        not output.exists() and output.parent.is_dir() and candidate.is_file(),
        "new_output_required",
    )
    original = witness.archive(root, REFERENCE)
    plan = original["plan"]
    directory = root / "paired"

    def check():
        require(
            original["pins"]
            == validation._pins(directory, validation.grid.transport(plan))
            and exp.digest(root / "run.json") == REFERENCE
            and exp.digest(candidate) == args.sha256,
            "changed_inputs",
        )

    check()
    source = sources()
    cache = native.engine.traces(native.records(directory / "trace.jsonl"), True)
    require(len(plan["trials"]) == 6960 and len(plan["samples"]) == 30, "wrong_grid")
    status = paired_results(
        plan["trials"],
        native.records(directory / "observed.jsonl"),
        native.records(candidate),
        cache,
    )
    check()
    require(sources() == source, "changed_source")
    status.update(
        expected_producer_git=PRODUCER,
        expected_native_sources_sha256=NATIVE_SHA256,
        schema="nexa-synthetic-stable-rank-v2",
        adversarial_control_git="566e4303891dcddeae717c7ee14a0bf56ec0517c",
        source=source,
        baseline_sha256=REFERENCE,
        candidate_sha256=args.sha256,
        inputs=original["pins"],
        trials_per_arm=len(plan["trials"]),
        synthetic_recordings=len(plan["samples"]),
        synthetic_only=True,
        blind=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
        actions_measured=False,
        service_latency_measured=False,
        asr_measured=False,
    )
    output.mkdir(mode=0o700)
    with (output / "run.json").open("x", encoding="utf8") as f:
        json.dump(status, f, sort_keys=True, allow_nan=False)
    print(status["state"], status["blockers"], exp.digest(output / "run.json"))
    return 3 if status["blockers"] else 0


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--producer", required=True)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        return run(args)
    except exp.Invalid as err:
        print(err.args[0], file=sys.stderr)
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        StopIteration,
        RuntimeError,
        subprocess.SubprocessError,
    ):
        print("incomplete_synthetic_evidence", file=sys.stderr)
    finally:
        os.umask(mask)
    return 2


if __name__ == "__main__":
    sys.exit(main())
