"""LP4. Verificar dos recorridos sintéticos sellados sin inferencia ni acciones."""

import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import experiment as exp
import late_pressure as sealed
import late_pressure_inputs as lp
import late_pressure_score as score
import late_pressure_verify as verify
from experiment import Invalid, require
from rebind_reads import same

PLAN = "8c46976e8342befda45e5882396608514a7b1fdd379bed0350bf34977eda7d0f"
SCHEMA = "nexa-synthetic-onset-pressure-v1"
ARMS = {
    "A": (
        "2b877e3bacd21763a246fb3b21d76ad57d123b42",
        "71387d9eebaaf4d9a193cacb477f60b557ea9961",
    ),
    "B": (
        "f5483df8bf638e03884db476223111bfff40b7aa",
        "89b7a42dde5b79d51cd06011a0ae93010152c591",
    ),
}
GAPS = (31, 32, 35)
ANCHORS = ("annotated", "causal")
META = "id split frames onset end wav pcm extended natural first".split()


def header(arm):
    commit, tree = ARMS[arm]
    require(
        sealed.git("rev-parse", commit + ":" + sealed.NATIVE + "src") == tree,
        "wrong_source_tree",
    )
    compiled = {}
    for name in ("tests/onset_pressure.rs", *sealed.COMPILED[1:]):
        raw = subprocess.check_output(
            ["git", "show", commit + ":" + sealed.NATIVE + name],
            cwd=exp.ROOT,
            env=exp.environment(),
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        compiled[name] = lp.sha(raw)
    return dict(
        schema=SCHEMA, plan=PLAN, git=commit, tree=tree, arm=arm, compiled=compiled
    )


def strong(t):
    return lp.cache.probability(t.vad) >= 0.50 and t.rms >= lp.native_score(0.006)


def schedule(row, ticks):
    meta = {k: row[k] for k in META}
    meta["annotated"] = row["onset"] // lp.FRAME
    meta["causal"] = next(
        (i for i, t in enumerate(ticks[lp.PREFIX :]) if strong(t)), None
    )
    slots, jobs = [], {}
    for anchor in ANCHORS:
        for gap in GAPS:
            target = meta[anchor]
            if target is None:
                slots.append(
                    dict(
                        anchor=anchor,
                        gap=gap,
                        p=None,
                        why="no_causal",
                        run=None,
                        served=None,
                    )
                )
                continue
            s = lp.position(ticks, row["onset"], target, gap)
            for key in ("prior35", "prior50", "near35", "near50"):
                del s[key]
            p = s["p"]
            if (
                s["why"] != "after_onset"
                and row["first"] is not None
                and lp.PREFIX + row["first"] <= p
            ):
                s.update(why="prior_crossing", served=None)
            run = None
            if s["why"] in lp.ORIGINS:
                run = jobs.setdefault(p, len(jobs) + 1)
            s.update(
                anchor=anchor,
                run=run,
                quiet30=sum(
                    lp.cache.probability(t.vad) < lp.native_score(0.20)
                    and 0 < t.rms <= lp.native_score(0.004)
                    for t in ticks[p + 1 : p + 31]
                ),
                strong31=strong(ticks[p + 31]) if p + 31 < len(ticks) else None,
                strong32=strong(ticks[p + 32]) if p + 32 < len(ticks) else None,
            )
            slots.append(s)
    return meta | {"slots": slots}


def physical(meta):
    # One replay per p, keyed by run index. Even distinct positions can share gap.
    unique = {}
    for s in meta["slots"]:
        if s["run"] is not None:
            unique.setdefault(s["run"], s)
    return list(unique.values())


def owners(row, run, ticks):
    trace, pulse = run["timeline"], run["p"]
    detected = trace["detected"]
    natural = None if row["first"] is None else lp.PREFIX + row["first"]
    require(
        next(iter(detected), None) == (natural if pulse is None else pulse),
        "wrong_initial_crossing",
    )
    if trace["dropped"]:
        return ["unknown"] * len(run["clips"])
    terminal = sorted(i for k in verify.TERMINAL for i in trace[k])
    require(all(end < start for end, start in zip(terminal, detected[1:])), "overlap")
    results = []
    for end, clip in zip(trace["selected"], run["clips"], strict=True):
        hit = detected[terminal.index(end)]
        require(
            clip["score"] == (lp.bits(0.99) if hit == pulse else ticks[hit].score)
            and clip["start"] <= hit * lp.FRAME < clip["end"],
            "wrong_owner",
        )
        results.append(
            "pulse" if hit == pulse else "first" if hit == natural else "later"
        )
    return results


def check(row, pcm, ticks, left, right):
    meta = schedule(row, ticks)
    jobs = physical(meta)
    for side in (left, right):
        require(
            same({k: v for k, v in side.items() if k != "runs"}, meta),
            "schedule_mismatch",
        )
        # runs() checks every clip, trace and the repeated control. Its LP1 return
        # value is indexed by gap, so it cannot represent the two LP4 anchors.
        verify.runs(
            {"id": side["id"], "runs": side["runs"]}, row | {"slots": jobs}, pcm, ticks
        )
    ordered = []
    for a, b in zip(left["runs"], right["runs"], strict=True):
        require(same(a["timeline"], b["timeline"]), "changed_trace")
        for old, new in zip(a["clips"], b["clips"], strict=True):
            require(
                same(old | {"cut": new["cut"]}, new) and (not old["cut"] or new["cut"]),
                "changed_publication",
            )
        # All inputs to attribution are already identical between arms.
        ordered.append(owners(row, a, ticks))
    return meta, ordered


def publications(row, meta, left, right, origins):
    """Per publication, including second clips. No best-of selection."""
    onset = lp.PREFIX * lp.FRAME + row["onset"]
    end = lp.PREFIX * lp.FRAME + row["end"]
    causal = meta["causal"]
    counts = Counter()
    for i, (a, b, owner) in enumerate(
        zip(left["clips"], right["clips"], origins, strict=True)
    ):
        late, short = a["start"] > onset, a["end"] < end
        whole = not late and not short
        marked = b["cut"] and not a["cut"]
        counts["owner_" + owner] += 1
        counts.update(
            marked_a=int(a["cut"]),
            marked_b=int(b["cut"]),
            ambiguous_clips=int(a["ambiguous"]),
            whole=int(whole),
            late=int(late),
            short=int(short),
            unmarked_late_a=int(late and not a["cut"]),
            unmarked_late_b=int(late and not b["cut"]),
        )
        if causal is None:
            counts["no_causal_clips"] += 1
            if marked:
                counts["new_mark_no_causal"] += 1
        else:
            causal_late = a["start"] > (lp.PREFIX + causal) * lp.FRAME
            counts["causal_late"] += int(causal_late)
            counts["disagree"] += int(causal_late != late)
            if marked:
                counts["new_mark_causal_late"] += int(causal_late)
                counts["new_mark_disagree"] += int(causal_late != late)
        if marked:
            counts["new_mark_owner_" + owner] += 1
            counts.update(
                new_mark=1,
                new_mark_first=int(i == 0),
                new_mark_late=int(late),
                new_mark_short=int(short),
                new_mark_whole=int(whole),
                new_mark_whole_request=int(whole and row["request"]),
                new_mark_ambiguous=int(a["ambiguous"]),
                new_mark_not_solo=int(not a["solo"]),
            )
    return counts


def metrics(row, meta, ticks, a, b, origins, control=None, slot=None):
    """One paired run. LP1 coverage is always computed on clip zero."""
    runs = {"a": a, "b": b}
    observed = {side: score.observe(row, run, ticks) for side, run in runs.items()}
    flags, totals = observed["a"]
    counts = Counter(n=1, **totals)
    counts.update(
        k
        for k, v in flags.items()
        if v and k not in ("complete", "cut", "unmarked_start")
    )
    counts.update(publications(row, meta, a, b, origins))
    if slot is not None:
        quiet_strong = slot["quiet30"] == 30 and slot["strong32"] is True
        rejected = slot["p"] + 32 in a["timeline"]["no_speech"]
        counts.update(
            quiet30=int(slot["quiet30"] == 30),
            strong31=int(slot["strong31"] is True),
            strong32=int(slot["strong32"] is True),
            quiet_strong32=int(quiet_strong),
            no_speech32=int(rejected),
            quiet_strong_rejected32=int(quiet_strong and rejected),
            quiet_strong_rejected32_published=int(
                quiet_strong and rejected and bool(origins)
            ),
            quiet_strong_rejected32_new_mark=int(
                quiet_strong and rejected and bool(counts["new_mark"])
            ),
        )
    for suffix, run in runs.items():
        flags, _ = observed[suffix]
        for key in ("complete", "cut", "unmarked_start"):
            counts[f"{key}_{suffix}"] += int(flags[key])
        if control is None:
            continue
        neutral, baseline = control[suffix]
        delta, reasons = score.contrast(row, neutral, run, baseline, observed[suffix])
        if suffix == "a":
            for key in (
                "geometry_change",
                "guard_change",
                "extra",
                "fewer",
                "coverage_loss",
                "coverage_gain",
                "changed_first_pcm",
                "start_later",
                "end_earlier",
                "gain_published",
                "loss_published",
                "gain_multiple",
                "gain_ambiguous",
                "loss_ambiguous",
                "gain_clear",
                "loss_clear",
            ):
                counts[key] += delta[key]
        for key in ("gain_complete", "loss_complete", "gain_cut", "loss_cut"):
            counts[f"{key}_{suffix}"] += delta[key]
        counts["control_exposure_" + suffix] += int("control_exposure" in reasons)
    return +counts


def aggregate(row, pcm, ticks, left, right):
    meta, origins = check(row, pcm, ticks, left, right)
    a, b = left["runs"], right["runs"]
    control = {
        side: (run, score.observe(row, run, ticks))
        for side, run in (("a", a[0]), ("b", b[0]))
    }
    neutral = metrics(row, meta, ticks, a[0], b[0], origins[0])
    parts = {"control": neutral}
    physical_runs = {}
    total = Counter(n=0)
    for slot in physical(meta):
        index = slot["run"]
        result = metrics(
            row, meta, ticks, a[index], b[index], origins[index], control, slot
        )
        physical_runs[index] = result
        total.update(result)
        parts.setdefault(slot["why"], Counter()).update(result)
    parts["pressure"] = total
    stratum = "no_crossing" if row["first"] is None else "crossing"
    parts[stratum + "_pressure"] = total
    parts[stratum + "_control"] = neutral
    if meta["causal"] is None:
        parts["no_causal_pressure"] = total
        parts["no_causal_control"] = neutral
    eligible = 0
    seen = set()
    for slot in meta["slots"]:
        index = slot["run"]
        cell = Counter(attempts=1, n=0)
        cell["reason_" + slot["why"]] += 1
        if index is not None:
            eligible += 1
            cell["alias"] += int(index in seen)
            seen.add(index)
            cell.update(physical_runs[index])
        parts[f'{slot["anchor"]}_{slot["gap"]}'] = cell
    waves = Counter(
        n=1,
        eligible_slots=eligible,
        aliases=eligible - total["n"],
        eligible_waves=int(bool(eligible)),
        no_crossing=int(row["first"] is None),
        no_causal=int(meta["causal"] is None),
        runs_per_arm=2 + total["n"],
    )
    for key in (
        "new_mark",
        "new_mark_late",
        "new_mark_whole_request",
        "new_mark_disagree",
        "new_mark_ambiguous",
        "new_mark_not_solo",
        "unmarked_late_a",
        "unmarked_late_b",
        "multiple",
        "coverage_loss",
        "coverage_gain",
        "loss_complete_a",
        "loss_complete_b",
        "gain_complete_a",
        "gain_complete_b",
    ):
        waves["pressure_any_" + key] += int(bool(total[key]))
        waves["any_" + key] += int(bool(total[key] or neutral[key]))
    parts["waves"] = waves
    return parts


def cell():
    return defaultdict(Counter)


class Summary:
    def __init__(self):
        self.groups = defaultdict(cell)
        self.banks = defaultdict(lambda: defaultdict(cell))
        self.voices = defaultdict(lambda: defaultdict(cell))

    def add(self, row, pcm, ticks, left, right):
        parts = aggregate(row, pcm, ticks, left, right)
        bank = row["split"]
        voice = str(int(row["id"].split("-")[1]))
        targets = [self.voices[bank][voice]]
        for group in score.groups(row):
            targets.extend((self.groups[group], self.banks[bank][group]))
        for target in targets:
            for key, part in parts.items():
                target[key].update(part)

    def finish(self):
        waves = self.groups["all"]["waves"]
        return dict(
            groups=self.groups,
            banks=self.banks,
            voices=self.voices,
            review_whole_requests=bool(waves["any_new_mark_whole_request"]),
            review_contested=bool(
                waves["any_new_mark_not_solo"] or waves["any_new_mark_ambiguous"]
            ),
            production_authorized=False,
        )


def compare(root, path, a, b):
    head, tools = sealed.identify()
    evaluator = exp.digest(Path(__file__))
    frozen = sealed.parse(sealed.pinned(path, PLAN))
    require(same(frozen, sealed.plan(frozen["rows"], tools)), "wrong_plan")
    require(len(frozen["rows"]) == sum(lp.SPLITS.values()), "incomplete_plan")
    sources = {k: header(k) for k in ARMS}
    summary = Summary()
    for row, (authentic, pcm, ticks), left, right in zip(
        frozen["rows"],
        lp.inputs(root),
        sealed.observations((*a, ARMS["A"][0]), sources["A"]),
        sealed.observations((*b, ARMS["B"][0]), sources["B"]),
        strict=True,
    ):
        require(same(row, authentic), "changed_wave_or_plan")
        summary.add(row, pcm, ticks, left, right)
    lp.proof.check_pins({path: PLAN, Path(a[0]): a[1], Path(b[0]): b[1]})
    require(
        (head, tools) == sealed.identify() and evaluator == exp.digest(Path(__file__)),
        "changed_checkout",
    )
    return dict(
        schema=SCHEMA,
        plan=PLAN,
        producers=sources,
        observed={"A": a[1], "B": b[1]},
        evaluator=evaluator,
        native_invariants={
            "room_recoveries": 0,
            "recovered": 0,
            "playback_blocked_frames": 0,
        },
        **summary.finish(),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("plan", type=Path)
    for arm in ("a", "b"):
        parser.add_argument(
            "--" + arm, nargs=2, metavar=("JSONL", "SHA256"), required=True
        )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        report = compare(sealed.external(args.root), args.plan, args.a, args.b)
        if args.verify is None:
            pin = sealed.save(args.report, report)
        else:
            pin = args.verify
            require(
                sealed.pinned(args.report, pin) == sealed.encode(report),
                "report_mismatch",
            )
        print(
            sealed.encode(
                dict(
                    sha256=pin,
                    review_whole_requests=report["review_whole_requests"],
                    review_contested=report["review_contested"],
                    production_authorized=False,
                )
            ).decode(),
            end="",
        )
        return 0
    except Invalid as exc:
        print(str(exc), file=sys.stderr)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        RuntimeError,
        OverflowError,
        subprocess.SubprocessError,
    ):
        print("invalid_input_or_checkout", file=sys.stderr)
    finally:
        os.umask(previous)
    return 1


if __name__ == "__main__":
    sys.exit(main())
