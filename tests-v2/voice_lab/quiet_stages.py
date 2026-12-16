"""QD11-E. Pair frozen QD10 first deliveries, Turbo readings and simulated receipts."""

import re
from collections import Counter
from pathlib import Path

import experiment as exp
import quiet_decisions as q
import quiet_report as house
import quiet_trigger_score as trigger
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

PROTOCOL = "41d3d4e4e9773056b90c1f539a7bc60e866fa04d"
BUILD = "037a94744552de4c103e3bffe632099c71ab7356"
ARMS = (
    (
        "a",
        "rc45qd10r1",
        BUILD,
        "e67001c891ccdaa9e7ea56aef5e9b9c8ebe360b902549905fc217e338754baea",
    ),
    (
        "b",
        "rc45qd10r2",
        BUILD,
        "e3fca18fad4fe6683d17d473cc12b58d7b5662fd2ccb6d5eb6d2c0a4b335bf9f",
    ),
)
READS = (
    "reads-rc45qd10read1",
    "7d673f5eaa719e15e4e177be4b3059a3c43c230467e23b3b7338a8fe675254c4",
)
HOUSE = (
    "rc45qd10house1",
    "1dcfdfeb1a052908d236fee3b2165ad69409a43105ef1c063cffbd5cfbfd04bb",
)
SIDE = "bb7f9b49a76f78ea9f521686bf009f6d92f9c036f6fc3b8f08f64901a1a53967"
TRIGGER = (
    "qd10s-rc45qd10c1.json",
    "4475c4e47377356cc1104515c4a965c4d4ea8dedb089b6866dc085aaf9e84ac9",
)
DECISIONS = (
    "rc45qd10p1.json",
    "e959144408587996b8606779b60f078179992b264887f883c6ffb38cedaf13e0",
)
LIMIT = 4 * 2**20
VIEWS = ("neutral", "reread")
NOUNS = {"luz", "escritorio", "hora"}
GROUPS = {
    "off_here": "off",
    "on_here": "on",
    "room_on": "room_on",
    "room_off": "room_off",
    "time": "time",
}
ABSENT = {
    "published": "missing",
    "overlap": "outside",
    "full": "partial",
    "uncut": "marked_cut",
    "solo": "contested",
    "used": "no_read_used",
    "words": "empty",
    "name": "missing_name",
    "no_negative": "negative",
    "target": "missing_target",
    "exact": "other_words",
    "first_admitted": "not_admitted",
    "without_model": "model",
}


def lexical(ref, heard):
    """Only token indicators. Even a quoted switch remains a control."""
    marks = set()
    direction = q.word.direction(ref)
    observed = q.word.direction(heard)
    name = q.word.initial(heard)
    target = NOUNS.intersection(ref)
    negative = q.rate_views.markers(heard)
    flags = dict(
        words=bool(heard),
        empty=not heard,
        name=name,
        name_anywhere="nexa" in heard,
        negative=bool(negative),
        no_negative=not negative,
        negative_lost=bool(q.rate_views.markers(ref)) and not negative,
        named_switch=name and not negative and observed in ("off", "on"),
        exact=bool(ref) and heard == ref,
        body_exact=bool(ref) and q.word.body(heard) == q.word.body(ref),
        target=bool(target) and target.issubset(heard),
        extra_target=bool(NOUNS.intersection(heard) - target),
    )
    if direction in ("off", "on"):
        flags.update(
            direction=observed == direction,
            opposite={direction, observed} == {"off", "on"},
            missing_verb=observed == "none",
            multiple_verbs=observed == "multiple",
            contains_opposite=bool(
                (
                    q.rate_views.ON if direction == "off" else q.rate_views.OFF
                ).intersection(heard)
            ),
        )
        if q.word.initial(ref):
            marks.update(
                k
                for k, v in q.word.lexical(ref, heard, False, None).items()
                if v and k in ("verb_exact", "body_verb_only_gap")
            )
    return marks | {k for k, v in flags.items() if v}


def first(case, ref, clips, row):
    require(bool(clips) == (row is not None), "qd11_slot")
    if not clips:
        return {"missing"}, {}
    clip = clips[0]
    start, stop = clip["start"], clip["end"]
    require(
        row["id"] == case["id"]
        and type(row["clip"]) is int
        and row["clip"] == 0
        and type(row["samples"]) is int
        and row["samples"] == stop - start
        and type(row["reread_padding_ms"]) is int
        and row["reread_padding_ms"] == 320,
        "qd11_first",
    )
    flags = dict(
        published=True,
        multiple=len(clips) > 1,
        uncut=not clip["leading_speech_cut"],
        cut=clip["leading_speech_cut"],
        solo=clip["solo"],
        quiet=clip["command_tail"] == "quiet",
    )
    sizes = dict(duration=stop - start)
    if ref:
        onset, end = case["onset"], case["end"]
        sizes.update(before=onset - start, after=stop - end)
        flags.update(
            overlap=start < end and stop > onset,
            late=start > onset,
            short=stop < end,
            full=start <= onset and stop >= end,
        )
        flags["ready"] = flags["full"] and flags["quiet"] and flags["uncut"]
    marks = {k for k, v in flags.items() if v}
    words = [q.word.words(obs["text"]) for obs in row["reads"]]
    for view, tokens in zip(VIEWS, words, strict=True):
        marks.update(f"{view}.{flag}" for flag in lexical(ref, tokens))
    if words[0] == words[1]:
        marks.add("same_words")
    for flag in ("exact", "name", "direction", "opposite", "target", "empty"):
        a, b = (f"{view}.{flag}" in marks for view in VIEWS)
        if a != b:
            marks.add(f"reread.{'gained' if b else 'lost'}_{flag}")
    return marks, sizes


def stage(ref, marks, view="neutral", *, lost_from=None):
    """On a house loss, do not blame evidence that A lacked too."""
    paired = lost_from is not None
    checks = ["published", "overlap", "full"]
    if paired:
        checks.extend(("uncut", "solo", "used"))
    steps = ["words", "name", "no_negative"]
    if q.word.direction(ref) in ("on", "off"):
        steps.append("direction")
    checks.extend(f"{view}.{f}" for f in (*steps, "target", "exact"))
    if paired:
        checks.extend(("first_admitted", "without_model"))
    for flag in checks:
        if flag not in marks and (not paired or flag in lost_from):
            if flag == f"{view}.direction":
                return next(
                    f
                    for f in ("opposite", "multiple_verbs", "missing_verb")
                    if f"{view}.{f}" in marks
                )
            return ABSENT[flag.split(".")[-1]]
    return "result" if paired else "exact_match"


def layout(cases):
    grid = q._grid(cases)
    refs = {key: ref for trio in grid["all"] for key, ref in trio}
    labels = {k: k for k in ("request", "control", "empty")}
    labels.update({k: "source/" + v for k, v in GROUPS.items()})
    labels.update({k: "source/" + k for k in q.CONTROL})
    groups = {}
    for i, family in enumerate(q.bank.ARMS):
        groups[family] = {
            label: [trio[i][0] for trio in grid[section]]
            for label, section in labels.items()
        }
    return refs, groups


def counts(keys, column):
    """Per-wave gains and losses retain zeros by convention."""
    a, b, gained, lost = Counter(), Counter(), Counter(), Counter()
    for k in keys:
        x, y = column[k]
        a.update(x)
        b.update(y)
        gained.update(y - x)
        lost.update(x - y)
    return dict(n=len(keys), a=a, b=b, gained=gained, lost=lost)


def context(keys, sizes):
    # 1280 divides 10**8, including half-frame endings and off-grid onsets.
    def units(samples):
        return f"{samples/q.FRAME:.8f}".rstrip("0").rstrip(".")

    out = {key: {} for key in ("a", "b", "delta")}
    for k in keys:
        left, right = sizes[k]
        for name, values in zip(("a", "b"), (left, right), strict=True):
            for axis, n in values.items():
                out[name].setdefault(axis, Counter())[units(n)] += 1
        for axis in left.keys() & right.keys():
            out["delta"].setdefault(axis, Counter())[
                units(right[axis] - left[axis])
            ] += 1
    return dict(n=len(keys), **out)


def paired(keys, column, refs, sizes, identities, request):
    out = counts(keys, column)
    common = [k for k in keys if all("full" in obs for obs in column[k])]
    out["paired"] = Counter(f for k in keys for f in identities[k])
    out["frames"] = context(keys, sizes)
    out["both_full"] = counts(common, column)
    out["both_full"]["frames"] = context(common, sizes)
    if request:
        for view in VIEWS:
            steps = Counter()
            for k in keys:
                a, b = column[k]
                steps[stage(refs[k], a, view) + "_to_" + stage(refs[k], b, view)] += 1
            out[view + "_stages"] = steps
        displaced = [
            k for k in common if "neutral.exact" in column[k][0] - column[k][1]
        ]
        out["full_exact_lost"] = counts(displaced, column)
        out["full_exact_lost"]["frames"] = context(displaced, sizes)
    return out


def signals(cases, events, reads, refs, groups, folder):
    column, sizes, identities = {}, {}, {}
    for k, c in cases.items():
        clips = [events[x][k]["clips"] for x in "ab"]
        rows = [reads[x].get((k, 0)) for x in "ab"]
        both = [first(c, refs[k], cs, r) for cs, r in zip(clips, rows, strict=True)]
        column[k], sizes[k] = zip(*both, strict=True)
        ids = identities[k] = set()
        if all(clips):
            ids.add("both_published")
            a, b = (cs[0] for cs in clips)
            pcm = trigger.geometry.check_clip(folder, c, [a, b])
            bounds = (a["start"], a["end"]) == (b["start"], b["end"])
            require(bounds == (pcm[0] == pcm[1]), "qd11_unique")
            if bounds:
                require(
                    encode(rows[0]["reads"]) == encode(rows[1]["reads"]), "qd11_shared"
                )
                ids.update(("same_bounds", "same_pcm"))
            if sizes[k][0]["duration"] == sizes[k][1]["duration"]:
                ids.add("same_duration")
            if all("full" in obs for obs in column[k]):
                ids.add("both_full")
                if bounds:
                    ids.add("both_full_same_pcm")
    return (
        column,
        sizes,
        {
            family: {
                name: paired(
                    keys,
                    column,
                    refs,
                    sizes,
                    identities,
                    name == "request" or name in GROUPS,
                )
                for name, keys in kinds.items()
            }
            for family, kinds in groups.items()
        },
    )


def outcomes(cases, events, reads, receipts, refs, groups, columns, sizes):
    decisions = {}
    for k, c in cases.items():
        pair = []
        for x in "ab":
            flags = q._wave(c, refs[k], events[x][k]["clips"], reads[x], receipts[x])
            if (k, 0) in receipts[x]:
                row = receipts[x][k, 0]
                flags.add("first_model" if row["llm_calls"] else "without_model")
                if row["reads_used"]:
                    flags.add("used")
                if row["reads_used"] == 2:
                    flags.add("first_reread_used")
            pair.append(flags)
        decisions[k] = pair

    def group(keys):
        result = counts(keys, decisions)
        loss, second, lost = Counter(), Counter(), []
        for k in keys:
            a, b = decisions[k]
            if "first_full_hit" not in a - b:
                continue
            lost.append(k)
            prev, now = columns[k]
            loss[stage(refs[k], now | b, lost_from=prev | a)] += 1
            if "first_reread_used" in b:
                second["used_exact" if "reread.exact" in now else "used_nonexact"] += 1
            else:
                second["unused"] += 1
        require(
            sum(loss.values())
            == sum(second.values())
            == result["lost"]["first_full_hit"],
            "qd11_partition",
        )
        result.update(first_full_hit_loss=loss, second_on_loss=second)
        if lost:
            result["on_loss"] = counts(lost, columns)
            result["on_loss"]["frames"] = context(lost, sizes)
        return result

    return {
        family: {label: group(keys) for label, keys in classes.items()}
        for family, classes in groups.items()
    }


def sealed_report(root, entry):
    name, pin = entry
    raw = read(root / name, house.proof.MAX)
    require(sha(raw) == pin, "qd11_original")
    report = house.endpoint.ep.parse(raw)
    require(
        encode(report) == raw
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False,
        "qd11_scope",
    )
    return report


def inputs(root):
    reader, house_dir = [(root / name, pin) for name, pin in (READS, HOUSE)]
    return house._inputs(root, ARMS, reader, house_dir)


def capture(root, cases, events, report):
    recorded = sealed_report(root, TRIGGER)
    _, side = trigger.frozen(root, ARMS, SIDE)
    activity = read(root / ARMS[0][1] / "activity.jsonl", trigger.reads.ep.LIMIT)
    require(sha(activity) == trigger.reads.ACTIVITY, "qd11_activity")
    summary = trigger.summarize(
        cases,
        events,
        trigger.replay.indexed(activity, cases),
        trigger.replay.indexed(side, cases),
    )
    fields = ("manifest", "activity", "qd5", "qd6", "arms", "order", "traces_sha256")
    require(
        recorded["schema"] == "nexa-quiet-trigger-summary-v1"
        and recorded["sidecar"] == SIDE
        and recorded["protocol"] == trigger.PROTOCOL
        and recorded["actions_measured"] is False
        and encode(recorded["inputs"]) == encode({k: report[k] for k in fields})
        and encode(summary) == encode({k: recorded[k] for k in summary}),
        "qd11_capture",
    )


def analyze(root):
    cases, events, reads, report, bodies = inputs(root)
    capture(root, cases, events, report)
    recorded = sealed_report(root, DECISIONS)
    require(
        recorded["schema"] == "nexa-quiet-report-v1"
        and recorded["reads_sha256"] == READS[1]
        and recorded["receipts_sha256"] == HOUSE[1]
        and recorded["producer"] == report["source"]["git"]
        and recorded["arms"] == report["arms"]
        and recorded["files"] == report["files"]
        and recorded["decisions"].keys() == house.proof.MODES.keys(),
        "qd11_house",
    )
    refs, groups = layout(cases)
    columns, sizes, comparison = signals(
        cases, events, reads, refs, groups, root / ARMS[0][1] / "waves"
    )
    profiles = {}
    for mode, suggestion in house.proof.MODES.items():
        receipts = {
            k: house.endpoint._slots(bodies[f"{k}-{mode}.jsonl"], reads[k])
            for k in "ab"
        }
        scores = q.summarize(
            cases, events, reads, receipts, report["files"], suggestion
        )
        require(encode(scores) == encode(recorded["decisions"][mode]), "qd11_decisions")
        profiles[mode] = outcomes(
            cases, events, reads, receipts, refs, groups, columns, sizes
        )
    return dict(signals=comparison, house=profiles)


def source():
    return dict(
        house.source(),
        diagnostic={
            name: exp.digest(exp.LAB / name)
            for name in (
                "quiet_stages.py",
                "QUIET_STAGES.md",
                "quiet_trigger_score.py",
                "quiet_replay.py",
            )
        },
    )


def run(root, out, verify=None, *, arms=ARMS, reader=READS, receipts=HOUSE):
    require(
        tuple(map(tuple, arms)) == ARMS
        and tuple(reader) == READS
        and tuple(receipts) == HOUSE,
        "qd11_campaign",
    )
    require(
        root.is_dir()
        and exp.outside(root) == root
        and out.parent == root
        and out == exp.outside(out)
        and not out.is_symlink()
        and re.fullmatch(r"qd11e-[a-z0-9]{1,28}\.json", out.name),
        "qd11_path",
    )
    if verify is None:
        require(not out.exists(), "qd11_exists")
    else:
        require(
            re.fullmatch(house.DIGEST, verify) and sha(read(out, LIMIT)) == verify,
            "qd11_pin",
        )
    origin = source()
    payload = encode(
        dict(
            schema="nexa-quiet-stages-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=origin,
            protocol=PROTOCOL,
            inputs=dict(
                arms=ARMS,
                sidecar=SIDE,
                reads=READS,
                house=HOUSE,
                trigger=TRIGGER,
                decisions=DECISIONS,
            ),
            frame_samples=q.FRAME,
            reread_prepend_ms=320,
            **analyze(root),
        )
    )
    # Reopen all frozen data before publishing. Never overwrite an earlier report.
    inputs(root)
    trigger.frozen(root, ARMS, SIDE)
    for entry in (TRIGGER, DECISIONS):
        sealed_report(root, entry)
    require(len(payload) <= LIMIT and source() == origin, "qd11_drift")
    if verify is None:
        publish(out, payload)
    require(
        read(out, LIMIT) == payload and (verify is None or sha(payload) == verify),
        "qd11_output",
    )
    return sha(payload)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    p.add_argument("--arm", nargs=4, action="append")
    p.add_argument("--reads", nargs=2, default=READS)
    p.add_argument("--house", nargs=2, default=HOUSE)
    args = p.parse_args(argv)
    try:
        print(
            run(
                args.root,
                args.out,
                args.verify,
                arms=args.arm or ARMS,
                reader=args.reads,
                receipts=args.house,
            )
        )
        return 0
    except exp.Invalid as error:
        tag = error.args[0] if len(error.args) == 1 else None
        if type(tag) is str and re.fullmatch(
            r"(?:qd[0-9]+|qr|ep|ea2)_[a-z_]{1,48}", tag
        ):
            print(tag)
            return 2
    except Exception:
        pass
    print("qd11_failed")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
