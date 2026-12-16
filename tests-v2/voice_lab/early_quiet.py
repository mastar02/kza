"""LP6. Compare the two sealed one-room LP4 replays, without any ASR."""

import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import corpus
import experiment as exp
import late_pressure as sealed
import late_pressure_inputs as lp
import late_pressure_score as score
import late_pressure_verify as verify
import onset_pressure as lp4
from experiment import Invalid, require
from rebind_reads import same

SCHEMA = "nexa-synthetic-early-quiet-v1"
B = "47a2268ba4d7902697801383b88dc60a84ab2f43bfa94deface4c2a41bd399af"
C = "e4b1729dfc44314d11bd64059afdbb8e55040d4223474ab7223d215afcf3c06d"
COMMIT = "cfe9cd9540adb94900b4a4fc747139339902a129"
TREE = "49c08289442dbc9a60ec2ffa5f1e232c7bc7815b"
LP4 = "e1864b8118528b84f8aeeaffae51d69ae4703f21696a834c91094cfa8ab27f63"
LP5 = dict(n=37, waves=30, actions=8, requests=12, controls=25, guard=18, holdout=19)
PREROLL = 15
EARLY = 20
FRAME_MS = 80
VETOES = ("lost_complete_request", "new_control", "exposed_marked", "more_multiple")
COHORTS = (
    "all",
    "requests",
    "actions",
    "queries",
    "on",
    "off",
    "other_requests",
    "controls",
)


def producers():
    # Compare the captured revisions even after restoration of the normal runtime.
    b = lp4.header("B")
    require(
        b["git"] == "f5483df8bf638e03884db476223111bfff40b7aa"
        and b["tree"] == "89b7a42dde5b79d51cd06011a0ae93010152c591"
        and sealed.git("rev-parse", COMMIT + ":" + sealed.NATIVE + "src") == TREE,
        "lp6_producer",
    )
    compiled = {
        name: lp.sha(
            subprocess.check_output(
                ["git", "show", COMMIT + ":" + sealed.NATIVE + name],
                cwd=exp.ROOT,
                env=exp.environment(),
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
        )
        for name in b["compiled"]
    }
    require(
        {k for k, pin in compiled.items() if pin != b["compiled"][k]}
        == {"tests/onset_pressure.rs", "src/runtime.rs"},
        "lp6_source_change",
    )
    return {"B": b, "C": dict(b, git=COMMIT, tree=TREE, arm="C", compiled=compiled)}


def _ends(t):
    return sorted(i for name in verify.TERMINAL for i in t[name])


def _voiced(tick):
    return lp.cache.probability(tick.vad) >= lp.native_score(0.35)


def _quiet(tick):
    low = lp.cache.probability(tick.vad) < lp.native_score(0.20)
    return low and 0 < tick.rms <= lp.native_score(0.004)


def _silence(ticks, start, after):
    """Check accessible LP3 evidence from the last consumed frame, exclusive."""
    require(
        start - after >= PREROLL
        and start + EARLY < len(ticks)
        and not any(map(_voiced, ticks[start - PREROLL : start]))
        and all(map(_quiet, ticks[start : start + EARLY + 1])),
        "lp6_not_quiet",
    )
    # With 15 unvoiced frames the retained window is exactly 15. This
    # rules out PrefixGuard's short gap, but not a clause in omitted audio.
    # Its most recent voiced frame may have 15..31 quiet successors.
    for stop in range(start - PREROLL, max(start - 32, after + 3), -1):
        clause = ticks[stop - 4 : stop]
        require(
            not all(map(_voiced, clause))
            or sum(t.rms >= lp.native_score(0.002) for t in clause) < 3,
            "lp6_prior_clause",
        )


def _audit(row, run, ticks, candidate):
    """Validate owners, suppressed crossings and every 20-frame rejection."""
    t = run["timeline"]
    require(not t["dropped"], "lp6_missing_owner")
    lp4.owners(row, run, ticks)
    ends = _ends(t)
    early = set()
    free = 0
    seen = set(t["detected"]) | set(t["blocked"])
    hits = {
        i
        for i, tick in enumerate(ticks)
        if lp.cache.probability(tick.score) >= lp.binder.THRESHOLD
    }
    if run["p"] is not None:
        hits.add(run["p"])
    for index, start in enumerate(t["detected"]):
        stop = ends[index] if index < len(ends) else len(ticks)
        require(start < stop, "lp6_empty_capture")
        hits.difference_update(range(start + 1, stop + 1))
        if stop in t["selected"]:
            clip = run["clips"][t["selected"].index(stop)]
            require(clip["start"] >= free * lp.FRAME, "lp6_reused_capture")
        if stop in t["no_speech"] and stop - start < 32:
            require(candidate and stop == start + EARLY, "lp6_wrong_duration")
            _silence(ticks, start, free)
            early.add(stop)
        free = stop + 1
    require(hits == seen, "lp6_crossings")
    return early


def _difference(left, right, early):
    """A new early endpoint must precede every other observable difference."""
    if same(left, right):
        return None
    a, b = left["timeline"], right["timeline"]
    require(early, "lp6_unexplained")
    stop = min(early)
    start = stop - EARLY
    require(
        a["states"][: stop + 1] == b["states"][: stop + 1]
        and start in a["detected"]
        and start in b["detected"]
        and stop not in _ends(a),
        "lp6_prior_transition",
    )
    for event in verify.EVENTS:
        expected = [i for i in a[event] if i <= stop]
        if event == "no_speech":
            expected.append(stop)
        require(expected == [i for i in b[event] if i <= stop], "lp6_prior_event")
    n = sum(i < stop for i in b["selected"])
    require(same(left["clips"][:n], right["clips"][:n]), "lp6_prior_publication")
    index = a["detected"].index(start)
    ends = _ends(a)
    before = ends[index] if index < len(ends) else None
    require(before is None or before > stop, "lp6_already_closed")
    return start, before


def _checked(row, pcm, ticks, left, right):
    meta = lp4.schedule(row, ticks)
    jobs = lp4.physical(meta)
    for side in (left, right):
        require(
            same({k: v for k, v in side.items() if k != "runs"}, meta),
            "schedule_mismatch",
        )
        verify.runs(
            {"id": side["id"], "runs": side["runs"]}, row | {"slots": jobs}, pcm, ticks
        )
    # runs() has already checked the last run as a byte-equivalent replica.
    for a, b in zip(left["runs"][:-1], right["runs"][:-1], strict=True):
        _audit(row, a, ticks, False)
        early = _audit(row, b, ticks, True)
        yield a, b, early, _difference(a, b, early)


def _metrics(row, ticks, left, right, early, first):
    before, after = [score.observe(row, run, ticks) for run in (left, right)]
    out, reasons = score.contrast(row, left, right, before, after)
    a, b = left["clips"], right["clips"]
    old, new = left["timeline"], right["timeline"]
    unmarked_a = [c["pcm"] for c in a if not c["cut"]]
    unmarked_b = [c["pcm"] for c in b if not c["cut"]]
    exposed = any(
        prior["cut"]
        and not current["cut"]
        and max(prior["start"], current["start"]) < min(prior["end"], current["end"])
        for prior in a
        for current in b
    )
    out.update(
        early_rejections=len(early),
        detection_change=int(old["detected"] != new["detected"]),
        publication_change=int(not same(a, b)),
        pcm_change=int([c["pcm"] for c in a] != [c["pcm"] for c in b]),
        unmarked_pcm_change=int(unmarked_a != unmarked_b),
        lost_complete_request=int(row["request"] and out["loss_complete"]),
        gained_complete_request=int(row["request"] and out["gain_complete"]),
        new_control=int(not row["request"] and not a and bool(b)),
        control_exposure=int("control_exposure" in reasons),
        exposed_marked=int(exposed),
        more_multiple=int("more_multiple" in reasons),
    )
    out["veto"] = int(any(out[v] for v in VETOES))
    for name, t, clips in (("before", old, a), ("after", new, b)):
        if t["detected"]:
            ends = _ends(t)
            if ends:
                out[name + "_first_closed"] += 1
                out[name + "_first_release_ms"] += (
                    ends[0] - t["detected"][0]
                ) * FRAME_MS
            else:
                out[name + "_first_open_at_eof"] += 1
        out[name + "_unmarked_clips"] += sum(not c["cut"] for c in clips)
        out[name + "_marked_clips"] += sum(c["cut"] for c in clips)
        onset, stop = (
            lp.PREFIX * lp.FRAME + row["onset"],
            lp.PREFIX * lp.FRAME + row["end"],
        )
        contacts = sum(c["start"] < stop and c["end"] > onset for c in clips)
        out[name + "_fragmented"] += int(contacts > 1)
    if first is not None:
        start, original = first
        out["early_pulse" if start == left["p"] else "early_natural"] += 1
        if original is None:
            out["original_open_at_eof"] += 1
        else:
            out["paired_releases"] += 1
            out["paired_before_ms"] += (original - start) * FRAME_MS
            out["paired_after_ms"] += EARLY * FRAME_MS
            out["paired_saved_ms"] += (original - start - EARLY) * FRAME_MS
    return out


def _groups(row):
    # validate_bank (via lp.inputs) binds the phrase index, label and flags.
    yield "all"
    if not row["request"]:
        yield "controls"
        return
    yield "requests"
    if row["action"]:
        yield "actions"
    label = corpus.phrases(row["split"])[int(row["id"].split("-")[2])][1]
    if label in ("time", "state", "temperature"):
        yield "queries"
    elif label in ("on", "room_on"):
        yield "on"
    elif label in ("off", "room_off"):
        yield "off"
    else:
        yield "other_requests"


def _combine(items):
    counts = Counter(n=0)
    for item in items:
        counts.update(item)
    for key in (
        "before_complete",
        "after_complete",
        "gain_complete",
        "loss_complete",
        "before_multiple",
        "after_multiple",
        "gain_published",
        "loss_published",
    ):
        counts.setdefault(key, 0)
    counts["waves"] = int(bool(counts["n"]))
    for k in (
        *VETOES,
        "veto",
        "gained_complete_request",
        "pcm_change",
        "unmarked_pcm_change",
        "detection_change",
        "publication_change",
        "changed",
    ):
        counts["waves_" + k] = int(bool(counts[k]))
    return counts


def aggregate(row, pcm, ticks, left, right):
    values = [
        _metrics(row, ticks, *pair) for pair in _checked(row, pcm, ticks, left, right)
    ]
    doubles = [item for item in values[1:] if item["before_multiple"]]
    require(
        not values[0]["before_multiple"]
        and all(item["before_clips"] == 2 for item in doubles),
        "lp6_lp5_subset",
    )
    parts = dict(
        grid=_combine(values),
        control=_combine(values[:1]),
        pressure=_combine(values[1:]),
        lp5=_combine(doubles),
    )
    seen = set()
    for slot in left["slots"]:
        index = slot["run"]
        part = _combine([] if index is None else [values[index]])
        part["attempts"] = 1
        part["alias"] = int(index is not None and index in seen)
        part["reason_" + slot["why"]] = 1
        seen.add(index)
        parts[f'{slot["anchor"]}_{slot["gap"]}'] = part
    return parts


def _groups_table():
    return {k: defaultdict(Counter) for k in COHORTS}


class Summary:
    def __init__(self):
        self.groups = _groups_table()
        self.banks = {bank: _groups_table() for bank in lp.SPLITS}

    def add(self, row, pcm, ticks, left, right):
        parts = aggregate(row, pcm, ticks, left, right)
        for group in _groups(row):
            for cells in (self.groups[group], self.banks[row["split"]][group]):
                for key, part in parts.items():
                    cells[key].update(part)

    def finish(self):
        grid = self.groups["all"]["grid"]
        lp5 = self.groups["all"]["lp5"]
        observed = dict(
            n=lp5["n"],
            waves=lp5["waves"],
            **{
                k: self.groups[k]["lp5"]["n"]
                for k in ("actions", "requests", "controls")
            },
            **{k: self.banks[k]["all"]["lp5"]["n"] for k in ("guard", "holdout")},
        )
        require(
            grid["waves"] == sum(lp.SPLITS.values()) and observed == LP5, "lp6_cohort"
        )
        return dict(
            groups=self.groups,
            banks=self.banks,
            vetoes={k: grid[k] for k in VETOES},
            veto=bool(grid["veto"]),
            production_authorized=False,
        )


def compare(root, path, b, c):
    require(b[1] == B and c[1] == C, "lp6_pins")
    paths = [path, Path(b[0]), Path(c[0])]
    require(
        len(set(paths)) == 3 and all(p.is_relative_to(root) for p in paths), "lp6_paths"
    )
    head, tools = sealed.identify()
    evaluator = exp.digest(Path(__file__))
    require(exp.digest(Path(lp4.__file__)) == LP4, "lp6_helper")
    frozen = sealed.parse(sealed.pinned(path, lp4.PLAN))
    require(
        same(frozen, sealed.plan(frozen["rows"], tools))
        and len(frozen["rows"]) == sum(lp.SPLITS.values()),
        "lp6_plan",
    )
    sources = producers()
    summary = Summary()
    for row, (actual, pcm, ticks), left, right in zip(
        frozen["rows"],
        lp.inputs(root),
        sealed.observations((*b, sources["B"]["git"]), sources["B"]),
        sealed.observations((*c, COMMIT), sources["C"]),
        strict=True,
    ):
        require(same(row, actual), "changed_wave_or_plan")
        summary.add(row, pcm, ticks, left, right)
    lp.proof.check_pins(dict(zip(paths, (lp4.PLAN, B, C), strict=True)))
    require(
        (head, tools) == sealed.identify()
        and exp.digest(Path(__file__)) == evaluator
        and exp.digest(Path(lp4.__file__)) == LP4,
        "changed_checkout",
    )
    return dict(
        schema=SCHEMA,
        plan=lp4.PLAN,
        producers=sources,
        observed={"B": B, "C": C},
        evaluator=evaluator,
        onset_pressure=LP4,
        **summary.finish(),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("plan", type=Path)
    for arm in ("b", "c"):
        parser.add_argument(
            "--" + arm, nargs=2, metavar=("JSONL", "SHA256"), required=True
        )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        root = sealed.external(args.root)
        require(args.report.is_relative_to(root), "lp6_destination")
        report = compare(root, args.plan, args.b, args.c)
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
                dict(sha256=pin, vetoes=report["vetoes"], production_authorized=False)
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
    raise SystemExit(main())
