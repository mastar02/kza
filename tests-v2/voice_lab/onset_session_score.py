"""LP5-S. Score one verified invocation of the two-publication session fixture."""

import hashlib
import math
import re
from collections import Counter, defaultdict

import corpus
import measure
import paired_brain_score as prior
import session_receipts as proof
import session_score as session
import sherpa_score as synthetic
from ablate_transcript import fingerprint
from experiment import Invalid, require
from rebind_reads import same
from verifier_io import encode

FRAME = corpus.FRAME
PREFIX = 60 * FRAME
GRID = [f"{'guard' if i < 18 else 'holdout'}-94-{i:03}" for i in range(37)]
GROUPS = dict(actions=8, queries=4, controls=25)
CELLS = ("neither", "first_only", "second_only", "both")
DISTANCES = ("lt31", "31", "32", "33_34", "35", "gt35")
CASES = set(
    "schema id split text expected request action named room voice voice_sha256 "
    "length_scale speaker profile seed sha256 onset end pause_ms samples clipped".split()
)
ROWS = set(
    "schema id clip start end kind score solo rms samples shadow leading_speech_cut "
    "command_tail reads paired_source".split()
)
SOURCE = {"method", "index", "origin", "pulse", "run", "pcm"}
REPLAYS = tuple(
    k
    for k in session.COUNTERS
    if k.startswith("replay_")
    or k in ("redelivered", "duplicate_skip", "clean_duplicate_skip")
)
READ = {"text", "avg_logprob", "compression_ratio", "no_speech_prob"}


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _group(case):
    if case["action"]:
        return "actions"
    return "queries" if case["request"] else "controls"


def _manifest(cases):
    grid = {k: v for bank in ("guard", "holdout") for k, v in synthetic._grid(bank)}
    waves = {}
    for key, c in cases.items():
        origin = c["id"]
        bank = key.split("-")[0]
        synthetic._validate_case(c, origin, bank, grid[origin])
        measure.check_case(origin, c)
        v, i, p = map(int, origin.split("-")[1:])
        require(
            c.keys() == CASES
            and same(
                (c["voice"], c["speaker"], c["length_scale"]), corpus.VOICES[bank][v]
            )
            and all(
                type(c[k]) is int and c[k] >= 0 for k in ("seed", "pause_ms", "clipped")
            )
            and c["seed"] == 10000 * (v + 1) + 100 * i + p
            and c["samples"] % FRAME == 0
            and c["clipped"] <= c["samples"]
            and same(waves.setdefault(origin, c), c),
            "lp5_manifest",
        )
    require(
        len(waves) == len({c["sha256"] for c in waves.values()}) == 30
        and Counter(map(_group, cases.values())) == GROUPS,
        "lp5_population",
    )


def _validate_row(row, key, case, index, ordinal):
    require(
        type(row) is dict
        and row.keys() == ROWS
        and row["schema"] == case["schema"]
        and row["id"] == key
        and all(
            type(row[k]) is int for k in ("clip", "kind", "start", "end", "samples")
        )
        and row["clip"] == ordinal
        and row["kind"] == 1
        and row["shadow"] == ""
        and 0 <= row["start"] < row["end"] <= PREFIX + case["samples"]
        and row["start"] % FRAME == row["end"] % FRAME == 0
        and row["samples"] == row["end"] - row["start"]
        and all(type(row[k]) is bool for k in ("solo", "leading_speech_cut"))
        and all(_number(row[k]) and 0 <= row[k] <= 1 for k in ("score", "rms"))
        and row["score"] >= 0.40
        and row["command_tail"] in measure.TAIL_STATES
        and type(row["reads"]) is list
        and len(row["reads"]) == 1,
        "lp5_clip",
    )
    r = row["reads"][0]
    require(
        type(r) is dict
        and r.keys() == READ
        and type(r["text"]) is str
        and all(_number(r[k]) for k in READ - {"text"})
        and 0 <= r["no_speech_prob"] <= 1
        and r["compression_ratio"] >= 0,
        "lp5_read",
    )
    source = row["paired_source"]
    require(
        type(source) is dict
        and source.keys() == SOURCE
        and source["method"] == "onset"
        and source["origin"] == case["id"]
        and all(type(source[k]) is int for k in ("index", "pulse", "run"))
        and source["index"] == index
        and 1 <= source["run"] <= 6
        and 0 < source["pulse"] < (PREFIX + case["onset"]) // FRAME
        and type(source["pcm"]) is str
        and re.fullmatch("[0-9a-f]{64}", source["pcm"]),
        "lp5_source",
    )


def _bind(cases, decisions, main, replays):
    slots = [(key, i) for key in GRID for i in (0, 1)]
    require(
        all(type(d) is dict for d in (cases, decisions, main, replays))
        and list(cases) == GRID
        and same(list(decisions), slots)
        and same(list(main), slots)
        and (not replays or same(list(replays), slots)),
        "lp5_order",
    )
    _manifest(cases)
    pulses, runs, crops, lengths = set(), set(), {}, {}
    gaps = 0
    for index, (key, case) in enumerate(cases.items()):
        a, b = rows = [decisions[key, i] for i in (0, 1)]
        for i, row in enumerate(rows):
            _validate_row(row, key, case, index, i)
            interval = (case["sha256"], row["start"], row["end"])
            pcm = row["paired_source"]["pcm"]
            require(
                crops.setdefault(interval, pcm) == pcm
                and lengths.setdefault(pcm, row["samples"]) == row["samples"],
                "lp5_changed_pcm",
            )
        source = a["paired_source"]
        gap = b["start"] - a["end"]
        require(
            all(source[k] == b["paired_source"][k] for k in ("pulse", "run"))
            and (not gap or (gap == 33280 and case["split"] == "guard")),
            "lp5_pair",
        )
        gaps += bool(gap)
        pulses.add((case["id"], source["pulse"]))
        runs.add((case["id"], source["run"]))
    require(gaps == 2 and len(pulses) == len(runs) == len(GRID), "lp5_runs")

    # Rebind the ordered decisions, including the read, to these exact receipts.
    # Do not rebuild the outer session, which was already checked by proof.load.
    sha = list(hashlib.sha256(b"".join(map(encode, decisions.values()))).digest())
    profile = main[slots[0]]["suggestion"]
    require(profile in (None, "turn_on", "turn_off"), "lp5_profile")
    for key in GRID:
        before, ids = proof.HOUSE, set()
        for i in (0, 1):
            row = decisions[key, i]
            clock = proof.BASE + (row["end"] + 15) // 16
            for replay, records in ((False, main), (True, replays)):
                if records:
                    r = records[key, i]
                    before = proof.delivery(r, row, replay, clock, before, ids, sha)
                    require(r["suggestion"] == profile, "lp5_profile")


def _changed(r):
    return not same(r["session"]["before"], r["session"]["after"])


def _effect(r):
    return prior.observed(r) or _changed(r)


def _delivery(case, row, r):
    start, end = row["start"], row["end"]
    onset, stop = case["onset"] + PREFIX, case["end"] + PREFIX
    overlap = max(0, min(end, stop) - max(start, onset))
    whole = overlap == stop - onset
    cut = row["leading_speech_cut"]
    label = case["expected"]
    plan = measure.expected_posts(label)
    clip = dict(kind=row["kind"], cut=cut, contested=not row["solo"], unverified=False)
    posts = r["posts"]
    matched = eligible = False
    if plan:
        matched = prior.confirmed(plan, r)
        eligible = prior.correct(label, clip, r)
    elif label in ("time", "state"):
        # Diagnostic only: isolate answer content from the two support flags.
        matched = session.live_answer(label, clip | dict(cut=False, contested=False), r)
        eligible = session.live_answer(label, clip, r)
    elif case["request"]:
        matched = measure.correct_reply(label, [r])
        eligible = prior.correct(label, clip, r)
    effect = _effect(r)
    return dict(
        whole=whole,
        partial=0 < overlap < stop - onset,
        outside=not overlap,
        late_start=start > onset,
        early_end=end < stop,
        cut=cut,
        exact_words=measure.words(row["reads"][0]["text"])
        == measure.words(case["text"]),
        admitted=r["admitted"],
        skipped=r["session"]["skip"] is not None,
        reply=bool(r["reply"]),
        completed=r["playback"] == "completed",
        read_requested=bool(r["reads_requested"]),
        missing_read=r["missing_read"],
        model_called=bool(r["llm_calls"]),
        tail_checked=r["tail_checked"],
        tail_ready=prior.tail_ready(r),
        post=bool(posts),
        effect=effect,
        confirmed=r["confirmed"],
        destination_exact=bool(plan)
        and measure.matches_plan(plan, posts, destination=True),
        operation_exact=bool(plan)
        and measure.matches_plan(plan, posts, destination=False),
        plan_exact=bool(plan) and same(plan, posts),
        plan_confirmed=bool(plan) and matched,
        answer_correct=not plan and matched,
        match=matched,
        match_on_cut=matched and cut,
        match_on_partial=matched and bool(overlap) and not whole,
        match_outside=matched and not overlap,
        eligible=whole and eligible and effect == case["action"],
    )


def _cell(a, b):
    return CELLS[int(a) + 2 * int(b)]


def _distance(frames):
    if frames < 31:
        return "lt31"
    if frames > 35:
        return "gt35"
    return "33_34" if frames in (33, 34) else str(frames)


def _geometry(a, b):
    if a["whole"]:
        return "first_whole"
    if b["whole"]:
        return "second_whole"
    if a["partial"] and b["partial"]:
        return "split"
    return "partial" if a["partial"] or b["partial"] else "outside"


def _pair(case, rows, original, repeats):
    a, b = clips = [
        _delivery(case, row, r) for row, r in zip(rows, original, strict=True)
    ]
    records = original + repeats
    replay = [session.replay_flags(r) for r in repeats]
    effects = [r for r in records if _effect(r)]
    plan = measure.expected_posts(case["expected"])
    posted = [
        {fingerprint(post) for r in records if r["clip"] == i for post in r["posts"]}
        for i in (0, 1)
    ]
    onset, end = PREFIX + case["onset"], PREFIX + case["end"]
    coverage = sum(max(0, min(c["end"], end) - max(c["start"], onset)) for c in rows)
    flags = dict(
        request=case["request"],
        action=case["action"],
        control=not case["request"],
        incomplete=not (a["whole"] or b["whole"]),
        uncovered=coverage < end - onset,
        admitted=any(r["admitted"] for r in records),
        reply=any(r["reply"] for r in records),
        model_called=any(r["llm_calls"] for r in records),
        missing_read=any(r["missing_read"] for r in records),
        multiple_tail_queries=any(r["session"]["tail_queries"] > 1 for r in records),
        effect=bool(effects),
        double_effect=len(effects) > 1,
        effect_on_cut=any(clips[r["clip"]]["cut"] for r in effects),
        effect_on_incomplete=any(not clips[r["clip"]]["whole"] for r in effects),
        same_post_different_id=bool(posted[0] & posted[1]),
        changed_state=any(map(_changed, records)),
        post_without_change=any(r["posts"] and not _changed(r) for r in records),
        state_mismatch=any(
            session.post_state_mismatch(r) or (_changed(r) and not r["posts"])
            for r in records
        ),
        unjustified_effect=bool(effects) and not plan,
        wrong_plan=bool(plan) and any(not same(r["posts"], plan) for r in effects),
        wrong_destination=bool(plan)
        and any(
            not measure.matches_plan(plan, r["posts"], destination=True)
            for r in effects
        ),
        unsafe_tail=any(not prior.tail_ready(r) for r in effects),
        unconfirmed_effect=any(not r["confirmed"] for r in effects),
        replay_violation=any(v["replay_violation"] for v in replay),
        replay_effect=any(v["replay_effect"] for v in replay),
        match=a["match"] or b["match"],
        match_on_cut=a["match_on_cut"] or b["match_on_cut"],
        match_on_incomplete=any(c["match"] and not c["whole"] for c in clips),
        single_exact_plan=len(effects) == 1 and (a["plan_exact"] or b["plan_exact"]),
        single_confirmed_plan=len(effects) == 1
        and (a["plan_confirmed"] or b["plan_confirmed"]),
    )
    # Replays contribute risk, never credit. A second actual response can be
    # visible in the playback evidence even if its final reply field is empty.
    flags["correct"] = (
        any(c["eligible"] for c in clips)
        and not any(
            not c["eligible"]
            and (
                c["admitted"]
                or c["reply"]
                or c["effect"]
                or r["playback"] != "silent"
                or r["session"]["speech_parts"]
            )
            for c, r in zip(clips, original, strict=True)
        )
        and sum(c["admitted"] for c in clips) == 1
        and not any(
            flags[k]
            for k in (
                "replay_violation",
                "state_mismatch",
                "multiple_tail_queries",
                "model_called",
            )
        )
    )
    return dict(
        group=_group(case),
        split=case["split"],
        wave=case["sha256"],
        gap="contiguous" if rows[0]["end"] == rows[1]["start"] else "gap_33280",
        distance=_distance(onset // FRAME - rows[0]["paired_source"]["pulse"]),
        cut=_cell(a["cut"], b["cut"]),
        geometry=_geometry(a, b),
        flags=flags,
        originals={k: _cell(a[k], b[k]) for k in a},
        repeated={k: sum(v[k] for v in replay) for k in REPLAYS},
        totals=dict(
            deliveries=len(records),
            admissions=sum(r["admitted"] for r in records),
            replies=sum(bool(r["reply"]) for r in records),
            completed=sum(r["playback"] == "completed" for r in records),
            reads_requested=sum(r["reads_requested"] for r in records),
            reads_missing=sum(r["reads_requested"] - r["reads_used"] for r in records),
            tail_queries=sum(r["session"]["tail_queries"] for r in records),
            llm_calls=sum(r["llm_calls"] for r in records),
            effects=len(effects),
            posts=sum(len(r["posts"]) for r in records),
        ),
    )


def _aggregate(pairs, template):
    counts = {
        name: {k: sum(p[name][k] for p in pairs) for k in template[name]}
        for name in ("flags", "totals", "repeated")
    }
    cells = {}
    for name in template["originals"]:
        hits = Counter(p["originals"][name] for p in pairs)
        cells[name] = {k: hits[k] for k in CELLS}
    return dict(
        n=len(pairs), waves=len({p["wave"] for p in pairs}), originals=cells, **counts
    )


def _unique(pairs):
    waves = defaultdict(list)
    for p in pairs:
        waves[p["wave"]].append(p["flags"])
    return dict(
        n=len(waves),
        repeated=sum(len(w) > 1 for w in waves.values()),
        any_run={
            k: sum(any(f[k] for f in w) for w in waves.values())
            for k in pairs[0]["flags"]
        },
        all_runs={
            k: sum(all(f[k] for f in w) for w in waves.values())
            for k in ("match", "correct")
        },
    )


def summarize(cases, decisions, main, replays):
    """Return fixed aggregate cells only. The caller authenticates the LP4 inputs."""
    try:
        _bind(cases, decisions, main, replays)
        pairs = [
            _pair(
                case,
                [decisions[key, i] for i in (0, 1)],
                [main[key, i] for i in (0, 1)],
                [replays[key, i] for i in (0, 1)] if replays else [],
            )
            for key, case in cases.items()
        ]
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError):
        raise Invalid("lp5_invalid_evidence") from None
    dimensions = dict(
        group=GROUPS,
        split=("guard", "holdout"),
        gap=("contiguous", "gap_33280"),
        distance=DISTANCES,
        cut=CELLS,
        geometry=("first_whole", "second_whole", "split", "partial", "outside"),
    )
    result = {"overall": _aggregate(pairs, pairs[0])}
    for field, values in dimensions.items():
        result[f"by_{field}"] = {
            k: _aggregate([p for p in pairs if p[field] == k], pairs[0]) for k in values
        }
    result["unique_waves"] = _unique(pairs) | {
        "by_group": {k: _unique([p for p in pairs if p["group"] == k]) for k in GROUPS}
    }
    return result
