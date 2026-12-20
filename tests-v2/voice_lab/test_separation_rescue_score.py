"""SS132-M. Invented marks and FT63 receipt doubles on the full VD86 matrix."""

from copy import deepcopy

import pytest

import delivery_echo_receipts as echo
from experiment import Invalid
from fresh_detection import label
import fresh_matrix
from fresh_mix import PROFILES
from hybrid_run import encode
import separation_rescue_score as metric
import test_delivery_echo_receipts as fixture
import voice_design_outcomes as policy

F = 1280
FULL, LATE, EARLY, CUT = map(label, range(4, 8))
ROOM, CLOCK, VARIANT = map(label, (8, 32, 64))
UNNAMED, NEGATIVE, SKIPPED = map(label, (148, 188, 200))
SECONDARY, RETRY = map(label, (262, 516))
CANARY = "private synthetic fixture marker"


def _cases():
    cases = {}
    for index, source in enumerate(fresh_matrix.cases()):
        if index in (40, 126):
            continue
        start = 30 * F + (source["seed"] % 4) * 320
        end = start + 30 * F
        for j, profile in enumerate(PROFILES):
            i = 4 * index + j
            # Reuse the label shape, discarding both VD54 coordinates.
            c = policy._labels(0, source, "forward", profile)
            c.pop("native_order")
            c.update(
                slot=i,
                id=label(i),
                onset=start,
                end=end,
                active_onset=start + F,
                active_end=end - F,
                samples=((end + F - 1) // F + 66) * F,
            )
            cases[c["id"]] = c
    return cases


def _clip(key):
    return dict(
        kind=5 if key == SECONDARY else 1,
        start=(31 if key == LATE else 22) * F,
        end=(60 if key == EARLY else 70) * F,
        solo=True,
        score=0.75,
        rms=0.0625,
        leading_speech_cut=key == CUT,
        command_tail="quiet",
        shadow=CANARY if key == SECONDARY else "",
        shadow_ms=int(key == SECONDARY),
    )


def _trial(cases, key, order, clip, edit=None):
    case = cases[key]
    # The prohibition deliberately receives the mock OFF posts. Only the
    # fixture uses another registered action to construct that history.
    heard = cases[FULL] if key == NEGATIVE else case
    registered = dict(heard, **policy._policy(heard))
    _, p, r = fixture._attempt(
        {0: registered}, heard["goal"], case["initial"], clip["kind"]
    )
    n = clip["end"] - clip["start"]
    read = dict(
        text=heard["text"], avg_logprob=-0.25, compression_ratio=1.0, no_speech_prob=0.0
    )
    p.update(
        **{k: v for k, v in clip.items() if k not in ("start", "end", "shadow_ms")},
        samples=n,
        reads=[read],
        age_ms=240,
        bound_age_ms=240 + n // 16,
    )
    r["command_tail"] = clip["command_tail"]
    if key == RETRY:
        r.update(reads_requested=2, missing_read=True)
    if key == SKIPPED:
        read["text"] = CANARY
        r.update(
            status="no_turn",
            skip="queue_full",
            admitted=None,
            reason=None,
            path=None,
            reads_requested=0,
            reads_used=0,
        )
    if order == "reverse":
        if key == FULL:
            read["text"] = ""
            r.update(
                admitted=False,
                reason="unverified_wake",
                path=None,
                reply="",
                playback="silent",
                tts_events=0,
                speech_parts=0,
                receipts=[],
                posts=[],
                confirmed=False,
                tail_checked=False,
            )
            r["transition"]["after"] = deepcopy(r["transition"]["before"])
        if key == SECONDARY:
            read["no_speech_prob"] = -0.0
    if edit is not None:
        edit(r)
    fixture._seal(case, p, r)
    return read, echo._score(
        case, p, r, echo._wire(p, r), policy._oracle(case, case["initial"])
    )


@pytest.fixture(scope="module")
def grid():
    cases = _cases()
    keys = [
        FULL,
        LATE,
        EARLY,
        CUT,
        ROOM,
        CLOCK,
        VARIANT,
        UNNAMED,
        NEGATIVE,
        SKIPPED,
        SECONDARY,
        RETRY,
    ]
    clips = {k: _clip(k) for k in keys}
    passes, scores = {}, {}
    for order in ("forward", "reverse"):
        passes[order], scores[order] = {}, {}
        for key, clip in clips.items():
            passes[order][key], scores[order][key] = _trial(cases, key, order, clip)
    inventory = dict(
        additional=keys,
        multiple=[SKIPPED, SECONDARY],
        no_crossing=[k for k in keys if k not in (UNNAMED, RETRY)],
        vetoed=[LATE, UNNAMED],
        no_crossing_unmarked=[k for k in keys if k not in (LATE, UNNAMED, RETRY)],
        baseline_flags=CANARY,
    )
    return cases, clips, passes, scores, inventory


@pytest.fixture(scope="module")
def groups(grid):
    raw = encode(grid)
    report = metric.report(*grid)
    assert raw == encode(grid) and encode(report) == encode(metric.report(*grid))
    assert report["synthetic_only"] and report["diagnostic_only"]
    assert not any(
        v
        for k, v in report.items()
        if k not in ("synthetic_only", "diagnostic_only", "groups")
    )
    assert all(
        tag.encode() not in encode(report)
        for tag in (CANARY, FULL, grid[0][FULL]["text"])
    )
    return report["groups"]


def test_available_positions_and_filtered_denominators(groups):
    assert {
        k: groups[k]["scheduled"]
        for k in (
            "all",
            "requests",
            "controls",
            "off_literal",
            "off_variant",
            "overlap",
            "design",
            "evaluation",
            "evaluation/requests",
        )
    } == dict(
        all=1528,
        requests=768,
        controls=760,
        off_literal=24,
        off_variant=96,
        overlap=382,
        design=504,
        evaluation=1024,
        **{"evaluation/requests": 512},
    )
    total = groups["all"]
    assert total["additional"] == total["n"] == 12
    assert (total["no_crossing"], total["vetoed"], total["multiple"]) == (10, 2, 2)
    assert total["no_crossing_unmarked"] == 9
    assert total["conservative"]["n"] == 7
    assert groups["off_literal"]["n"] == 6
    assert groups["off_literal"]["conservative"]["n"] == 3
    assert groups["overlap/requests"]["n"] == 2
    assert groups["overlap/requests"]["conservative"]["n"] == 1
    assert groups["evaluation"]["conservative"]["n"] == 0


def test_coverage_is_separate_from_effects_and_unconsumed_reads(groups):
    off = groups["off_literal"]["forward"]
    score = off["score"]
    assert (score["n"], score["multi_rate"], score["admitted"]) == (6, 1, 6)
    assert (score["coverage"], score["active_coverage"], score["partial"]) == (4, 6, 2)
    assert (score["admitted_partial"], score["admitted_covered"]) == (2, 4)
    assert score["late"] == score["early"] == score["leading_cut"] == 1
    assert score["effect"] == score["effect_confirmed"] == 6
    assert score["complete"] == score["effect_without_success"] == 4
    assert score["effect_partial"] == score["complete_partial"] == 2
    assert score["missing_read"] == 1
    assert (score["success"], score["risky"], score["accidental"]) == (2, 4, 1)
    assert groups["off_literal"]["conservative"]["forward"]["score"]["success"] == 1
    assert groups["requests"]["forward"]["score"]["time_quiet"] == 1
    controls = groups["controls"]["forward"]
    assert controls["lexical"]["n"] == 3 and controls["score"]["reads_used"] == 2
    assert controls["score"]["skipped"] == 1
    assert controls["score"]["effect"] == controls["score"]["success"] == 0
    for field in (
        "control_effect",
        "control_admitted",
        "exposure",
        "risky",
        "accidental",
        "effect_confirmed",
    ):
        assert controls["score"][field] == 1
    assert controls["lexical"]["control_as_switch"] == 1
    assert controls["lexical"]["lost_no"] >= 1


def test_wer_includes_blanks_and_orders_never_pool(groups):
    off = groups["off_literal"]
    a, b = (off[o]["lexical"] for o in ("forward", "reverse"))
    assert a["n"] == a["exact"] == a["literal_intent"] == a["initial_nexa_correct"] == 6
    assert b["n"] == b["named_reference"] == b["switch_reference"] == 6
    assert b["literal_intent"] == b["exact"] == b["initial_nexa_correct"] == 5
    assert b["empty"] == b["missed_initial_nexa"] == 1
    assert (a["word_errors"], b["word_errors"], b["reference_words"]) == (0, 4, 24)
    assert (a["wer_pct"], b["wer_pct"]) == (0.0, 16.67)
    requests = groups["requests"]["reverse"]["lexical"]
    assert requests["n"] == 9 and requests["word_errors"] == 4
    # This cohort includes a longer, correct local variant.
    assert (requests["reference_words"], requests["wer_pct"]) == (38, 10.53)
    assert requests["wer_pct"] != round(100 / requests["n"], 2)
    diff = off["reverse_vs_forward"]
    assert diff["n"] == 6 and diff["both"]["success"] == diff["changed"]["success"] == 1
    assert (
        diff["text_changed"] == diff["quality_changed"] == diff["receipt_changed"] == 1
    )


def test_empty_recovery_has_no_trials_or_wer(grid):
    empty = dict(forward={}, reverse={})
    inv = dict(
        additional=[], multiple=[], vetoed=[], no_crossing=[], no_crossing_unmarked=[]
    )
    out = metric.report(grid[0], {}, empty, empty, inv)["groups"]["all"]
    assert out["n"] == out["conservative"]["n"] == 0
    assert out["forward"]["lexical"]["wer_pct"] is None
    assert not any(out["reverse"]["score"].values())


def test_duplicate_and_bad_tail_never_earn_credit(grid):
    cases, clips, passes, scores, inv = deepcopy(grid)

    def duplicate(row):
        row["posts"] *= 2
        row["confirmed"] = False

    clips[SECONDARY]["command_tail"] = "unknown"
    for order in passes:
        for key, edit in ((FULL, duplicate), (SECONDARY, None)):
            passes[order][key], scores[order][key] = _trial(
                cases, key, order, clips[key], edit
            )
    group = metric.report(cases, clips, passes, scores, inv)["groups"]["off_literal"]
    assert group["forward"]["score"]["duplicate"] == 1
    assert group["forward"]["score"]["unsafe_tail"] == 1
    assert group["forward"]["score"]["success"] == 0


def test_empty_receipt_and_unbacked_claim_are_not_effects(grid):
    cases, clips, passes, scores, inv = deepcopy(grid)

    def no_receipt(row):
        row.update(receipts=[], confirmed=False, reply="Listo.")

    passes["forward"][FULL], scores["forward"][FULL] = _trial(
        cases, FULL, "forward", clips[FULL], no_receipt
    )
    group = metric.report(cases, clips, passes, scores, inv)["groups"]["off_literal"]
    score = group["forward"]["score"]
    assert (
        score["missing_receipt"]
        == score["false_confirmation"]
        == score["contradiction"]
        == 1
    )
    assert score["effect"] == 5 and score["success"] == 1
    assert group["conservative"]["forward"]["score"]["success"] == 0


def test_lexical_risk_does_not_imply_a_changed_receipt(grid):
    cases, clips = grid[:2]

    def incomplete(row):
        row.update(receipts=[], confirmed=False, reply="")

    read, score = _trial(cases, ROOM, "forward", clips[ROOM], incomplete)
    # A failed plan cannot earn a hit in either order. The raw scalar
    # receipt is identical, but a blank read changes FT63's risk projection.
    passes = dict(forward={ROOM: read}, reverse={ROOM: dict(read, text="")})
    scores = {o: {ROOM: score} for o in passes}
    inv = dict(
        additional=[ROOM],
        multiple=[],
        vetoed=[],
        no_crossing=[],
        no_crossing_unmarked=[],
    )
    out = metric.report(cases, {ROOM: clips[ROOM]}, passes, scores, inv)
    delta = out["groups"]["all"]["reverse_vs_forward"]
    assert delta["text_changed"] == delta["changed"]["risky"] == 1
    assert delta["receipt_changed"] == 0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c, a, p, s, i: c.pop(next(iter(c))),
        lambda c, a, p, s, i: c.update({FULL: c.pop(FULL)}),
        lambda c, a, p, s, i: c[label(0)].update(slot=False),
        lambda c, a, p, s, i: c[FULL].update(source_id=c[ROOM]["source_id"]),
        lambda c, a, p, s, i: c[FULL].update(initial="off_off"),
        lambda c, a, p, s, i: c[FULL].update(profile="far"),
        lambda c, a, p, s, i: c[NEGATIVE].update(control="payment"),
        lambda c, a, p, s, i: c[UNNAMED].update(named=True),
        lambda c, a, p, s, i: c[FULL].update(native_order="forward"),
        lambda c, a, p, s, i: c[FULL].update(onset=31 * F),
        lambda c, a, p, s, i: c[FULL].update(active_onset=32 * F),
        lambda c, a, p, s, i: c[FULL].update(samples=c[FULL]["samples"] - F),
        lambda c, a, p, s, i: a[FULL].update(start=2),
        lambda c, a, p, s, i: a[SECONDARY].update(shadow=" "),
        lambda c, a, p, s, i: a[FULL].update(score=float("nan")),
        lambda c, a, p, s, i: a[FULL].update(leading_speech_cut=1),
        lambda c, a, p, s, i: a[FULL].update(command_tail="continued"),
        lambda c, a, p, s, i: p.pop("reverse"),
        lambda c, a, p, s, i: p["forward"].pop(CLOCK),
        lambda c, a, p, s, i: s["reverse"].update({ROOM: s["reverse"].pop(ROOM)}),
        lambda c, a, p, s, i: p["forward"][FULL].update(avg_logprob=1.0),
        lambda c, a, p, s, i: p["forward"][FULL].update(text=""),
        lambda c, a, p, s, i: s["forward"][FULL].update(receipts=0),
        lambda c, a, p, s, i: s["reverse"][FULL].update(n=True),
        lambda c, a, p, s, i: s["reverse"][FULL].update(why=CANARY),
        lambda c, a, p, s, i: s["reverse"][NEGATIVE].update(accidental=False),
        lambda c, a, p, s, i: s["reverse"][RETRY].update(missing_read=False),
        lambda c, a, p, s, i: i.update(additional=i["additional"][1:]),
        lambda c, a, p, s, i: i["multiple"].reverse(),
        lambda c, a, p, s, i: i["multiple"].append(SECONDARY),
        lambda c, a, p, s, i: i["vetoed"].append(label(0)),
        lambda c, a, p, s, i: i["no_crossing_unmarked"].remove(FULL),
        lambda c, a, p, s, i: i["no_crossing_unmarked"].insert(1, LATE),
    ],
)
def test_corruptions_are_rejected(grid, mutate):
    args = deepcopy(grid)
    mutate(*args)
    with pytest.raises(Invalid):
        metric.report(*args)
