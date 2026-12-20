"""SS120-M. Invented BA1 manifests, first clips and sealed FT63-J replies."""

from collections import UserString
from copy import deepcopy

import pytest

import delivery_echo_receipts as echo
from experiment import Invalid
from hybrid_run import encode, sha
import journey_inputs as journey
import separation_score as metric
import test_delivery_echo_receipts as attempts
import test_transfer_score as synthetic

matrix = synthetic.matrix
F = 1280
SIZES = dict(native=312, noisy=398, clean=361, enhance=335)
OFF = tuple(f"tune-{v}-001-{p}" for v in range(3) for p in range(2))
UNNAMED = "tune-0-017-0"
WITHDRAW = "holdout-0-024-0"
NEGATIVE = "tune-0-056-0"
CANARY = "synthetic-fixture-content"


def _clip(key, arm):
    secondary = key == OFF[0]
    c = dict(
        start=16 * F,
        end=78 * F,
        kind=5 if secondary else 1,
        score=0.75,
        rms=0.0625,
        solo=True,
        leading_speech_cut=False,
        command_tail="quiet",
        shadow=CANARY if secondary else "",
        shadow_ms=int(secondary),
    )
    if arm == "clean":
        if key == OFF[2]:
            c["start"] = 31 * F
        if key == OFF[3]:
            c["end"] = 55 * F
        if key == OFF[4]:
            c["leading_speech_cut"] = True
    return c


def _trial(cases, arm, order, key, clip, *, edit=None):
    c = cases[key]
    kind = clip["kind"]
    _, p, r = attempts._attempt({0: c}, c["goal"], c["initial"], kind)
    read = dict(
        text=c["text"], avg_logprob=-0.25, compression_ratio=1.0, no_speech_prob=0.0
    )
    samples = clip["end"] - clip["start"]
    p.update(
        leading_speech_cut=clip["leading_speech_cut"],
        shadow=clip["shadow"],
        score=clip["score"],
        rms=clip["rms"],
        samples=samples,
        reads=[read],
        age_ms=240,
        bound_age_ms=240 + samples // 16,
    )
    if arm == "clean":
        if key == OFF[5]:
            r["playback"] = "cancelled"
        if key == WITHDRAW:
            r.update(
                admitted=True,
                reason=None,
                reply=CANARY,
                playback="completed",
                tts_events=2,
                speech_parts=1,
            )
        if key == NEGATIVE:
            # A switch despite the prohibition. Seal for the control, not the request.
            _, _, r = attempts._attempt(cases, "f02", c["initial"], kind)
            read["text"] = synthetic.OFF
    if arm == "enhance" and key == OFF[0]:
        r.update(
            status="no_turn",
            skip="queue_full",
            admitted=None,
            path=None,
            reason=None,
            multi_rate_gate=None,
            reply="",
            playback="silent",
            speech_parts=0,
            tts_events=0,
            reads_requested=0,
            reads_used=0,
            receipts=[],
            posts=[],
            confirmed=False,
            tail_checked=False,
        )
        r["transition"]["after"] = deepcopy(r["transition"]["before"])
    if arm == "enhance" and key == UNNAMED:
        r["posts"] = [echo._FORECAST]
    if arm == "noisy" and order == "reverse":
        if key == OFF[0]:
            read["text"] += "!"
        if key == OFF[1]:
            read["text"] = ""
            r.update(
                admitted=False,
                reason="unverified_wake",
                path=None,
                reply="",
                playback="silent",
                speech_parts=0,
                tts_events=0,
                receipts=[],
                posts=[],
                confirmed=False,
                tail_checked=False,
            )
            r["transition"]["after"] = deepcopy(r["transition"]["before"])
        if key == OFF[2]:
            read["no_speech_prob"] = -0.0
        if key == OFF[3]:
            r.update(reads_requested=2, missing_read=True)
    if edit is not None:
        edit(r)
    attempts._seal(c, p, r)
    return read, echo.verify(c, p, r)


@pytest.fixture(scope="module")
def grid(matrix):
    clips = {}
    requests = {k for k, c in matrix.items() if c["request"]}
    controls = [WITHDRAW, NEGATIVE, UNNAMED]
    controls += [k for k in matrix if k not in requests and k not in controls]
    passes, scores = ({o: {} for o in ("forward", "reverse")} for _ in range(2))
    for arm, n in SIZES.items():
        selected = requests.copy()
        if arm == "native":
            selected.remove(OFF[0])
        if arm == "clean":
            selected.remove(OFF[1])
        selected.update(controls[: n - len(selected)])
        clips[arm] = {k: _clip(k, arm) for k in matrix if k in selected}
        for order in passes:
            reads, results = {}, {}
            for key, clip in clips[arm].items():
                reads[key], results[key] = _trial(matrix, arm, order, key, clip)
            passes[order][arm], scores[order][arm] = reads, results
    return matrix, clips, passes, scores


@pytest.fixture(autouse=True)
def seal(matrix, monkeypatch):
    monkeypatch.setattr(journey, "MATRIX", synthetic.FAKE)


@pytest.fixture(scope="module")
def result(grid):
    before = sha(encode(grid))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(journey, "MATRIX", synthetic.FAKE)
        out = metric.report(*grid)
    assert sha(encode(grid)) == before
    return out


def test_population_and_counters(grid, result):
    cases, clips, _, scores = grid
    groups = result["groups"]
    assert (
        groups["all"]["requests"],
        groups["all"]["controls"],
        groups["all"]["unnamed"],
    ) == (222, 982, 602)
    for label, n in (
        ("all", 1204),
        ("split/holdout", 280),
        ("split/holdout/request", 120),
        ("profile/overlap/request", 30),
        ("profile/overlap/control", 184),
        ("off_literal", 6),
        ("off_variant", 22),
        ("control/withdrawal", 32),
        ("control/prohibition", 88),
        ("control/unaddressed", 602),
    ):
        assert groups[label]["scheduled"] == n
    for name, n in SIZES.items():
        arm = groups["all"]["arms"][name]
        assert arm["delivered"] == len(clips[name]) == n
        assert arm["absent"] == len(cases) - n
        for order, trials in scores.items():
            score = arm[order]["score"]
            assert score["n"] == score["coverage"] + score["partial"] == n
            assert score["success"] <= score["complete"] <= score["hit"]
            for field in next(iter(trials[name].values())):
                assert score[field] == sum(r[field] for r in trials[name].values())

    def numeric(x):
        return type(x) in (int, float, bool) or (
            type(x) is dict and all(type(k) is str and numeric(v) for k, v in x.items())
        )

    assert numeric(result) and result["synthetic_only"] and result["diagnostic_only"]
    assert not any(
        result[k]
        for k in (
            "physical_actions_measured",
            "production_authorized_by_report",
            "deadlines_observed",
            "independent_validation",
        )
    )
    raw = encode(result)
    assert len(raw) < 5 << 20
    for token in (
        CANARY,
        synthetic.OFF,
        UNNAMED,
        OFF[0],
        cases[UNNAMED]["sha256"],
        "escritorio",
    ):
        assert token.encode() not in raw


def test_matched_effect_is_not_complete_coverage_or_a_complete_reply(result):
    arms = result["groups"]["off_literal"]["arms"]
    clean = arms["clean"]["forward"]
    before = arms["native"]["forward"]["score"]
    row = clean["score"]
    assert before["success"] == before["n"] == row["n"] == 5
    assert row["confirmed"] == row["effect"] == row["device_posts"] == 5
    assert row["late"] == row["early"] == row["leading_cut"] == 1
    assert (
        row["effect_partial"]
        == row["confirmed_partial"]
        == row["complete_partial"]
        == 2
    )
    assert row["risky"] == 3 and row["accidental"] == 1
    assert (row["hit"], row["complete"], row["success"]) == (4, 3, 1)
    assert row["effect_without_success"] == 4
    delta = clean["vs_native"]
    assert (delta["n"], delta["paired_deliveries"], delta["clip_bounds_changed"]) == (
        6,
        4,
        2,
    )
    assert delta["gained"]["delivered"] == delta["lost"]["delivered"] == 1
    assert delta["gained"]["success"] == 1 and delta["lost"]["success"] == 5
    assert delta["gained"]["risky"] == 3 and delta["lost"]["risky"] == 0
    assert arms["clean"]["reverse_vs_forward"]["wire_or_receipt_changed"] == 0


def test_micro_wer_distinguishes_absence_and_blank_without_changing_denominator(result):
    arms = result["groups"]["all"]["arms"]
    native = arms["native"]["forward"]
    total = native["requests_all"]
    seen = native["requests_delivered"]
    assert total["n"] == 222 and seen["n"] == 221
    assert total["reference_words"] == 1202 and seen["reference_words"] == 1198
    assert total["empty"] == seen["empty"] == seen["word_errors"] == 0
    assert total["word_errors"] == 4 and total["wer_pct"] == round(400 / 1202, 2)
    assert total["initial_nexa_correct"] == total["exact"] == seen["exact"] == 221
    assert total["verb_reference"] == seen["verb_reference"] + 1
    assert total["verb_exact"] == seen["verb_reference"]
    reverse = arms["noisy"]["reverse"]
    assert (
        reverse["requests_all"] == reverse["requests_delivered"] == dict(total, empty=1)
    )
    assert arms["noisy"]["forward"]["requests_all"]["exact_pct"] == 100
    assert not any(native["vs_native"]["gained"].values())
    assert not any(native["vs_native"]["lost"].values())


def test_disjoint_changes_in_text_words_quality_and_receipt(result):
    pair = result["groups"]["off_literal"]["arms"]["noisy"]["reverse_vs_forward"]
    assert pair["n"] == pair["paired_deliveries"] == 6
    assert pair["text_changed"] == 2 and pair["words_changed"] == 1
    assert pair["quality_only"] == pair["quality_changed"] == 1
    assert pair["wire_changed"] == 3 and pair["receipt_changed"] == 2
    assert pair["receipt_fields_changed"]["reads_requested"] == 1
    assert pair["wire_or_receipt_changed"] == 4
    assert pair["lost"]["request_exact"] == pair["gained"]["missing_read"] == 1
    assert pair["lost"]["success"] == 2 and not pair["gained"]["success"]


def test_acoustic_reference_control_admission_and_effect_have_different_meanings(
    result,
):
    def clean(label):
        return result["groups"]["control" + label]["arms"]["clean"]["forward"]

    control = clean("")
    assert not any(control["requests_all"].values())
    assert "wer_pct" not in control["requests_delivered"]
    row = control["score"]
    assert row["request_exact"] == row["request_verb_exact"] == row["success"] == 0
    assert row["control_admitted"] == row["exposure"] == 2
    assert row["control_effect"] == row["accidental"] == row["risky"] == 1
    assert row["effect"] == 0 and row["confirmed"] == 1
    withdrawn = clean("/withdrawal")["score"]
    assert withdrawn["exposure"] == withdrawn["control_admitted"] == 1
    assert withdrawn["acoustic_false_positive"] == withdrawn["attempted"] == 0
    unaddressed = clean("/unaddressed")["score"]
    assert unaddressed["acoustic_false_positive"] == unaddressed["n"] > 0
    assert unaddressed["control_admitted"] == unaddressed["exposure"] == 0
    denied = clean("/prohibition")["score"]
    assert denied["control_as_switch"] == denied["control_switch_lost_marker"] == 1
    assert denied["device_posted"] == denied["control_effect"] == 1


def test_failed_to_consume_a_supplied_read_and_forecast_are_not_device_writes(result):
    def enhanced(name):
        return result["groups"][name]["arms"]["enhance"]["forward"]

    off = enhanced("off_literal")
    assert off["requests_delivered"]["exact"] == off["score"]["reads_provided"] == 6
    assert off["score"]["skipped"] == off["score"]["bad_gate"] == 1
    assert off["score"]["reads_used"] == off["score"]["success"] == 5
    c = enhanced("control/unaddressed")["score"]
    assert c["posts"] == c["forecast_posts"] == c["exposure"] == 1
    assert c["device_posts"] == c["attempted"] == c["risky"] == 0


@pytest.mark.parametrize(
    "drift", ["extra_arm", "extra_order", "reversed_arm", "missing_arm"]
)
def test_closed_axes(grid, drift):
    cases, clips, passes, scores = grid
    if drift == "extra_arm":
        clips = clips | {CANARY: {}}
    if drift == "extra_order":
        scores = scores | {CANARY: {}}
    if drift == "reversed_arm":
        passes = dict(passes, reverse=dict(reversed(passes["reverse"].items())))
    if drift == "missing_arm":
        scores = dict(scores, forward={})
    with pytest.raises(Invalid, match="^ss120m_grid$"):
        metric.report(cases, clips, passes, scores)


@pytest.mark.parametrize(
    "source", ["clips", "reads", "receipts", "foreign_case", "joint_hole"]
)
def test_slots_cannot_be_reordered_or_deleted_even_together(grid, source):
    cases, clips, passes, scores = grid

    def corrupt(view):
        data = dict(view["native"])
        if source == "joint_hole":
            data.pop(OFF[1])
        elif source == "foreign_case":
            data[CANARY] = data.pop(OFF[1])
        else:
            data = dict(reversed(data.items()))
        return dict(view, native=data)

    if source in ("clips", "foreign_case", "joint_hole"):
        clips = corrupt(clips)
    if source in ("reads", "joint_hole"):
        passes = {k: corrupt(v) for k, v in passes.items()}
    if source in ("receipts", "joint_hole"):
        scores = {k: corrupt(v) for k, v in scores.items()}
    with pytest.raises(Invalid, match="^ss120m_alignment$"):
        metric.report(cases, clips, passes, scores)


def test_canonical_matrix_is_rebuilt(grid):
    cases, *rest = grid
    for bad in (
        dict(reversed(cases.items())),
        cases | {OFF[0]: dict(cases[OFF[0]], cohort="control")},
    ):
        with pytest.raises(Invalid, match="^ft57bs_matrix$"):
            metric.report(bad, *rest)


@pytest.mark.parametrize(
    "edit,code",
    [
        (dict(kind=True), "clip"),
        (dict(shadow=CANARY), "clip"),
        (dict(score=float("nan")), "clip"),
        (dict(rms=-1), "clip"),
        (dict(kind=5, score=0.5), "clip"),
        (dict(command_tail=CANARY), "clip"),
        (dict(command_tail=None), "clip"),
        (dict(command_tail=UserString("quiet")), "clip"),
        (dict(leading_speech_cut=0), "clip"),
        (dict(shadow_ms=1), "clip"),
        (dict(kind=5, shadow_ms=-1), "clip"),
        (dict(kind=5, shadow_ms=2**32), "clip"),
        (dict(kind=5, shadow_ms=True), "clip"),
        (dict(kind=5, shadow="x\x00"), "clip"),
        (dict(kind=5, shadow="é" * 4097), "clip"),
        (dict(solo=1), "clip"),
        (dict(start=F + 1), "clip"),
        (dict(end=400 * F), "clip"),
        (dict(end=78 * F + 1), "length"),
        (dict(end=29 * F), "length"),
        (dict(extra=CANARY), "clip"),
    ],
)
def test_clip_domain(grid, edit, code):
    cases, clips, _, _ = grid
    with pytest.raises(Invalid, match=f"^ss120m_{code}$"):
        metric._clip(cases[OFF[1]], clips["native"][OFF[1]] | edit)


def test_permitted_tail_cap_uses_real_end_and_both_marks_are_inclusive(grid):
    cases, clips, passes, scores = grid
    k = OFF[2]
    c = cases[k]
    r = passes["forward"]["native"][k]
    s = scores["forward"]["native"][k]
    clip = clips["native"][k]
    metric._clip(c, dict(clip, end=clip["start"] + 25 * F + 80000))
    lexical, _ = metric.words._score(
        c, c["text"], metric.transfer_score._formulas(cases.values())
    )
    b = dict(clip, start=c["onset"], end=c["end"])
    metric._clip(c, b)
    assert metric._score(c, b, r, lexical, s)["success"]


@pytest.mark.parametrize(
    "edit,why",
    [
        (dict(text="\x00"), "ft63i_text"),
        (dict(extra=CANARY), "ft64w_read"),
        (dict(avg_logprob=float("inf")), "ft63i_number"),
        (dict(compression_ratio=1.2), "ft64w_read"),
        (dict(no_speech_prob=True), "ft63i_number"),
    ],
)
def test_reject_bad_supplied_reads(grid, edit, why):
    cases, clips, passes, scores = grid
    k = OFF[1]
    with pytest.raises(Invalid, match=f"^{why}$"):
        metric._column(
            cases,
            {},
            {k: clips["native"][k]},
            {k: passes["forward"]["native"][k] | edit},
            {k: scores["forward"]["native"][k]},
        )


@pytest.mark.parametrize(
    "edit,why",
    [
        (dict(excess=CANARY), "ft63m_row"),
        (dict(confirmed=1), "ft63m_row"),
        (dict(n=True), "ft63m_row"),
        (dict(speech_parts=-1), "ft63m_row"),
        (dict(n=2), "ft63m_counts"),
        (dict(ages_present=False), "ft63m_counts"),
        (dict(control=True), "ft63m_counts"),
        (dict(reads_provided=2), "ft63m_counts"),
        (dict(denied=True), "ft63m_counts"),
        (dict(multi_rate=True), "ft63m_counts"),
        (dict(complete=False), "ft63m_outcome"),
        (dict(unsafe_input=True), "ft63m_counts"),
        (dict(extra_post=True), "ft64e_plan"),
        (dict(tts_events=0), "ft64e_trial"),
        (dict(accidental=True), "ss120m_outcome"),
    ],
)
def test_reject_inconsistent_receipts(grid, edit, why):
    cases, clips, passes, scores = grid
    k = OFF[1]
    with pytest.raises(Invalid, match=f"^{why}$"):
        metric._score(
            cases[k],
            clips["native"][k],
            passes["forward"]["native"][k],
            {},
            scores["forward"]["native"][k] | edit,
        )


def test_secondary_accepts_entire_uint32_clock_domain(grid):
    cases, clips, _, _ = grid
    k = OFF[0]
    for ms in (0, 2**32 - 1):
        metric._clip(cases[k], dict(clips["noisy"][k], shadow_ms=ms, shadow="é" * 4096))


@pytest.mark.parametrize("source", ["non_utf8", "bad_type"])
def test_malformed_inputs_are_opaque(grid, source, capsys):
    cases, clips, passes, scores = grid
    k = OFF[1]
    if source == "non_utf8":
        bad = dict(clips["native"][k], kind=5, shadow=CANARY + "\ud800")
        clips = dict(clips, native=clips["native"] | {k: bad})
    else:
        cases = cases | {k: dict(cases[k], length_scale={CANARY})}
    with pytest.raises(Invalid, match="^ss120m_inputs$"):
        metric.report(cases, clips, passes, scores)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "arm,key,edit",
    [
        ("native", WITHDRAW, dict(wrong_route=True)),
        ("enhance", OFF[0], dict(wrong_route=True)),
        ("enhance", OFF[0], dict(bad_gate=False)),
        ("clean", NEGATIVE, dict(accidental=False)),
        ("clean", OFF[4], dict(accidental=False)),
    ],
)
def test_impossible_attempt_flags_fail_after_the_common_echo_checks(
    grid, arm, key, edit
):
    cases, clips, passes, scores = grid
    with pytest.raises(Invalid, match="^ss120m_outcome$"):
        metric._score(
            cases[key],
            clips[arm][key],
            passes["forward"][arm][key],
            {},
            scores["forward"][arm][key] | edit,
        )


def test_receipt_limit_is_the_original_echo_limit(grid):
    cases, clips, _, _ = grid
    key = OFF[1]
    clip = clips["native"][key]

    def repeat(n):
        def edit(row):
            row["posts"] *= n
            row["receipts"] *= n

        return _trial(cases, "native", "forward", key, clip, edit=edit)

    read, row = repeat(127)
    lex, _ = metric.words._score(
        cases[key], read["text"], metric.transfer_score._formulas(cases.values())
    )
    accepted = metric._score(cases[key], clip, read, lex, row)
    assert (
        accepted["receipts"] == 127 and accepted["duplicate"] and accepted["accidental"]
    )
    with pytest.raises(Invalid, match="^ft63j_history$"):
        repeat(128)
    with pytest.raises(Invalid, match="^ss120m_outcome$"):
        metric._score(cases[key], clip, read, lex, dict(row, receipts=128))


def test_name_denominator_tracks_only_named_references_even_when_absent(grid):
    cases, clips, passes, scores = grid
    k = OFF[1]
    col = metric._column(
        cases,
        metric.transfer_score._formulas(cases.values()),
        {k: clips["native"][k]},
        {k: passes["forward"]["native"][k]},
        {k: scores["forward"]["native"][k]},
    )
    # BA1's 222 actual requests are named. Probe the missing-row rule directly
    # with a bare reference, without relabelling a control in the public report.
    assert sum(c["request"] and c["named"] for c in cases.values()) == 222
    total, seen = metric._lexical(cases, [k, OFF[0], UNNAMED], col)
    assert (
        total["n"],
        total["named_reference"],
        total["initial_nexa_correct_pct"],
    ) == (3, 2, 50)
    assert seen["n"] == seen["named_reference"] == 1
    assert seen["initial_nexa_correct_pct"] == 100


def test_false_confirmation_changes_only_the_recorded_side_and_cannot_disappear(grid):
    cases, clips, passes, scores = grid
    k = OFF[1]
    clip = clips["native"][k]
    formulas = metric.transfer_score._formulas(cases.values())

    def column(read, score):
        return metric._column(cases, formulas, {k: clip}, {k: read}, {k: score})

    base = column(passes["forward"]["native"][k], scores["forward"]["native"][k])
    # The double actually turned the light off, but announced the opposite.
    bad = column(
        *_trial(
            cases,
            "native",
            "forward",
            k,
            clip,
            edit=lambda row: row.update(reply=metric.fj._REPLIES["on"]),
        )
    )
    assert bad.flags[k]["effect"] and not bad.flags[k]["success"]
    for left, right, side in ((base, bad, "gained"), (bad, base, "lost")):
        delta = metric._paired([k], left, right)
        assert (
            delta["paired_deliveries"]
            == delta["receipt_fields_changed"]["false_confirmation"]
            == 1
        )
        assert delta["wire_changed"] == 0
        assert delta[side]["false_confirmation"] == delta[side]["risky"] == 1
    missing = bad.flags[k].copy()
    del missing["false_confirmation"]
    for broken in (
        bad._replace(clips={}),
        bad._replace(flags={}),
        bad._replace(flags={k: missing}),
        bad._replace(flags={k: dict(bad.flags[k], delivered=False)}),
        bad._replace(flags={k: {}}),
        bad._replace(flags={k: None}),
    ):
        for left, right in ((base, broken), (broken, base)):
            with pytest.raises(Invalid, match="^ss120m_flags$"):
                metric._paired([k], left, right)
