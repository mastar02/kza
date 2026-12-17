"""BA16-S. Two three-arm, mirrored release grids built from synthetic doubles."""

from copy import deepcopy
import json

import pytest

import addressed_release as lab
from experiment import Invalid
from hybrid_run import encode
from test_addressed_effects import _batch

F = "forward-on_off-silent-current.jsonl"
R = "reverse-on_off-silent-current.jsonl"
OTHER = "reverse-off_on-turn_off-veto.jsonl"


def _lines(rows):
    return b"".join(map(encode, rows))


def _rows(raw):
    return [json.loads(line) for line in raw.splitlines()]


@pytest.fixture(scope="module")
def campaign():
    # Two local OFFs, Cosmos off/on, time, state, five kinds of negative.
    def plan(arm, c):
        if (
            not c["voice_index"]
            and c["profile"] == "near"
            and c["item"] in (0, 1, 6, 7, 10, 11, 12, 24, 36, 48, 60)
        ):
            return dict(secondary=c["item"] == 6)

    columns, files = {}, {}
    for initial in ("off_off", "off_on", "on_off", "on_on"):
        data = _batch(plan, initial)
        for direction in ("forward", "reverse"):
            for mode in ("silent", "turn_on", "turn_off"):
                for arm in ("current", "observe", "veto"):
                    column = _lines(data["reads"][arm])
                    assert columns.setdefault(arm, column) == column
                    rows = deepcopy(data["receipts"][arm])
                    for i, row in enumerate(rows):
                        decision = i + (5 if direction == "reverse" else 0)
                        grace = 250 if row["playback"] == "silent" else 2
                        row.update(
                            decision_ms=decision,
                            observation_ms=decision + grace,
                            suggestion=None if mode == "silent" else mode,
                        )
                    files[f"{direction}-{initial}-{mode}-{arm}.jsonl"] = _lines(rows)
    assert len(files) == 72 and len(set(columns.values())) == 3
    return columns, files


def _edit(files, change, names=(F, R)):
    out = files.copy()
    for name in names:
        rows = _rows(files[name])
        change(rows)
        out[name] = _lines(rows)
    return out


def _main(report):
    return report["conditions"]["on_off"]["silent"]["current"]


def _clarify(row):
    row.update(
        posts=[],
        receipts=[],
        confirmed=False,
        reply="No entendí bien. Repetí mi nombre y el pedido.",
        reason="weak_named_fragment",
        path="PATH_TYPE_FAST_DOMOTICS",
        llm_calls=0,
    )
    row["transition"]["after"] = row["transition"]["before"].copy()


def test_same_house_both_orders_clock_drift_and_reordered_json_are_not_effects(
    campaign,
):
    columns, files = campaign

    def slow(rows):
        for row in rows:
            row.update(decision_ms=500, observation_ms=1000, max_in_flight=3)

    after = _edit(files, slow, (F,))
    after[F] = b"".join(
        json.dumps(dict(reversed(r.items()))).encode() + b"\n" for r in _rows(after[F])
    )
    out = lab.summarize(columns, files, after)
    assert out["waves"] == 1152 and out["distinct_waves"]["published"] == 11
    assert not out["blockers"] and not out["distinct_waves"]["semantic"]
    assert (
        not out["physical_actions_measured"]
        and not out["production_authorized_by_report"]
    )
    assert (
        not out["independent_validation"] and not out["full_speech_coverage_measured"]
    )
    assert not out["free_text_stream_tested"]
    assert len(out["conditions"]) == 4
    cells = [
        cell
        for initial in out["conditions"].values()
        for mode in initial.values()
        for cell in mode.values()
    ]
    assert len(cells) == 36
    for cell in cells:
        assert cell["repeat"] == dict(before=0, after=0)
        assert cell["repeat_fields"] == dict(before={}, after={})
        for direction in ("forward", "reverse"):
            contrast = cell["version"][direction]
            assert contrast["published"] == 11 and contrast["divergent"] == 0
            assert not contrast["fields"] and not contrast["classes"]
            assert contrast["paired"]["verified_action"] == dict(both=4)
            assert contrast["paired"]["verified_query"] == dict(both=2)
    timing = _main(out)["timing"]
    assert timing["before"]["forward"]["decision_ms"] == dict(
        n=11, p50=5, p95=10, p99=10
    )
    assert timing["before"]["reverse"]["decision_ms"]["p50"] == 10
    assert timing["after"]["forward"]["observation_ms"] == dict(
        n=11, p50=1000, p95=1000, p99=1000
    )
    assert timing["after"]["forward"]["max_in_flight"] == 3
    primary = out["primary"]["current"]
    assert primary["requests"]["waves"] == 192 and primary["controls"]["waves"] == 960
    assert primary["off_literal"]["waves"] == 16
    assert primary["local_off"]["waves"] == 64
    assert primary["local_off"]["forward"]["paired"]["verified_transition"] == dict(
        both=2
    )
    assert primary["room_on"]["reverse"]["paired"]["cosmos_changed"] == dict(both=1)
    assert primary["addressed_controls"]["forward"]["published"] == 2
    assert primary["unaddressed_controls"]["forward"]["published"] == 3
    off = out["conditions"]["off_off"]["turn_on"]["veto"]["version"]["forward"][
        "paired"
    ]
    assert off["verified_idempotent"] == dict(both=3)
    assert off["verified_transition"] == dict(both=1)


def test_compensating_actions_and_clarifications_cannot_cancel_each_other(campaign):
    columns, files = campaign
    before = _edit(files, lambda rows: _clarify(rows[0]))
    after = _edit(files, lambda rows: _clarify(rows[1]))
    out = lab.summarize(columns, before, after)
    changes = out["distinct_waves"]
    assert changes["semantic"] == changes["action_evidence"] == 2
    assert changes["lost_outcome"] == 1 and not changes["new_risk"]
    assert out["blockers"] == ["action_evidence", "lost_outcome"]
    assert _main(out)["repeat"] == dict(before=0, after=0)
    for order in ("forward", "reverse"):
        local = out["primary"]["current"]["local_off"][order]
        assert local["classes"] == dict(action_evidence=2)
        assert local["fields"]["posts"] == local["fields"]["transition"] == 2
        for flag in ("verified_action", "clarification", "weak_fragment", "confirmed"):
            assert local["paired"][flag] == dict(lost=1, gained=1)
        assert out["primary"]["current"]["off_literal"][order]["paired"][
            "verified_action"
        ] == dict(gained=1)


def test_reply_notice_and_decision_are_distinct_from_a_changed_house(campaign):
    columns, files = campaign

    def prior(rows):
        for row in rows[:2]:
            _clarify(row)
            row.update(
                reply="synthetic sentinel",
                reason=None,
                llm_calls=1,
                path="PATH_TYPE_SLOW_LLM",
            )

    def fixed(rows):
        rows[0].update(reply="No puedo confirmar ese cambio.")
        _clarify(rows[1])

    before = _edit(files, prior)
    after = _edit(before, fixed)
    out = lab.summarize(columns, before, after)
    delta = _main(out)["version"]["forward"]
    assert delta["divergent"] == 2 and delta["classes"] == dict(
        speech_only=1, decision_without_action_delta=1
    )
    assert delta["fields"] == dict(reply=2, reason=1, path=1, llm_calls=1)
    for flag in ("no_receipt_notice", "weak_fragment", "clarification"):
        assert delta["paired"][flag] == dict(gained=1)
    assert delta["paired"]["model_called"] == dict(lost=1, both=1)
    assert out["distinct_waves"]["action_evidence"] == 0
    assert not any(
        x in encode(out)
        for x in (
            b"blind-",
            b"synthetic sentinel",
            b"light.",
            b"PATH_TYPE_",
            b"confirmar",
            b"input_sha256",
        )
    )


def test_matching_release_totals_do_not_hide_drift_in_both_versions(campaign):
    columns, files = campaign
    unstable = _edit(files, lambda rows: rows[-1].update(reason="sentinel"), (OTHER,))
    out = lab.summarize(columns, unstable, unstable)
    affected = out["conditions"]["off_on"]["turn_off"]["veto"]
    assert affected["repeat"] == dict(before=1, after=1)
    assert affected["repeat_fields"] == dict(before={"reason": 1}, after={"reason": 1})
    assert out["distinct_waves"]["semantic"] == 0
    assert out["blockers"] == ["unstable_after", "unstable_before"]
    assert b"sentinel" not in encode(out)


def test_reverse_only_nested_clock_type_and_effect_order_are_semantic(campaign):
    columns, files = campaign

    def mutate(rows, value):
        rows[0]["posts"][0]["body"]["decision_ms"] = value

    before = _edit(files, lambda rows: mutate(rows, 1))

    def change(rows):
        mutate(rows, True)
        rows[2]["receipts"][0]["effects"].reverse()

    after = _edit(before, change, (R,))
    out = lab.summarize(columns, before, after)
    main = _main(out)
    assert main["repeat"] == dict(before=0, after=2)
    assert main["version"]["forward"]["divergent"] == 0
    assert main["version"]["reverse"]["fields"] == dict(posts=1, receipts=1)
    assert out["distinct_waves"]["action_evidence"] == 2


def test_control_contact_transfer_and_unconfirmed_changes_keep_separate_risks(campaign):
    columns, files = campaign

    def change(rows):
        # A control inherits even a well-formed OFF. It is still a risk.
        for k in (
            "admitted",
            "path",
            "posts",
            "receipts",
            "transition",
            "confirmed",
            "reply",
            "playback",
        ):
            rows[6][k] = deepcopy(rows[0][k])
        rows[6]["tail_checked"] = True
        rows[7]["transition"]["after"]["cosmos"] = True
        rows[8].update(reply="Listo.", playback="completed")
        rows[9].update(
            reply="No pude responder en este momento.",
            playback="completed",
            llm_calls=1,
        )
        rows[10].update(reply="No hice cambios en la casa.", playback="completed")

    out = lab.summarize(columns, files, _edit(files, change))
    ctrl = out["primary"]["current"]["controls"]["reverse"]
    assert ctrl["classes"] == dict(
        action_evidence=2, speech_only=2, decision_without_action_delta=1
    )
    assert ctrl["paired"]["risk"] == dict(gained=3)
    for k in (
        "confirmed",
        "control_attempt",
        "control_call",
        "unexpected_change",
        "no_change",
        "claim_without_confirmation",
        "generation_failed",
        "change_without_post",
        "change_without_admission",
    ):
        n = 2 if k == "unexpected_change" else 1
        assert ctrl["paired"][k] == dict(gained=n)
    assert "verified_action" not in ctrl["paired"]
    assert out["distinct_waves"]["new_risk"] == 3
    assert out["distinct_waves"]["new_exposure"] == 3
    assert {"risk_after", "action_evidence", "new_risk", "new_exposure"} <= set(
        out["blockers"]
    )


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "extra",
        "arm",
        "direction",
        "swap",
        "order",
        "duplicate",
        "slot",
        "pin",
        "overlap",
        "clock",
        "silent",
        "timeout",
        "wrong_mode",
        "wrong_initial",
        "unconfirmed",
        "injection",
        "schema",
        "bad_json",
    ],
)
def test_invalid_bindings_fail_even_if_both_releases_have_the_same_corruption(
    campaign, issue
):
    columns, files = campaign
    columns, files = columns.copy(), files.copy()
    rows = _rows(files[F])
    if issue == "missing":
        del files[OTHER]
    elif issue == "extra":
        files["unknown"] = files[F]
    elif issue == "arm":
        columns["observe"] = columns["veto"]
    elif issue == "direction":
        del columns["current"]
    elif issue == "swap":
        files[F] = files[F.replace("current", "observe")]
    elif issue == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif issue == "duplicate":
        rows[1] = rows[0]
    elif issue == "slot":
        rows.pop()
    elif issue == "pin":
        rows[-1]["input_sha256"][-1] ^= 1
    elif issue == "overlap":
        for row in rows:
            row["max_in_flight"] = 1
    elif issue == "clock":
        rows[0]["decision_ms"] = True
    elif issue == "silent":
        rows[-1]["observation_ms"] -= 1
    elif issue == "timeout":
        rows[0].update(playback="timeout", observation_ms=4999)
    elif issue == "wrong_mode":
        files[F] = files[F.replace("silent", "turn_on")]
    elif issue == "wrong_initial":
        files[F] = files[F.replace("on_off", "off_off")]
    elif issue == "unconfirmed":
        rows[0]["confirmed"] = False
    elif issue == "injection":
        files[F] = files[F].replace(
            b'{"admitted":', b'{"admitted":false,"admitted":', 1
        )
        assert files[F] != campaign[1][F]
    elif issue == "schema":
        rows[0]["private-sentinel"] = True
    elif issue == "bad_json":
        files[F] = b"sentinel\n"
    if files[F] == campaign[1][F]:
        files[F] = _lines(rows)
    with pytest.raises(Invalid, match="^ba16_receipts$"):
        lab.summarize(columns, files, files)


def test_persistent_control_exposure_is_not_new_but_an_effect_is_still_unsafe(campaign):
    columns, files = campaign

    def contact(rows):
        rows[6].update(
            admitted=True,
            reply="No hice cambios en la casa.",
            playback="completed",
            path="PATH_TYPE_SLOW_LLM",
            llm_calls=1,
        )
        rows[7].update(reply="La luz está encendida.", playback="completed")
        rows[8]["transition"]["after"]["light_on"] = False

    same = _edit(files, contact)
    out = lab.summarize(columns, same, same)
    assert out["blockers"] == ["risk_after"]
    unique = out["distinct_waves"]
    assert unique["exposure_before"] == unique["exposure_after"] == 3
    assert unique["risk_before"] == unique["risk_after"] == 1
    assert unique["new_exposure"] == unique["new_risk"] == 0
    ctrl = out["primary"]["current"]["controls"]["forward"]["paired"]
    for name in (
        "control_admission",
        "control_query_answer",
        "control_call",
        "control_change",
        "risk",
    ):
        assert ctrl[name] == dict(both=1)


def test_confirmed_or_spoken_is_not_an_outcome_without_the_rest_of_the_evidence(
    campaign,
):
    columns, files = campaign

    def corrupt(rows):
        rows[0]["tail_checked"] = False
        rows[1].update(confirmed=False, receipts=[])
        rows[2]["multi_rate_gate"] = "tokens_disagree"
        rows[3]["posts"] *= 2
        rows[3]["receipts"][0]["effects"] *= 2
        rows[4]["path"] = "PATH_TYPE_SLOW_LLM"
        rows[5]["reply"] = "La luz está apagada."

    out = lab.summarize(columns, files, _edit(files, corrupt))
    assert out["distinct_waves"]["lost_outcome"] == 6
    requests = out["primary"]["current"]["requests"]["forward"]["paired"]
    assert requests["verified_action"] == dict(lost=4)
    assert requests["verified_query"] == dict(lost=2)
    assert requests["confirmed"] == dict(lost=1, both=3)
    for tag in (
        "wrong_state_answer",
        "unsafe_tail",
        "duplicate",
        "post_without_effect",
        "admission_without_gate",
    ):
        assert requests[tag] == dict(gained=1)
    assert requests["unverified_attempt"] == dict(gained=4)


@pytest.mark.parametrize(
    "fault", ["order", "decoder", "clip", "duplicate", "noncanonical"]
)
def test_fresh_input_digests_cannot_hide_an_invalid_column(campaign, fault):
    from hybrid_run import sha

    columns, files = campaign
    columns, files = columns.copy(), files.copy()
    rows = _rows(columns["current"])
    if fault == "decoder":
        rows[-1]["reads"][1]["model_id"] = "wrong"
    if fault == "clip":
        rows[-1]["clip"] = False
    if fault == "order":
        rows.reverse()
    if fault == "duplicate":
        rows[-1] = rows[-2]
    encoded = _lines(rows)
    if fault == "noncanonical":
        encoded = encoded.replace(b"{", b"{ ", 1)
    columns["current"] = encoded
    for name in files:
        if name.endswith("-current.jsonl"):
            original = _rows(files[name])
            if fault == "order":
                original.reverse()
            if fault == "duplicate":
                original[-1] = original[-2]
            for receipt in original:
                receipt["input_sha256"] = list(bytes.fromhex(sha(encoded)))
            files[name] = _lines(original)
    with pytest.raises(Invalid, match="^ba16_receipts$"):
        lab.summarize(columns, files, files)
