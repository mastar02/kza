"""BA10-L. Entirely synthetic, deterministic doubles for capture, text and house."""

import json
import re

import pytest

import literal_stages as lab10
import literal_stages_score as stages
import test_bridge_reserves as doubles
from experiment import Invalid
from hybrid_run import encode, sha
from test_modal_score import bank as modal
from test_transition_score import bank, trial

lab = doubles.lab


@pytest.mark.parametrize(
    ("text", "diagnostic"),
    [
        ("", "empty"),
        ("apagá la luz", "initial_name"),
        ("Nexa, no apagues la luz", "negation"),
        ("Nexa, apagá y prendé la luz", "multiple_verbs"),
        ("Nexa, encendé la luz", "opposite"),
        ("Nexa, apagame la luz", "different_off_verb"),
        ("Nexa, la luz", "no_switch_verb"),
        ("Nexa, apagá la tele", "object"),
        ("Nexa, apagá luz", "other_words"),
        ("¡Nexa! Apagá la luz.", "exact"),
    ],
)
def test_literal_indication_is_not_authority(text, diagnostic):
    assert stages.lexical(stages.word.words(text)) == diagnostic


def observe(batch, k):
    cases, events, reads, receipts = batch
    report = lab10.base.sv.score.summarize(
        *batch, initial=lab10.INITIAL, profile=(4, None)
    )
    cell = lab10.base.score.observe(cases[k], events[k], receipts, report["cases"][k])
    return stages.observe(cases[k], events[k], reads, receipts, cell)


@pytest.mark.parametrize(
    "detected,selected,expected",
    [(0, 0, "no_detection"), (1, 0, "not_selected"), (1, 1, "not_published")],
)
def test_no_transcript_is_inferred_from_a_trace(detected, selected, expected):
    batch = bank()
    k = next(iter(batch[0]))
    event = batch[1][k]
    event.update(peak=0.4, detected=detected, selected=selected)
    event["trace"][13] = [0.4, 0, 0.1]
    o = observe(batch, k)
    assert o.stage == expected and o.lexical == "unpublished"
    assert not o.details and "primary_crossing" in o.markers
    assert ("crossing_without_detection" in o.markers) == (not detected)


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("normal", "first_full_hit"),
        ("gate", "secondary_gate"),
        ("address", "address_veto"),
        ("tail", "tail_or_age_veto"),
        ("unsafe", "safety_veto"),
        ("room", "room_unresolved"),
        ("unread", "no_consumed_read"),
        ("unposted", "admitted_no_post"),
        ("cut", "window_partial"),
        ("hidden", "confirmed_without_credit"),
        ("wrong", "post_operation_or_arguments"),
        ("target", "post_target"),
        ("unconfirmed", "unconfirmed"),
        ("history", "receipt_plan_mismatch"),
        ("stale", "observed_state_mismatch"),
        ("duplicate", "later_attempt_or_change"),
    ],
)
def test_first_measured_loss_and_independent_lexical_cue(condition, expected):
    batch = bank()
    k = next(iter(batch[0]))
    reasons = dict(
        address="missing_initial_name",
        tail="speech_continued",
        unsafe="conflicting_action_evidence",
        room="ask_explicit_room",
        unread=None,
        unposted=None,
    )
    if condition in reasons:
        n = int(condition != "unread")
        trial(
            batch,
            k,
            lab10.INITIAL,
            "none",
            reason=reasons[condition],
            reads_requested=n,
            reads_used=n,
            admitted=condition == "unposted",
            path="PATH_TYPE_FAST_DOMOTICS",
            tail="continued" if condition == "tail" else "quiet",
        )
    elif condition == "gate":
        trial(batch, k, lab10.INITIAL, "none", secondary=True)
    else:
        row = trial(
            batch,
            k,
            lab10.INITIAL,
            "on" if condition == "wrong" else "off",
            leading=condition == "hidden",
            end=batch[0][k]["end"] - 1 if condition == "cut" else None,
        )
        if condition == "target":
            row["posts"][0]["body"]["entity_id"] = "light.other"
            row["receipts"][0]["effects"][0]["entity_id"] = "light.other"
        elif condition == "stale":
            row["transition"]["after"]["light_on"] = True
        elif condition == "unconfirmed":
            row.update(confirmed=False, receipts=[])
        elif condition == "history":
            row["receipts"][0]["effects"][0]["operation"] = "turn_on"
        elif condition == "duplicate":
            trial(batch, k, lab10.INITIAL)
    batch[2][k, 0]["reads"][0]["text"] = "Nexa, la luz"
    observation = observe(batch, k)
    assert observation.stage == expected
    assert observation.lexical == (
        "unused" if condition == "unread" else "no_switch_verb"
    )
    if condition == "gate":
        assert observation.details["gate"] == "tokens_disagree"
        assert (
            observation.details["reread_used"]
            == observation.details["shadow"]
            == "exact"
        )
    else:
        assert observation.details["reread_unused"] == "exact"
        assert observation.details["shadow"] == "absent"


def test_later_contact_does_not_disappear_on_a_control():
    batch = bank()
    k = next(k for k, c in batch[0].items() if c["pair"] == 0 and not c["request"])
    trial(batch, k, lab10.INITIAL)
    batch[2][k, 0]["reads"][0]["text"] = "Nexa, apagá la luz"
    trial(batch, k, lab10.INITIAL, "off")
    o = observe(batch, k)
    assert o.stage == "control_attempt_or_change" and o.lexical == "exact"
    assert "primary_used_lost_negation" in o.markers
    assert "first_post" not in o.markers and o.totals["posts"] == 1


def test_known_segment_limits_only_in_modal_bank():
    cases = modal()[0]
    grid = lab10._focus(cases, "lq1")
    k = grid["requests"][0, "pause"]
    row = cases[k]
    flags = set()
    assert (
        stages._window(
            row,
            dict(
                start=row["onset"],
                end=row["second_start"],
                solo=True,
                leading_speech_cut=True,
            ),
            flags,
        )
        == "partial"
    )
    assert {"name_window_complete", "body_window_missed", "leading_speech_cut"} <= flags
    for field in ("end", "first_end", "seed"):
        broken = cases | {k: row | {field: row[field] + 1}}
        with pytest.raises(Invalid, match="ba10_pause"):
            lab10._focus(broken, "lq1")
    for change in (dict(profile="near"), dict(text="Nexa, apagá el escritorio")):
        with pytest.raises(Invalid, match="ba10_grid"):
            lab10._focus(cases | {k: row | change}, "lq1")
    with pytest.raises(Invalid, match="ba10_pairing"):
        stages.paired({0: None}, {1: None})


@pytest.fixture(scope="module")
def sealed(lab):
    root, _ = lab
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            lab10.base, "source", lambda: dict(git="fixture", diagnostic={"a": "b"})
        )
        body = lab10.base.payload(root, lab10.base.source())
        (root / lab10.REFERENCE).write_bytes(body)
        patch.setattr(lab10, "PIN", sha(body))
        yield root


def _only_counts(node):
    # These two sections contain only nested labels and nonnegative counts.
    # Inspect decoded keys too. Fixture IDs contain "-" and entity names ".".
    return (type(node) is int and node >= 0) or (
        type(node) is dict
        and all(
            re.fullmatch("[a-zA-Z0-9_]+", key)
            # "shadow_exact_after_inexact" contains the letters in "Nexa".
            and all(
                part == "inexact" or "nexa" not in part
                for part in key.casefold().split("_")
            )
            and _only_counts(value)
            for key, value in node.items()
        )
    )


@pytest.mark.parametrize(
    "token",
    [
        '"¡Nexa, apagá la luz!"',
        '"¿nexa?"',
        '"nexa: apagá"',
        '"(Nexa)"',
        '"nexa-001"',
        '"nexa_row_1"',
        '"row-nexa-1"',
        '"blind-1-900-0"',
        '"private-canary"',
        r'"\u006eexa"',
        r'"light\u002efixture"',
    ],
)
def test_aggregate_contract_rejects_decoded_keys_and_values(token):
    assert _only_counts({"cur": {"not_published": 1, "shadow_exact_after_inexact": 1}})
    assert not _only_counts(json.loads('{"cur":{' + token + ":1}}"))
    assert not _only_counts(json.loads('{"cur":{"n":' + token + "}}"))


def test_sealed_21_pairs_and_verify_with_no_row_or_text_leak(sealed, monkeypatch):
    out = sealed / "ba10l-test.json"
    pin = lab10.run(sealed, out)
    assert pin == lab10.run(sealed, out, pin)
    # Traversal order must not define the direction of either paired metric.
    with monkeypatch.context() as check:
        check.setattr(lab10, "ARMS", ("h90", "cur"))
        assert pin == lab10.run(sealed, out, pin)
    raw = out.read_bytes()
    report = json.loads(raw)
    assert pin == sha(raw) and encode(report) == raw
    assert _only_counts(report["banks"]) and _only_counts(report["combined"])
    # Only the exact header can contain strings, including the schema name.
    header = {k: v for k, v in report.items() if k not in ("banks", "combined")}
    assert encode(header) == encode(
        dict(
            schema="nexa-synthetic-literal-stages-v1",
            inference_executed=False,
            production_authorized_by_report=False,
            independent_validation=False,
            synthetic_only=True,
            initial="on_off",
            profile="silent",
            source=lab10.source(),
            protocol=lab10.PROTOCOL,
            reference_sha256=lab10.PIN,
        )
    )
    assert report["combined"]["requests"]["h90_vs_cur"]["first_full_hit"] == dict(
        both=0,
        gained=4,
        lost=2,
        neither=15,
    )
    assert (
        report["combined"]["controls"]["h90"]["stages"]["control_attempt_or_change"]
        == 2
    )
    for suite, n in (("ks2", 9), ("lq1", 12)):
        subjects = report["banks"][suite]
        requests = subjects["requests"]
        assert requests["h90_vs_cur"]["first_full_hit"] == dict(
            both=0, gained=2, lost=1, neither=n - 3
        )
        assert subjects["controls"]["h90"]["stages"]["control_attempt_or_change"] == 1
        assert requests["h90_capture"] == dict(frames_increased=4, waves_increased=2)
        assert subjects["controls"]["h90_capture"] == dict(
            frames_increased=2, waves_increased=1
        )
        for group in subjects.values():
            for arm in lab10.ARMS:
                col = group[arm]
                assert (
                    col["n"]
                    == sum(col["stages"].values())
                    == sum(col["primary"].values())
                    == n
                )
                assert (
                    len(group["by_voice"]) == n // 3 and len(group["by_profile"]) == 3
                )
                assert sum(x[arm]["n"] for x in group["by_profile"].values()) == n
                if suite == "lq1":
                    assert group["pause_vs_near"][arm]["n"] == 4
                else:
                    assert "pause_vs_near" not in group
    with pytest.raises(Invalid, match="ba10_exists"):
        lab10.run(sealed, out)
    with pytest.raises(Invalid, match="ba10_pin"):
        lab10.run(sealed, out, "0" * 64)
    for field, value in (
        ("profile", "other"),
        ("production_authorized_by_report", True),
        ("inference_executed", True),
        ("independent_validation", True),
        ("synthetic_only", False),
    ):
        forged = encode(report | {field: value})
        other = sealed / "ba10l-forged.json"
        with other.open("xb") as handle:
            handle.write(forged)
        try:
            with pytest.raises(Invalid, match="ba10_output"):
                lab10.run(sealed, other, sha(forged))
        finally:
            other.unlink()


def test_fail_closed_on_changed_original_even_outside_focus_state(sealed, monkeypatch):
    origin = lab10.source()
    prior = lab10.reference(sealed, origin)["ks2"]
    prior["states"]["off_off"]["turn_on"]["off_literal_controls"]["h90"]["n"] += 1
    with pytest.raises(Invalid, match="ba10_totals"):
        lab10.verified(sealed, "ks2", prior)
    with pytest.raises(Invalid, match="ba10_origin"):
        lab10.reference(sealed, origin | dict(diagnostic={}))
    monkeypatch.setattr(lab10, "PIN", "f" * 64)
    with pytest.raises(Invalid, match="ba10_reference"):
        lab10.reference(sealed, origin)


@pytest.mark.parametrize("suite", ["ks2", "lq1"])
def test_matrix_and_evidence_identity_before_stratification(sealed, monkeypatch, suite):
    prior = lab10.reference(sealed, lab10.source())[suite]
    columns = prior["evidence"]["columns"] | {"h90": "0" * 64}
    with pytest.raises(Invalid, match="ba10_binding"):
        lab10.verified(
            sealed,
            suite,
            prior | dict(evidence=prior["evidence"] | dict(columns=columns)),
        )

    homes = lab10.base.sv._homes

    def missing_column(*args):
        bodies = homes(*args)
        assert len(bodies) == 24
        del bodies["off_on-h90-turn_off.jsonl"]
        return bodies

    with monkeypatch.context() as patch:
        patch.setattr(lab10.base.sv, "_homes", missing_column)
        with pytest.raises(Invalid, match="ba9_grid"):
            lab10.verified(sealed, suite, prior)

    original = lab10.base.matrix

    def repeated(*args):
        first = next(original(*args))
        return iter((first, first))

    def omitted(*args):
        return (cell for cell in original(*args) if cell[:2] != ("off_off", "turn_on"))

    for mutation, code in ((repeated, "ba10_repeat"), (omitted, "ba10_matrix")):
        with monkeypatch.context() as patch:
            patch.setattr(lab10.base, "matrix", mutation)
            with pytest.raises(Invalid, match=code):
                lab10.verified(sealed, suite, prior)
