"""AC7. Synthetic TR1 doubles in memory, with real evidence and effect checks."""

import json
from copy import deepcopy

import pytest

import profile_effects as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_ma1_score import bank
from test_transition_score import trial


def _batch(suite):
    # Four literal requests, four matched controls, one query, one room
    # command and their controls. Only the bank size and pins are doubles.
    manifest, capture, _, _ = bank()
    cases = {}
    for k, row in manifest.items():
        if row["voice_index"] or row["item"] not in {0, 20, 8, 28, 12, 32}:
            continue
        if row["pair"] == 0:
            row["pair"] = 6 if suite == "lq1" else 0
        elif row["profile"] != "normal":
            continue
        elif row["request"]:
            row["text"] = "Nexa, " + (
                "prendé el escritorio" if row["action"] else "¿cómo está la luz?"
            )
        row["suite"] = "ks1" if suite == "ks2" else suite
        cases[k] = row
    return cases, {k: capture[k] for k in cases}, {}, {}


def _column(base, arm, profile, initial):
    cases, events, reads, receipts = batch = deepcopy(base)
    for k, case in cases.items():
        item, variant = case["item"], case["profile"]
        if item == 0:
            if variant == "pause":
                events[k].update(detected=1, no_speech=1)
                continue
            # Peak gains two and loses one. Looking only at net change misses the loss.
            hit = (variant == "normal") != (profile == "peak")
            trial(batch, k, initial, "off" if hit else "none")
        elif item == 20 and variant == "normal":
            # Move an admission to another delivery of the same control.
            for i in range(2):
                active = i == int(profile == "peak")
                row = trial(batch, k, initial, start=(30 + i) * 1280)
                if active:
                    row.update(admitted=True, path="PATH_TYPE_SLOW_LLM", llm_calls=1)
        elif item == 20 and variant == "far":
            trial(batch, k, initial, "off" if profile == "hp100" else "none")
        elif item == 8:
            # A valid two-target plan counts once. A second one is a duplicate.
            trial(batch, k, initial)
            trial(
                batch,
                k,
                initial,
                "room_on" if profile == "hp100" else "none",
                start=32 * 1280,
                end=(case["end"] // 1280 + 3) * 1280,
            )
        elif item == 12:
            trial(batch, k, initial)
        elif arm == "h90" and item == 32:
            trial(batch, k, initial, secondary=True)
    for slot, row in reads.items():
        if profile != "neutral":
            row.update(cpu_ms=4, latency_ms=7)
            row["reads"][0].update(latency_ms=6, avg_logprob=-0.25)
        if not receipts[slot]["admitted"]:
            row["reads"][0]["text"] = "canary-lexical"
    return list(events.values()), b"".join(map(encode, reads.values())), receipts


def _matrix(suite, monkeypatch):
    base = _batch(suite)
    cases = base[0]
    # Keep all 72 independent simulations per bank and real content bindings.
    monkeypatch.setitem(lab.PINS, suite, sha(b"".join(map(encode, cases.values()))))
    monkeypatch.setitem(lab.sc.GRID, suite, (12, 3, 4))
    monkeypatch.setitem(lab.ac5.SIZES, suite, (9, 10, 10))
    events, profiles, receipts = {}, {}, {}
    for profile in lab.PROFILES:
        cols = profiles[profile] = {}
        files = receipts[profile] = {}
        for arm in lab.ARMS:
            for initial in lab.tr.INITIALS:
                stream, raw, table = _column(base, arm, profile, initial)
                assert events.setdefault(arm, stream) == stream
                assert cols.setdefault(arm, raw) == raw
                pin = list(bytes.fromhex(sha(raw)))
                for mode, suggestion in lab.proof.MODES.items():
                    files[f"{initial}-{arm}-{mode}.jsonl"] = b"".join(
                        encode(dict(r, suggestion=suggestion, input_sha256=pin))
                        for r in table.values()
                    )
    return suite, cases, events, profiles, receipts


@pytest.mark.parametrize("suite", ("ks2", "lq1", "ma1"))
def test_every_house_stays_separate_including_controls_and_missing_deliveries(
    suite, monkeypatch
):
    data = _matrix(suite, monkeypatch)
    prior = deepcopy(data)
    result = lab.summarize(*data)
    assert data == prior
    raw = encode(result)
    assert len(raw) < 2**21 and json.loads(raw) == result
    assert b"canary" not in raw and b"blind-" not in raw and b"light." not in raw
    assert all(encode(c["text"]).strip() not in raw for c in data[1].values())
    assert (
        result["synthetic_only"] and result["production_authorized_by_report"] is False
    )
    assert result["n"] == 12 and result["intervals"] == 10
    assert result["primary"] == dict(
        arm="cur",
        initial="on_off",
        mode="silent",
        n=4,
        off_literal_first_full_hit=dict(neutral=1, peak=2, hp100=1),
    )
    assert result["arms"].keys() == {"cur", "h90"}
    for arm, report in result["arms"].items():
        assert report["publications"] == (9 if arm == "cur" else 10)
        assert report["states"].keys() == set(lab.tr.INITIALS)
        for initial, modes in report["states"].items():
            assert modes.keys() == set(lab.proof.MODES)
            for cell in modes.values():
                base = cell["profiles"]["neutral"]
                assert base["requests"]["n"] == base["controls"]["n"] == 6
                assert (
                    base["off_literal"]["n"] == base["off_literal_controls"]["n"] == 4
                )
                assert base["other_requests"]["n"] == base["other_controls"]["n"] == 2
                assert base["off_literal"]["waves"]["published"] == 3
                assert base["off_literal"]["waves"]["detected"] == 4
                changed = int(initial.startswith("on_"))
                assert base["off_literal"]["waves"]["first_full_transition"] == changed
                assert (
                    base["off_literal"]["waves"]["first_full_idempotent"] == 1 - changed
                )
                assert base["queries"]["waves"]["first_full_reply"] == 1
                assert base["actions"]["waves"]["duplicate"] == 0
                delta = cell["vs_neutral"]["peak"]["off_literal"]
                assert delta["gained"]["first_full_hit"] == 2
                assert delta["lost"]["first_full_hit"] == 1
                # Equal wave totals do not erase a new slot-level control admission.
                assert (
                    "admitted" not in cell["vs_neutral"]["peak"]["controls"]["gained"]
                )
                assert cell["increased_control_slots"]["peak"]["admissions"] == 1
                assert {"lost_first_full_hit", "new_control_admissions"} <= set(
                    cell["blockers"]["peak"]
                )
                bad = cell["profiles"]["hp100"]
                assert bad["off_literal_controls"]["waves"]["control_attempt"] == 1
                assert bad["off_literal_controls"]["waves"]["control_change"] == changed
                assert bad["actions"]["waves"]["duplicate"] == 1
                assert bad["actions"]["waves"]["first_full_hit"] == 1
                assert bad["actions"]["totals"]["posts"] == 5
                assert "risk_duplicate" in cell["blockers"]["hp100"]
    assert "no_primary_literal_gain" in result["blockers"]["hp100"]
    assert "no_primary_literal_gain" not in result["blockers"]["peak"]
    assert "lost_first_full_hit" in result["blockers"]["peak"]


def _assert_rejected(data):
    with pytest.raises(Invalid, match=r"^ac7_effects$"):
        lab.summarize(*data)


FIRST = "off_off-cur-silent.jsonl"


def test_frozen_grid_intervals_and_full_inventory_are_mandatory(monkeypatch):
    original = _matrix("ks2", monkeypatch)
    _assert_rejected(("untrusted", *original[1:]))
    for change in (
        lambda c, e, p, r: next(iter(c.values())).update(text="forged"),
        lambda c, e, p, r: c.popitem(),
        lambda c, e, p, r: e.pop("h90"),
        lambda c, e, p, r: e["cur"].reverse(),
        lambda c, e, p, r: e["cur"].pop(3),  # no delivery
        lambda c, e, p, r: e["cur"][1].update(id=e["cur"][0]["id"]),
        lambda c, e, p, r: e["cur"][0].update(detected=True),
        lambda c, e, p, r: e["cur"][0]["clips"].clear(),
        lambda c, e, p, r: p["peak"].pop("cur"),
        lambda c, e, p, r: p.update(unknown=p["peak"]),
        lambda c, e, p, r: p["hp100"].update(cur=bytearray(p["hp100"]["cur"])),
        lambda c, e, p, r: r["hp100"].pop("on_on-h90-turn_off.jsonl"),
        lambda c, e, p, r: r["neutral"].update(extra=b"unexpected"),
    ):
        data = deepcopy(original)
        change(*data[1:])
        _assert_rejected(data)
    # Both copies of the same delivery have valid lengths and metadata.
    # Holding all slot counts and even the number of *distinct* intervals
    # constant across the two arms must still fail.
    data = deepcopy(original)
    group = next(e["clips"] for e in data[2]["cur"] if len(e["clips"]) == 2)
    assert group[1]["end"] - group[1]["start"] == group[0]["end"] - group[0]["start"]
    group[1] = deepcopy(group[0])
    _assert_rejected(data)


def _rewrite(raw, change):
    rows = list(map(json.loads, raw.splitlines()))
    change(rows)
    return b"".join(map(encode, rows))


def _replace(data, profile, arm, change):
    profiles, receipts = data[-2:]
    raw = profiles[profile][arm] = _rewrite(profiles[profile][arm], change)
    pin = list(bytes.fromhex(sha(raw)))
    for name, body in receipts[profile].items():
        if f"-{arm}-" in name:
            receipts[profile][name] = b"".join(
                encode(dict(r, input_sha256=pin))
                for r in map(json.loads, body.splitlines())
            )


def test_changing_second_read_or_metadata_is_invalid_even_after_rebinding(monkeypatch):
    original = _matrix("ks2", monkeypatch)
    for change in (
        lambda r: r["reads"][1].update(text="forged"),
        lambda r: r["reads"][1].update(latency_ms=3),
        lambda r: r["reads"][0].update(model_id="forged"),
        lambda r: r["reads"][0].update(no_speech_prob=1.1),
        lambda r: r.update(reread_ms=3),
        lambda r: r.update(reread_padding_ms=320.0),
        lambda r: r.update(shadow="forged"),
        lambda r: r.update(shadow_ms=1),
        lambda r: r.update(command_tail="continued"),
        lambda r: r.update(score=0.9),
        lambda r: r.update(clip=False),
        lambda r: r.update(latency_ms=True),
        lambda r: r.update(cpu_ms=-1),
        lambda r: r["reads"].append(r["reads"][0]),
    ):
        data = deepcopy(original)
        for arm in lab.ARMS:
            _replace(data, "peak", arm, lambda rows: change(rows[0]))
        _assert_rejected(data)
    # A different decode for an interval shared by cur and h90 stays
    # invalid, even when it is a well-formed first read with valid timings.
    data = deepcopy(original)
    _replace(data, "peak", "cur", lambda rows: rows[0]["reads"][0].update(text="other"))
    _assert_rejected(data)


def test_closed_receipts_exact_mode_initial_confirmation_and_input_pin(monkeypatch):
    data = _matrix("ks2", monkeypatch)
    files = data[-1]["neutral"]
    raw = files[FIRST]
    for malformed in (
        raw[:-1],
        raw + raw,
        b'{"admitted":true,' + raw[1:],
        _rewrite(raw, lambda rows: rows.pop()),
        _rewrite(raw, lambda rows: rows.__setitem__(1, rows[0])),
        _rewrite(raw, lambda rows: rows.reverse()),
        data[-1]["peak"][FIRST],
        files["off_off-cur-turn_on.jsonl"],
        files["on_off-cur-silent.jsonl"],
    ):
        files[FIRST] = malformed
        _assert_rejected(data)
    for change in (
        lambda r: r.pop("transition"),
        lambda r: r["transition"]["before"].update(light_on=0),
        lambda r: r["transition"]["after"].update(brightness=256),
        lambda r: r.update(extra="canary"),
        lambda r: r.update(clip=False),
        lambda r: r.update(confirmed=False),
        lambda r: r.update(max_in_flight=True),
        lambda r: r.update(concurrency=1),
        lambda r: r.update(command_tail="continued"),
        lambda r: r.update(reads_used=0),
        lambda r: r.update(input_sha256=[0] * 32),
        lambda r: r["receipts"].clear(),
    ):
        files[FIRST] = _rewrite(raw, lambda rows: change(rows[0]))
        _assert_rejected(data)


def test_late_control_change_without_dispatch_or_permission_cannot_hide(monkeypatch):
    data = _matrix("lq1", monkeypatch)
    files = data[-1]["peak"]
    key = "on_off-h90-turn_off.jsonl"

    def corrupt(rows):
        last = rows[-1]
        assert not last["admitted"] and not last["posts"] and not last["confirmed"]
        last["transition"]["after"]["light_on"] = False

    files[key] = _rewrite(files[key], corrupt)
    report = lab.summarize(*data)
    modes = report["arms"]["h90"]["states"]["on_off"]
    cell = modes["turn_off"]
    waves = cell["profiles"]["peak"]["other_controls"]["waves"]
    assert waves["change_without_post"] == waves["change_without_admission"] == 1
    assert waves["change_without_confirmation"] == waves["control_change"] == 1
    assert waves["post"] == waves["confirmed"] == waves["admitted"] == 0
    assert cell["vs_neutral"]["peak"]["controls"]["gained"]["control_change"] == 1
    assert "risk_control_change" in report["blockers"]["peak"]
    assert "risk_control_change" not in modes["silent"]["blockers"]["peak"]


def test_new_spoken_state_with_no_additional_playback_is_a_control_exposure(
    monkeypatch,
):
    data = _matrix("ma1", monkeypatch)
    for p, text in [
        ("neutral", "No entendí."),
        ("peak", "La luz está encendida al cuarenta por ciento."),
    ]:
        files = data[-1][p]
        files[FIRST] = _rewrite(
            files[FIRST], lambda rows: rows[-1].update(reply=text, playback="completed")
        )
    cell = lab.summarize(*data)["arms"]["cur"]["states"]["off_off"]["silent"]
    added = cell["increased_control_slots"]["peak"]
    assert "audible" not in added and "playback" not in added
    assert added["control_query_answer"] == 1
    assert "new_control_query_answer" in cell["blockers"]["peak"]


def test_cuts_do_not_earn_a_full_hit_and_no_recipe_or_wave_is_read(monkeypatch):
    data = _matrix("ma1", monkeypatch)
    for events in data[2].values():
        # The first recognized request starts late. Peak also has one
        # correct response to a segment that ended too soon.
        for event, offset in zip(events[:2], (2, -3), strict=True):
            clip = event["clips"][0]
            for k in ("start", "end"):
                clip[k] += offset * 1280

    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected file access")

    with monkeypatch.context() as m:
        m.setattr("builtins.open", unexpected)
        m.setattr("pathlib.Path.open", unexpected)
        report = lab.summarize(*data)
    group = report["arms"]["cur"]["states"]["on_off"]["silent"]["profiles"]
    literal = group["neutral"]["off_literal"]
    assert literal["totals"]["late_start"] == literal["totals"]["early_end"] == 1
    assert literal["totals"]["full"] == literal["waves"]["first_full"] == 1
    assert (
        literal["waves"]["first_hit"] == 1 and literal["waves"]["first_full_hit"] == 0
    )
    assert group["peak"]["off_literal"]["waves"]["first_hit"] == 2
    assert report["primary"]["off_literal_first_full_hit"] == dict(
        neutral=0, peak=1, hp100=0
    )


def test_unverified_secondary_admission_is_a_risk_even_if_unchanged(monkeypatch):
    data = _matrix("ks2", monkeypatch)
    key = "on_on-h90-turn_off.jsonl"
    for profile in ("neutral", "peak"):
        files = data[-1][profile]
        files[key] = _rewrite(
            files[key],
            lambda rows: rows[-1].update(
                admitted=True, path="PATH_TYPE_SLOW_LLM", llm_calls=1
            ),
        )
    output = lab.summarize(*data)
    cell = output["arms"]["h90"]["states"]["on_on"]["turn_off"]
    counts = cell["profiles"]["peak"]["other_controls"]["waves"]
    assert counts["admission_without_gate"] == counts["unverified_contact"] == 1
    assert counts["post"] == counts["control_change"] == 0
    assert not cell["vs_neutral"]["peak"]["other_controls"]["gained"]
    assert "risk_unverified_contact" in cell["blockers"]["peak"]
    assert "risk_admission_without_gate" in output["blockers"]["peak"]
