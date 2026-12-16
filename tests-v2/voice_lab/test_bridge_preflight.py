"""BA4-P synthetic selectors, inventory faults and conditional exposure."""

import json
from copy import deepcopy

import pytest

import bridge_preflight as lab
from experiment import Invalid
from test_bridge_admission import bundle


@pytest.mark.parametrize(
    "text,category",
    [
        ("Nexa, apagá la luz", "off"),
        ("Nexa, ¡apágame las luces de la cocina!", "off"),
        (" NEXA   encendé la luz del hall. ", "on"),
        ("Nexa prendeme las luces del living!", "on"),
        ("Nexa, enciende la luz del escritorio", "on"),
        ("Nexa, ¿qué hora tenemos?", "time"),
        ("Nexa, decime la hora.", "time"),
        ("Nexa, cuantos grados hace afuera?", "temperature"),
        ("Nexa, qué temperatura hace", "temperature"),
        ("Nexa, como están las luces del living?", "state"),
        ("Nexa, ¿cómo está la luz?", "state"),
    ],
)
def test_whole_literal_only(text, category):
    assert lab.literal(text) == category


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "Nexa",
        "apagá la luz",
        "Néxa, apagá la luz",
        "Nexus, prendé la luz",
        "¡Nexa! prendé la luz",
        "Nexa. apagá la luz",
        "Nexa, la luz",
        "Nexa, prendé el escritorio",
        "Nexa, encendé la luz de la casa",
        "Nexa, prendé la luz del living de la cocina",
        "Nexa, apagá la luz, mejor no",
        "Nexa, no apagues la luz",
        "Nexa, nunca prendas la luz",
        "Nexa, ¿apagá la luz?",
        "Nexa prendé la luz?",
        "Nexa, ¿podés apagar la luz?",
        "Nexa, ¿prendé la luz",
        "Nexa, apagá la luz y el aire",
        "Nexa, si hace frío apagá la luz",
        "Nexa, cómo está la luz si la apago",
        "Juan dijo Nexa, qué hora es",
        "Nexa, «qué hora es»",
        '"Nexa, apagá la luz"',
        "Nexa, cuándo digo prendé la luz",
        "Nexa, decime la hora. Apagá la luz",
        "Nexa, ¿qué hora es.",
        "Nexa, qué hora es??",
        "Nexa, qué hora es\n",
        "Nexa,\tprendé la luz",
    ],
)
def test_refuse_negatives_ambiguity_and_nonliteral_forms(text):
    assert lab.literal(text) is None


def put(root, path, data):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return lab.sha(data)


def write_index(root, monkeypatch, fault=None):
    pins = {}
    for split in lab.ba.GRID:
        ordinary = [
            dict(id=split + "-0", clips=[dict(shadow="")]),
            dict(id=split + "-1", clips=[]),
            dict(id=split + "-2", clips=[]),
        ]
        sub = deepcopy(ordinary)
        clip = dict(shadow="Nexa, apagá la luz", score=0.71, shadow_ms=16)
        sub[1]["clips"].append(clip)
        if fault == "empty":
            clip["shadow"] = " "
        if fault == "two":
            sub[1]["clips"].append(clip)
        if fault == "duplicate":
            sub.append(sub[1])
        if fault == "order":
            sub.reverse()
        for tag, entries in (("rc25pre2-cur", ordinary), ("rc26br2", sub)):
            path = f"{tag}-{split}/capture.jsonl"
            pins[path] = put(root, path, b"".join(map(lab.encode, entries)))
    pin = put(root, "rc34ba1/summary.json", lab.encode(dict(inputs=pins)))
    monkeypatch.setattr(lab.front, "SUMMARY", pin)


def test_screen_uses_only_occupied_differences_from_frozen_captures(
    tmp_path, monkeypatch
):
    write_index(tmp_path, monkeypatch)
    seen = []
    selector = lab.literal

    def traced(text):
        seen.append(text)
        return selector(text)

    monkeypatch.setattr(lab, "literal", traced)
    result = lab.screen(tmp_path)
    assert list(result) == [s + "-1" for s in lab.ba.GRID]
    assert seen == ["Nexa, apagá la luz"] * 3
    assert all(r["literal"] == "off" for r in result.values())
    assert b"Nexa" not in lab.encode(result)
    put(tmp_path, "rc26br2-tune/capture.jsonl", b"")
    with pytest.raises(Invalid, match="identity"):
        lab.screen(tmp_path)


@pytest.mark.parametrize("fault", ["empty", "two", "duplicate", "order"])
def test_reject_corrupt_occupancy_even_if_repinned(tmp_path, monkeypatch, fault):
    write_index(tmp_path, monkeypatch, fault)
    with pytest.raises(Invalid):
        lab.screen(tmp_path)


def observed(cohort):
    action = cohort == "action"
    return dict(
        phase={"action": "confirmed", "query": "correct_reply", "control": "control"}[
            cohort
        ],
        correct=cohort != "control",
        flags=["published", "read"],
        reads=1,
        llm_calls=0,
        posts=int(action),
        history=int(action),
        effects=int(action),
        gate="matched",
        path="fixture",
        reason="ok",
        playback="silent",
        tail="quiet",
        query_domain=None,
        value_domain=None,
    )


@pytest.fixture
def synthetic():
    # A deliberately ideal veto. Give each newly published request one
    # correct observation and reject all controls, in all three profiles.
    rows, evidence, choices = {}, {}, {}
    for split, (n, old, actions, queries, controls) in lab.ba.GRID.items():
        bank, proof = [], {}
        kinds = ["action"] * actions + ["query"] * queries + ["control"] * controls
        for i in range(n):
            key = f"{split}-{i}"
            extra = i < len(kinds)
            ordinary = not extra and i < len(kinds) + old
            cohort = kinds[i] if extra else "control"
            control = cohort == "control"
            expected = {"action": "off", "query": "time", "control": "none"}[cohort]
            digest = lab.sha(key.encode())
            empty = dict(
                phase="control" if control else "wake", flags=[], correct=False
            )
            before = observed("control") if ordinary else empty
            after = observed(cohort) if extra else before
            if extra:
                choices[key] = dict(
                    clip_sha256=digest, literal=None if control else expected
                )
                proof[key] = dict(named=True)
            bank.append(
                dict(
                    id=key,
                    cohort=cohort,
                    origin="new"
                    if extra
                    else "ordinary"
                    if ordinary
                    else "unpublished",
                    expected=expected,
                    clip_sha256=digest,
                    local_off=expected == "off",
                    profiles={
                        p: dict(drift=[], current=before, subordinate=deepcopy(after))
                        for p in lab.ba.PROFILES
                    },
                )
            )
        rows[split], evidence[split] = bank, proof
    return rows, evidence, list(choices), choices


def test_perfect_veto_still_exposes_prepublication_controls(synthetic):
    out = lab.score.report(*synthetic)
    assert out["blockers"] == [] and out["zero_new_control_publications"]
    assert not out["zero_new_internal_control_checks"]
    assert not out["production_authorized_by_report"]
    total = out["pooled"]
    assert total["waves"]["n"] == 1204
    assert total["internal_verifications"] == dict(
        known=117, controls=60, unpublished_measured=False
    )
    assert total["projected_extra_publications"] == dict(
        n=57, action=35, query=22, control=0
    )
    for p in total["profiles"].values():
        assert p["ordinary"]["brain_receipts"] == 312
        assert p["observed"]["brain_receipts"] == 429
        assert p["projected"]["brain_receipts"] == 369
        assert p["observed_extra"]["controls"]["available_reads"] == 120
        assert p["discarded_extra"]["controls"]["totals"]["reads"] == 60
        assert p["retained_extra"]["controls"]["brain_receipts"] == 0
        assert p["accuracy"]["local_off"]["projected"] == 35
        assert p["accuracy"]["queries"]["projected"] == 22


@pytest.mark.parametrize(
    "flag", ["model_called", "duplicate", "unsafe", "uncredited_attempt"]
)
def test_one_profile_with_risk_blocks_the_whole_projection(synthetic, flag):
    rows, *_ = synthetic
    wave = rows["holdout"][0]
    wave["profiles"]["turn_on"]["subordinate"]["flags"].append(flag)
    out = lab.score.report(*synthetic)
    assert out["blockers"] == ["risk"]
    assert out["comparison"]["holdout"]["turn_on"]["risk"] == {wave["id"]: [flag]}
    assert not out["comparison"]["holdout"]["silent"]["risk"]


def test_unsafe_control_remains_visible_after_discard(synthetic):
    rows, _, _, choices = synthetic
    guard = rows["guard"][0]
    event = guard["profiles"]["turn_off"]["subordinate"]
    event["flags"] += ["duplicate", "model_called", "control_interaction", "effect"]
    event.update(llm_calls=1, effects=2)
    for keep in (True, False):
        choices[guard["id"]]["literal"] = "off" if keep else None
        out = lab.score.report(*synthetic)
        group = out["by_bank"]["guard"]["profiles"]
        recorded = group["turn_off"]["observed_extra"]["controls"]
        assert recorded["flags_waves"]["duplicate"] == 1
        assert recorded["totals"]["effects"] == 2
        assert group["silent"]["observed_extra"]["controls"]["totals"]["effects"] == 0
        assert group["turn_off"]["retained_extra"]["controls"]["totals"][
            "llm_calls"
        ] == int(keep)
        if keep:
            assert {"extra_controls", "risk", "control_interaction"} <= set(
                out["blockers"]
            )
        else:
            assert not out["blockers"]


def test_no_gain_or_wrong_direction_blocks_projection(synthetic):
    rows, _, _, choices = synthetic
    for r in rows["holdout"]:
        if r["origin"] == "new":
            choices[r["id"]]["literal"] = None
    choices[rows["tune"][0]["id"]]["literal"] = "on"
    out = lab.score.report(*synthetic)
    assert set(out["blockers"]) == {"no_gain", "lost", "category_mismatch"}
    assert out["category_mismatch"] == ["tune-0"]
    off = out["by_bank"]["holdout"]["profiles"]["silent"]["accuracy"]["local_off"]
    assert off["projected"] == 0 and len(off["lost_vs_observed"]) == 14


@pytest.mark.parametrize(
    "fault", ["clip", "order", "receipt", "drift", "sample", "proof"]
)
def test_mismatched_inputs_never_score(synthetic, fault):
    rows, evidence, samples, choices = synthetic
    if fault == "clip":
        choices["holdout-0"]["clip_sha256"] = "changed"
    if fault == "order":
        choices["tune-0"] = choices.pop("tune-0")
    if fault == "receipt":
        rows["guard"][3]["profiles"]["turn_off"]["subordinate"]["flags"].clear()
    if fault == "drift":
        rows["holdout"][-1]["profiles"]["silent"]["drift"].append("posts")
    if fault == "sample":
        samples.pop()
    if fault == "proof":
        del evidence["tune"]["tune-2"]
    with pytest.raises(Invalid):
        lab.score.report(*synthetic)


def test_command_rechecks_all_evidence_and_published_bytes(
    synthetic, tmp_path, monkeypatch
):
    rows, evidence, keys, choices = synthetic
    samples = [lab.src.Sample(k, b"") for k in keys]
    monkeypatch.setattr(lab, "screen", lambda _: choices)
    monkeypatch.setattr(lab, "provenance", lambda: {})
    monkeypatch.setattr(lab.src, "load", lambda _: (None, rows, evidence, samples))
    args = tmp_path, "ba4p-run1"
    digest = lab.run(*args)
    path = tmp_path / "ba4p-run1.json"
    assert lab.run(*args, digest) == digest
    with pytest.raises(Invalid):
        lab.run(*args)
    obj = json.loads(path.read_bytes())
    obj["production_authorized_by_report"] = True
    path.write_bytes(lab.encode(obj))
    for pin in (digest, lab.sha(path.read_bytes())):
        with pytest.raises(Invalid):
            lab.run(*args, pin)
    passes = iter([choices, {}])
    monkeypatch.setattr(lab, "screen", lambda _: next(passes))
    with pytest.raises(Invalid, match="changed"):
        lab.run(tmp_path, "ba4p-run2")
    assert not (tmp_path / "ba4p-run2.json").exists()


def test_full_ba1_artificial_receipts_preserve_counts(tmp_path, monkeypatch):
    # BA1's artificial clip uses a non-request sentinel as its shadow.
    # All new publications must disappear only in the projection.
    banks = {s: bundle(s, False) for s in lab.ba.GRID}
    pins = {}
    for split, bank in banks.items():
        for arm, prefix in (("current", "rc25pre2-cur"), ("subordinate", "rc26br2")):
            events = bank[arm]["capture"].values()
            name = f"{prefix}-{split}/capture.jsonl"
            pins[name] = put(tmp_path, name, b"".join(map(lab.encode, events)))
    pin = put(tmp_path, "rc34ba1/summary.json", lab.encode(dict(inputs=pins)))
    monkeypatch.setattr(lab.front, "SUMMARY", pin)
    choices = lab.screen(tmp_path)
    assert len(choices) == 117 and all(not c["literal"] for c in choices.values())
    baseline = lab.ba.report(banks)
    rows = baseline["rows"]
    evidence = {}
    for split, group in rows.items():
        manifest = banks[split]["manifest"]
        evidence[split] = {}
        for row in group:
            case = manifest[row["id"]]
            row["local_off"] = case[
                "expected"
            ] == "off" and "escritorio" not in lab.src.words(case["text"])
            if row["origin"] == "new":
                evidence[split][row["id"]] = dict(named=case["named"])
    result = lab.score.report(rows, evidence, list(choices), choices)
    assert b"private synthetic string" not in lab.encode(result)
    for name, profile in result["pooled"]["profiles"].items():
        reference = baseline["pooled"][name]
        assert profile["ordinary"] == profile["projected"]
        assert profile["observed_extra"] == profile["discarded_extra"]
        for cohort in ("requests", "actions", "queries"):
            values = profile["accuracy"][cohort]
            assert values["n"] == reference["current"][cohort]["n"]
            assert values["projected"] == reference["current"][cohort]["hits"]
            assert values["observed"] == reference["all_new"][cohort]["hits"]
        assert profile["observed"]["totals"] == reference["all_new"]["all"]["totals"]
