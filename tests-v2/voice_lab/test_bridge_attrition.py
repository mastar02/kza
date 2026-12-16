"""BA6-D. Synthetic stand-ins only, including the frozen BA5 result."""

import json
from copy import deepcopy

import pytest

import bridge_attrition as lab
import bridge_attrition_score as diag
import test_bridge_preflight as prior
from experiment import Invalid

synthetic = prior.synthetic
OFF = "Nexa apagá la luz"
NOT_LITERAL = "Nexa apagá la luz por favor"
CONTROL = "Nexa no apagues la luz"


@pytest.mark.parametrize(
    "verifier,stage",
    [
        ("Nexa, apagá la luz.", "retained"),
        ("...", "empty"),
        ("Néxa, apagá la luz", "name"),
        ("Nexa. apagá la luz", "name"),
        (CONTROL, "negation"),
        ("Nexa apagá o prendé la luz", "multiple_verbs"),
        ("Nexa prendé la luz mañana", "conflict"),
        (NOT_LITERAL, "primary_only"),
    ],
)
def test_observations_are_label_free(verifier, stage):
    out = diag.readings(OFF, verifier, verifier)
    assert out["stage"] == stage
    assert out["against_verifier"]["reread"]["same_text"]
    assert out["signals"]["reread"] == out["signals"]["verifier"]
    assert b"Nexa" not in lab.encode(out)


def test_lexical_name_and_agreement_never_infer_gate():
    pair = diag.readings(OFF, CONTROL, "Néxa apaga la luz.")
    assert pair["signals"]["verifier"]["initial_token"]
    assert not pair["signals"]["verifier"]["literal_name"]
    assert pair["against_verifier"]["primary"]["same_words"]
    assert pair["against_verifier"]["reread"]["negation_differs"]
    assert "gate" not in pair
    assert diag.readings(NOT_LITERAL, OFF, NOT_LITERAL)["stage"] == "neither_formula"


# Four artificial losses: punctuation, reference outside with and without
# matching tokens, and an explicit conflict on a covered reference.
LOST = [
    (OFF, OFF + ".."),
    (NOT_LITERAL, NOT_LITERAL),
    (NOT_LITERAL, "Nexa la luz"),
    (OFF, "Nexa prende la luz mañana"),
]


def _turn(split, number, row):
    cohort = row["cohort"]
    control = cohort == "control"
    text = {"control": CONTROL, "action": OFF, "query": "Nexa dime la hora"}[cohort]
    verifier = text
    if split == "tune" and number < len(LOST):
        text, verifier = LOST[number]
    if split == "tune" and number == 4:
        text = verifier = "Nexa prendé el escritorio"
        row.update(expected="room_on", local_off=False)
    if split == "guard" and number == 0:
        verifier = OFF
    for profile, pair in row["profiles"].items():
        obs = pair["subordinate"]
        if not control:
            obs["flags"].append("admitted")
        if profile == "turn_off" and (split, number) in (("guard", 0), ("tune", 1)):
            obs["flags"].append("model_called")
            obs["llm_calls"] = 1
            if control:
                obs["flags"].append("control_interaction")
                obs.update(gate="outside_pattern", reason="unverified_multi_rate_wake")
    return text, verifier


@pytest.fixture
def bank(synthetic, tmp_path, monkeypatch):
    rows, old_evidence, *_ = synthetic
    keys, pins, evidence = [], {}, {}
    for split, group in rows.items():
        current, subordinate, readings, cases = [], [], [], []
        evidence[split] = {}
        for n, row in enumerate(group):
            key = f"{split}-{n % 2}-{n:03}-0"
            old_key = row["id"]
            row.update(id=key, sha256=lab.sha(key.encode()))
            text, verifier = CONTROL, "ordinary"
            ordinary = (
                [dict(kind=1, shadow=verifier)] if row["origin"] == "ordinary" else []
            )
            clips = ordinary
            if row["origin"] == "new":
                keys.append(key)
                evidence[split][key] = old_evidence[split][old_key]
                text, verifier = _turn(split, n, row)
                clips = [dict(kind=5, shadow=verifier, tag=key)]
                row["clip_sha256"] = lab.proof.signature(clips[0])
            data = dict(id=key, sha256=row["sha256"])
            current.append(dict(**data, clips=ordinary))
            subordinate.append(dict(**data, clips=clips))
            cases.append(
                dict(
                    **data,
                    split=split,
                    text=text,
                    profile="near",
                    named=True,
                    expected=row["expected"],
                    action=row["cohort"] == "action",
                    request=row["cohort"] != "control",
                )
            )
            if clips:
                readings.append(
                    dict(
                        **data,
                        clip=0,
                        shadow=verifier,
                        reads=[dict(text=text), dict(text="Nexa, prendé la luz")],
                    )
                )
        for tag, filename, events in (
            ("rc25pre2-cur", "capture", current),
            ("rc26br2", "capture", subordinate),
            ("rc26asr2", "reads", readings),
        ):
            name = f"{tag}-{split}/{filename}.jsonl"
            pins[name] = prior.put(tmp_path, name, b"".join(map(lab.encode, events)))
        manifest = f"{split}/manifest.jsonl"
        monkeypatch.setitem(
            lab.BANKS,
            split,
            prior.put(tmp_path, manifest, b"".join(map(lab.encode, cases))),
        )
    pin = prior.put(tmp_path, "rc34ba1/summary.json", lab.encode(dict(inputs=pins)))
    monkeypatch.setattr(lab.front, "SUMMARY", pin)
    screens = lab.formulas.screen(tmp_path)
    projected = lab.formulas.compare(rows, evidence, keys, *screens)
    validation = dict(
        git=lab.BA5_COMMIT,
        dirty=False,
        lab={"bridge_formulas.py": lab.exp.digest(lab.exp.LAB / "bridge_formulas.py")},
    )
    source = dict(frozen=lab.formulas.FROZEN, preflight=dict(validation=validation))
    sealed = lab.encode(dict(source=source, **projected))
    monkeypatch.setattr(
        lab, "BA5", ("test.json", prior.put(tmp_path, "test.json", sealed))
    )
    monkeypatch.setattr(lab.formulas, "provenance", lambda: {})
    samples = [lab.src.Sample(k, b"") for k in keys]
    monkeypatch.setattr(lab.src, "load", lambda _: (None, rows, evidence, samples))
    return rows, projected, pins


def test_all_profiles_and_guard_preserve_hits_and_exposure(tmp_path, bank):
    report = lab.report(tmp_path)
    encoded = lab.encode(report)
    assert b"Nexa" not in encoded and b'ordinary"' not in lab.encode(report["records"])
    assert not report["production_authorized_by_report"]
    assert len(report["records"]) == 117
    assert report["pooled"]["waves"]["n"] == 1204
    assert report["pooled"]["ordinary_publications"] == 312
    assert report["pooled"]["internal_verifications"]["controls"] == 60
    assert {"lost", "risk", "control_interaction", "extra_controls"} <= set(
        report["ba5_blockers"]
    )
    for p, data in report["pooled"]["profiles"].items():
        requests = data["requests"]
        assert [requests[k] for k in ("ordinary", "ba4", "ba5", "p12")] == [
            0,
            52,
            53,
            57,
        ]
        assert requests["recovered_vs_ba4"] == ["tune-0-004-0"]
        lost = data["losses"]
        assert lost["ids"] == requests["lost_vs_p12"]
        assert len(lost["local_matched_no_model_no_risk"]) == 4 - int(p == "turn_off")
        assert lost["kind"] == dict(
            outside_same_words=1,
            outside_changed_words=1,
            surface_only=1,
            changed_words=1,
        )
        assert lost["direction"]["verifier"] == dict(same=2, none=1, opposite=1)
        assert lost["against_verifier"]["primary"]["opposed"] == 1
        for strata in data["strata"].values():
            assert sum(part["extras"] for part in strata.values()) == 117
            assert sum(part["correct_p12"] for part in strata.values()) == 57
            assert sum(part["correct_ba5"] for part in strata.values()) == 53
        guard = report["by_bank"]["guard"]["profiles"][p]
        assert guard["requests"]["n"] == 0
        assert guard["cells"]["discarded_control"]["waves"] == 44
        kept = guard["cells"]["retained_control"]
        assert kept["rejected"] == 1
        assert kept["rejected_after_model"] == int(p == "turn_off")
        assert kept["totals"]["llm_calls"] == int(p == "turn_off")
    assert report["records"][0]["profiles"]["silent"]["reads"] == 1


@pytest.mark.parametrize(
    "fault", ["clip", "shadow", "identity", "reads", "order", "label"]
)
def test_disallow_rebound_evidence(tmp_path, bank, fault):
    rows, projected, pins = bank
    name = "rc26asr2-tune/reads.jsonl"
    entries = list(lab.src.mapping((tmp_path / name).read_bytes(), True).values())
    if fault == "clip":
        rows["tune"][0]["clip_sha256"] = "0" * 64
    if fault == "shadow":
        entries[0]["shadow"] = OFF
    if fault == "identity":
        entries[0]["sha256"] = "0" * 64
    if fault == "reads":
        entries[0]["reads"].pop()
    if fault == "order":
        entries.reverse()
    if fault == "label":
        rows["tune"][0]["expected"] = "on"
    pins[name] = prior.put(tmp_path, name, b"".join(map(lab.encode, entries)))
    with pytest.raises(Invalid):
        lab._facts(tmp_path, "tune", rows["tune"], projected, pins)


@pytest.mark.parametrize("fault", ["population", "exposure", "hits", "id"])
def test_deny_inconsistent_totals_even_for_one_profile(tmp_path, bank, fault):
    rows, result, pins = bank
    facts = lab._facts(tmp_path, "tune", rows["tune"], result, pins)
    prior_group = result["ba5"]["by_bank"]["tune"]
    delta = result["delta"]["by_bank"]["tune"]
    if fault == "population":
        facts.pop()
    if fault == "exposure":
        prior_group["profiles"]["turn_on"]["discarded_extra"]["controls"][
            "brain_receipts"
        ] += 1
    if fault == "hits":
        delta["requests"]["turn_off"]["ba5"] += 1
    if fault == "id":
        delta["requests"]["silent"]["lost_vs_p12"].reverse()
    with pytest.raises(Invalid):
        diag.group(facts, prior_group, delta)


@pytest.mark.parametrize("fault", ["pin", "git", "projection", "protocol"])
def test_refuse_mutated_seal_even_with_recomputed_hash(
    tmp_path, bank, monkeypatch, fault
):
    name, _ = lab.BA5
    report = json.loads((tmp_path / name).read_bytes())
    if fault == "git":
        report["source"]["preflight"]["validation"]["git"] = "a" * 40
    if fault == "protocol":
        report["source"]["frozen"].clear()
    if fault in ("pin", "projection"):
        report["ba5"]["blockers"] = []
    digest = prior.put(tmp_path, name, lab.encode(report))
    if fault != "pin":
        monkeypatch.setattr(lab, "BA5", (name, digest))
    with pytest.raises(Invalid):
        lab._projection(tmp_path)


def test_cli_freeze_before_labels_verify_and_refuse_partial_output(
    tmp_path, bank, monkeypatch, capsys
):
    events = []
    original_screen = lab.formulas.screen
    original_load = lab.src.load

    def screen(root):
        events.append("screen")
        return original_screen(root)

    def load(root):
        events.append("load")
        return original_load(root)

    monkeypatch.setattr(lab.formulas, "screen", screen)
    monkeypatch.setattr(lab.src, "load", load)
    args = [str(tmp_path), "ba6d-fixture"]
    assert lab.main(args) == 0
    path = tmp_path / "ba6d-fixture.json"
    digest = capsys.readouterr().out.strip()
    assert digest == lab.sha(path.read_bytes())
    assert lab.main(args + ["--verify", digest]) == 0
    assert capsys.readouterr().out.strip() == digest
    assert events == ["screen", "load"] * 4
    assert lab.main(args) == 2
    report = json.loads(path.read_bytes())
    before = deepcopy(report)
    report["records"].pop()
    path.write_bytes(lab.encode(report))
    assert lab.main(args + ["--verify", lab.sha(path.read_bytes())]) == 2
    assert capsys.readouterr().out == "BA6-D rejected\n" * 2
    del before["source"], report["source"]
    changes = iter([before, report])
    monkeypatch.setattr(lab, "report", lambda _: next(changes))
    with pytest.raises(Invalid, match="changed"):
        lab.run(tmp_path, "ba6d-unstable")
    assert not (tmp_path / "ba6d-unstable.json").exists()


def test_rejected_p12_proposals_are_not_ba5_losses(tmp_path, bank):
    rows, _, pins = bank
    _, _, evidence, samples = lab.src.load(tmp_path)
    for n in (0, 6):
        event = rows["tune"][n]["profiles"]["silent"]["subordinate"]
        event.update(
            correct=False,
            flags=["published", "read"],
            gate="tokens_disagree",
            phase="rejected",
            reason="unverified_multi_rate_wake",
            posts=0,
            history=0,
            effects=0,
        )
    projection = lab.formulas.compare(
        rows, evidence, [s.key for s in samples], *lab.formulas.screen(tmp_path)
    )
    facts = lab._facts(tmp_path, "tune", rows["tune"], projection, pins)
    group = diag.group(
        facts,
        projection["ba5"]["by_bank"]["tune"],
        projection["delta"]["by_bank"]["tune"],
    )
    profile = group["profiles"]["silent"]
    assert len(profile["losses"]["ids"]) == 3
    assert len(group["profiles"]["turn_on"]["losses"]["ids"]) == 4
    assert profile["exposure"]["ordinary"]["brain_receipts"] == 73
    assert profile["exposure"]["observed"]["brain_receipts"] == 112
    assert profile["exposure"]["projected"]["brain_receipts"] == 105
    for status in ("retained_failed", "discarded_failed"):
        cell = profile["cells"][status]
        assert cell["rejected_by"]["gate"] == dict(tokens_disagree=1)
        assert cell["rejected"] == sum(cell["stage"].values()) == 1
