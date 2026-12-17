"""BA14-E. In-memory synthetic runs and externally pinned temporary stand-ins."""

from copy import deepcopy

import pytest

import live_admission as lab
import test_bridge_admission as ba1
import test_bridge_attrition as ba6
from experiment import Invalid
from hybrid_run import encode
from test_bridge_preflight import put

banks = ba1.banks
synthetic = ba6.synthetic
bank = ba6.bank


def test_reproduce_ba7_with_the_original_ba1_grid_and_fail_closed_on_drift(
    tmp_path, bank, monkeypatch
):
    rows, _, pins = bank
    previous = lab.courtesy.report(tmp_path)
    obj = dict(source=dict(frozen=lab.courtesy.FROZEN), **previous)
    path = lab.BA7[0]

    def freeze():
        monkeypatch.setattr(lab, "BA7", (path, put(tmp_path, path, encode(obj))))

    freeze()
    assert lab._reference(tmp_path) == (rows, previous["ba7"], pins)
    (tmp_path / path).write_bytes(b"{}")
    with pytest.raises(Invalid, match="identity"):
        lab._reference(tmp_path)
    obj["ba7"]["by_bank"]["guard"]["profiles"]["turn_off"]["observed"]["totals"][
        "llm_calls"
    ] += 1
    freeze()
    with pytest.raises(Invalid, match="live_projection"):
        lab._reference(tmp_path)


@pytest.fixture
def runs(tmp_path, monkeypatch, banks):
    # Reduced grid. Exercise real BA1 receipt validation and BA7 counting,
    # replacing only the heavyweight loader and its fixed population of 117.
    root = tmp_path.resolve()
    choices, captures, pins = {}, {}, {}
    keep = set()
    for split, bundle in banks.items():
        cases = bundle["manifest"]
        # Every time question loses its first annotated sample. Keep the
        # same receipt to separate a correct answer from an intact recording.
        for case in cases.values():
            if case["expected"] == "time":
                case["onset"] = 8 * 1280 - 1
        current = bundle["current"]["capture"]
        observe = bundle["subordinate"]["capture"]
        streams = dict(current=current, subordinate=observe, h90=bundle["h90"])
        veto = deepcopy(observe)
        for key, case in cases.items():
            if not bundle["cases"][key]["verified_extra"]:
                continue
            text = {
                "off": "Nexa, podés apagar la luz.",
                "time": "Nexa, ¿qué hora es?",
            }.get(case["expected"], "Nexa no apagues la luz")
            for source in (observe, bundle["h90"], veto):
                source[key]["clips"][0]["shadow"] = text
            bundle["subordinate"]["reads"][key, 0]["shadow"] = text
            bundle["cases"][key] = lab.proof.compare(key, case, streams, True)
            choices[key] = dict(
                literal=lab.courtesy.literal(text),
                clip_sha256=lab.proof.signature(observe[key]["clips"][0]),
            )
            if case["expected"] in ("off", "time"):
                keep.add(key)
            else:
                veto[key].update(dropped=1, clips=[])
                if not case["request"] and split == "guard":
                    bundle["subordinate"]["receipts"]["turn_on"][key, 0][
                        "llm_calls"
                    ] = 1
        captures[split] = dict(current=current, observe=observe, veto=veto)
        for tag, events in (("rc25pre2-cur", current), ("rc26br2", observe)):
            path = f"{tag}-{split}/capture.jsonl"
            pins[path] = put(root, path, b"".join(map(encode, events.values())))
        pin = put(
            root, f"{split}/manifest.jsonl", b"".join(map(encode, cases.values()))
        )
        monkeypatch.setitem(lab.BANKS, split, pin)

    rows = lab.ba.report(banks)["rows"]
    for group in rows.values():
        for row in group:
            row["local_off"] = row["expected"] == "off"
    projection = dict(
        choices=choices,
        by_bank={s: lab.score._group(group, keep) for s, group in rows.items()},
        comparison={s: {p: dict(risk={}) for p in lab.ba.PROFILES} for s in rows},
        blockers=["lost"],
        zero_new_internal_control_checks=False,
    )
    monkeypatch.setattr(lab, "_reference", lambda _: (rows, projection, pins))
    return captures


def test_full_transfer_without_ids_or_text_keeps_controls_and_profile_specific_calls(
    tmp_path, runs
):
    for group in runs.values():
        for stream in group.values():
            for event in stream.values():
                for clip in event["clips"]:
                    clip["shadow_ms"] += 3
    before = deepcopy(runs)
    result = lab.report(tmp_path, runs)
    assert before == runs
    assert result["all_banks_attributed"]
    assert not result["initial_light_on"] and not result["initial_cosmos_on"]
    assert not result["transitions_measured"]
    assert not result["production_authorized_by_report"]
    assert result["blocked_by"] == ["internal_control", "lost"]
    guard = result["by_bank"]["guard"]
    assert guard["withheld_in_veto"]["control"] == 1
    for profile in lab.ba.PROFILES:
        cell = guard["profiles"][profile]
        assert cell["controls"]["observe"]["brain_receipts"] == 2
        assert cell["controls"]["veto"]["brain_receipts"] == 1
        assert cell["withheld_in_veto"]["controls"]["totals"]["llm_calls"] == int(
            profile == "turn_on"
        )
        assert not cell["veto"]["totals"]["llm_calls"]
        for split in ("tune", "holdout"):
            items = result["by_bank"][split]["profiles"][profile]
            assert items["accuracy"]["requests"] == dict(
                n=5,
                current=1,
                observe=4,
                veto=3,
                gained_vs_current=2,
                lost_vs_observe=1,
            )
            coverage = items["first_request_coverage"]
            assert coverage["veto"]["complete"] == dict(waves=2, hits=2)
            assert coverage["veto"]["partial"] == dict(waves=1, hits=1)
            assert coverage["veto"]["unpublished"] == dict(waves=2, hits=0)
            assert coverage["current"]["partial"] == dict(waves=0, hits=0)
            assert items["accuracy"]["local_off"]["veto"] == 1
            assert items["accuracy"]["queries"]["lost_vs_observe"] == 1
            assert items["observe_extra"]["all"]["brain_receipts"] == 5
            assert items["veto_extra"]["all"]["brain_receipts"] == 2
            assert not items["veto_extra"]["controls"]["brain_receipts"]
    raw = encode(result)
    assert b"Nexa" not in raw
    assert all(
        key.encode() not in raw for group in runs.values() for key in group["observe"]
    )


@pytest.mark.parametrize(
    "change,field",
    [
        ({"shadow": "different synthetic verifier"}, "clip_shadow"),
        ({"leading_speech_cut": True}, "clip_leading_speech_cut"),
        ({"end": 29 * 1280}, "clip_end"),
        ({"solo": False}, "clip_solo"),
        ({"command_tail": "continued"}, "clip_command_tail"),
        ({"kind": 1}, "clip_kind"),
        ({"rms": 0.005}, "clip_rms"),
    ],
)
def test_even_a_single_changed_field_with_same_occupancy_blocks_all_profiles(
    tmp_path, runs, change, field
):
    offer = list(runs["tune"]["veto"].values())[1]
    offer["clips"][0].update(change)
    out = lab.report(tmp_path, runs)
    assert "capture_drift" in out["blocked_by"] and not out["all_banks_attributed"]
    assert out["by_bank"]["guard"]["attributed"]
    tune = out["by_bank"]["tune"]
    assert not tune["attributed"] and tune["profiles"] is None
    assert tune["parity"]["veto"]["differences_by_field"] == {field: 1}


def test_same_total_hides_removed_and_added_publication_and_a_missing_drop(
    tmp_path, runs
):
    group = list(runs["tune"]["veto"].values())
    group[1]["clips"], group[2]["clips"] = group[2]["clips"], group[1]["clips"]
    group[2]["dropped"] = 0
    group[-1]["trace"][0][0] = 0.01
    out = lab.report(tmp_path, runs)["by_bank"]["tune"]
    delta = out["parity"]["veto"]
    assert delta["expected_publications"] == delta["actual_publications"]
    assert delta["different_waves"] == 3
    assert delta["differences_by_field"] == dict(
        lost_publication=1, added_publication=1, dropped=1, trace=1
    )
    assert out["profiles"] is None


@pytest.mark.parametrize(
    "defect",
    ["file", "split", "arm", "order", "missing", "identity", "sha", "count", "timing"],
)
def test_corrupt_inventory_is_not_a_capture_difference(tmp_path, runs, defect):
    group = runs["holdout"]
    rows = group["current"]
    first = next(iter(rows.values()))
    if defect == "file":
        (tmp_path / "rc26br2-holdout/capture.jsonl").write_bytes(b"")
    elif defect == "split":
        runs["blind"] = {}
    elif defect == "arm":
        group["unexpected"] = rows
    elif defect == "order":
        group["current"] = dict(reversed(rows.items()))
    elif defect == "missing":
        rows.popitem()
    elif defect == "identity":
        first["id"] = "foreign"
    elif defect == "sha":
        first["sha256"] = "f" * 64
    elif defect == "count":
        first["selected"] = True
    else:
        first["clips"][0]["shadow_ms"] = -1
    with pytest.raises(Invalid):
        lab.report(tmp_path, runs)


def test_cache_clock_is_frozen_and_drift_is_checked_even_without_a_publication(
    tmp_path, runs
):
    quiet = list(runs["holdout"]["current"].values())[-1]
    assert not quiet["clips"]
    quiet["trace"][0][2] = quiet["max_wake_ms"] = 10.0
    out = lab.report(tmp_path, runs)["by_bank"]["holdout"]
    assert not out["attributed"]
    assert out["parity"]["current"]["differences_by_field"] == dict(
        trace=1, max_wake_ms=1
    )


def test_repeated_clip_invalidates_transfer_even_when_the_first_matches(tmp_path, runs):
    first = next(iter(runs["guard"]["observe"].values()))
    first["clips"].append(deepcopy(first["clips"][0]))
    first.update(detected=2, selected=2)
    out = lab.report(tmp_path, runs)["by_bank"]["guard"]
    assert out["profiles"] is None
    assert out["parity"]["observe"]["differences_by_field"] == dict(
        added_publication=1, detected=1, selected=1
    )


def test_receipt_identity_and_successes_are_checked_in_every_profile(tmp_path, runs):
    rows, _, _ = lab._reference(tmp_path)
    # Corrupt an otherwise authenticated in-memory join after verification.
    observation = rows["holdout"][1]["profiles"]["turn_off"]["subordinate"]
    observation["flags"].remove("published")
    with pytest.raises(Invalid, match="live_receipt"):
        lab.report(tmp_path, runs)
    observation["flags"].append("published")
    observation["correct"] = False
    with pytest.raises(Invalid, match="live_geometry"):
        lab.report(tmp_path, runs)
