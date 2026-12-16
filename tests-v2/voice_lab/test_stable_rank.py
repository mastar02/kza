"""Offline, four-room synthetic fixtures for the sealed order comparator."""

from copy import deepcopy
import hashlib
from itertools import combinations_with_replacement, product
import json

import pytest

import stable_rank as rank
import stable_rank_compare as direct

ROOMS = rank.SLOTS
TRACE = {"first_frame": 9, "scores_sha256": "s"}
CACHE = {"h": TRACE | {"p12": {"combined": TRACE}}}


def trials(profile="tie", sample=27):
    return [
        dict(sample=sample, profile=profile, rotation=0, order=order)
        for order in ([0, 1, 2, 3], [3, 2, 1, 0])
    ]


def view(winner, ambiguous=True, lead=False):
    counts = {}
    for i, room in enumerate(ROOMS):
        won = int(i == winner)
        counts[room] = dict.fromkeys(rank.native.lab.COUNTERS, 0) | dict(
            detected=1, selected=won, published=won, yielded=1 - won
        )
    events = []
    if winner is not None:
        bits = [0] * 4
        if lead:
            bits[winner] = 0x40000000
        clip = dict(
            start=3,
            limit=7,
            present=[True] * 4,
            peaks=[[3, v] if v else None for v in bits],
            series=[dict(usable=True, strength=[v] * 4) for v in bits],
        )
        events.append(
            dict(
                room=ROOMS[winner],
                solo=False,
                ambiguous=ambiguous,
                recovered=False,
                witness=clip,
            )
        )
    return dict(
        counts=counts,
        publications=events,
        scores_sha256=["s"] * 4,
        signals={room: {"frames": 12} for room in ROOMS},
    )


def rows(first, second):
    return [
        dict(
            index=i,
            observed=dict(pcm=["h"] * 4, arms={a: deepcopy(v) for a in rank.ARMS}),
        )
        for i, v in enumerate((first, second))
    ]


def compare(grid, old, new):
    return rank.paired_results(grid, iter(old), iter(new), CACHE)


def test_equal_pcm_can_choose_one_ambiguous_recording_without_gaining_clarity():
    result = compare(trials(), rows(view(2), view(3)), rows(view(0), view(0)))
    assert result["state"] == "complete"
    for arm in rank.ARMS:
        a = result["arms"][arm]
        assert a["changed_rows"] == {"equal_audio": [0, 1]}
        for phase in ("before", "after"):
            key = f"order_mismatches_{phase}"
            assert a["baseline"]["totals"][key] == 1
            assert a["candidate"]["totals"][key] == 0
            assert a["candidate"]["totals"][f"{phase}/single_ambiguous"] == 2


@pytest.mark.parametrize("profile", rank.LEVELS)
def test_only_the_exact_opposite_ambiguous_capture_may_return(profile):
    old = rows(view(0), view(0))
    old[1]["observed"]["arms"]["primary"] = view(None)
    result = compare(trials(profile), old, rows(view(0), view(0)))
    assert result["state"] == "complete"
    a = result["arms"]["primary"]
    assert a["changed_rows"] == {"retained_ambiguous": [1]}
    assert a["baseline"]["totals"]["after/missing"] == 1
    assert a["candidate"]["totals"]["after/correct_ambiguous"] == 2


def test_disconnection_changes_only_the_confidence_before_external_veto():
    old = rows(view(1), view(1))
    old[0]["observed"]["arms"]["all_p12"] = view(1, False)
    result = compare(trials("disconnected", 20), old, rows(view(1), view(1)))
    assert result["state"] == "complete"
    a = result["arms"]["all_p12"]
    assert a["changed_rows"] == {"loss_veto": [0]}
    assert a["baseline"]["totals"]["before/correct_clear"] == 1
    assert a["baseline"]["totals"]["after/correct_vetoed"] == 1
    assert a["candidate"]["totals"]["after/correct_ambiguous"] == 2


def test_wrong_clear_and_quiet_activation_block_even_in_stable_order():
    result = compare(
        trials("gain_1111"),
        rows(view(0), view(0)),
        rows(view(2, False, True), view(2, False, True)),
    )
    for phase in ("before", "after"):
        key = "new_wrong_clear_" + phase
        assert result["arms"]["primary"]["deltas"][key] == 2
        assert f"primary/{key}" in result["blockers"]
    quiet = compare(
        trials("quiet"), rows(view(None), view(None)), rows(view(0), view(0))
    )
    assert "primary/unexpected" in quiet["blockers"]


@pytest.mark.parametrize(
    "profile,n,arm",
    [
        ("gain_1111", 26, "primary"),
        ("gain_0121", 27, "primary"),
        ("gain_1102", 27, "desk_p12"),
        ("disconnected", 21, "all_p12"),
        ("disconnected", 20, "primary"),
    ],
)
def test_out_of_scope_changes_are_blocked(profile, n, arm):
    old = (
        rows(view(1), view(1)) if profile == "disconnected" else rows(view(0), view(0))
    )
    new = deepcopy(old)
    old[1]["observed"]["arms"][arm] = (
        view(1, False) if profile == "disconnected" else view(None)
    )
    result = compare(trials(profile, n), old, new)
    assert f"{arm}/unexpected" in result["blockers"]


def test_swapped_room_cannot_hide_different_clip_start_counters_or_latched_voice():
    old, new = view(1), view(0)
    times = dict.fromkeys(ROOMS, 9)
    assert rank.tie_only(old, new, times)
    assert not rank.tie_only(old, new, times | {ROOMS[1]: 10})
    assert not rank.tie_only(old, view(0, lead=True), times)
    new["counts"][ROOMS[0]]["yielded"] = 1
    assert not rank.tie_only(old, new, times)
    assert (
        rank.classify_change(
            trials()[0], "primary", old, view(2), view(0), list("abca"), times
        )
        == "unexpected"
    )


def test_duplicates_losses_and_residual_dependency_are_rejected():
    old = rows(view(1), view(0))
    duplicate = view(1)
    duplicate["publications"] *= 2
    duplicate["counts"][ROOMS[1]]["published"] = 2
    # Distinct objects just like two events read from JSON.
    extra = json.loads(json.dumps(duplicate))
    result = compare(trials(), old, rows(extra, view(None)))
    assert {"primary/lost", "primary/duplicate"} <= set(result["blockers"])
    stable = rows(view(1), view(0))
    result = compare(trials(), deepcopy(stable), stable)
    assert "primary/order_mismatches_after" in result["blockers"]


@pytest.mark.parametrize(
    "field,issue",
    [
        ("signals", "changed_evidence"),
        ("scores_sha256", "changed_evidence"),
        ("pcm", "different_pcm"),
        ("index", "wrong_row"),
        ("counts", "publication_mismatch"),
    ],
)
def test_corrupt_evidence_is_not_counted_as_an_experiment(field, issue):
    new = rows(view(1), view(0))
    raw = new[1]["observed"]
    arm = raw["arms"]["primary"]
    if field == "index":
        new[1][field] = False
    elif field == "pcm":
        raw[field][0] = "other"
    elif field == "counts":
        arm[field][ROOMS[0]]["published"] = 2
    else:
        arm[field] = {}
    with pytest.raises(rank.exp.Invalid, match=issue):
        compare(trials(), rows(view(1), view(0)), new)


def test_missing_or_surplus_rows_and_wrong_pairing_are_invalid():
    old = rows(view(1), view(0))
    with pytest.raises(StopIteration):
        compare(trials(), deepcopy(old), old[:1])
    with pytest.raises(rank.exp.Invalid, match="extra_rows"):
        compare(trials(), deepcopy(old), old + [None])
    with pytest.raises(rank.exp.Invalid, match="unpaired_order"):
        compare(trials()[:1] * 2, [], [])


def test_metadata_pins_all_native_decision_files(monkeypatch):
    monkeypatch.setattr(rank.exp, "source", lambda: {"runners": {}})
    # A future release may change the measured files. Exercise the gate on
    # fixtures, independent of the availability of the historical checkout.
    paths = (
        "src/arbiter.rs",
        "src/arbiter/synthetic_rank.rs",
        "src/arbiter/tests/stable_rank.rs",
        "src/runtime.rs",
        "tests/array_lab.rs",
        "tests/array_lab/measured.rs",
        "tests/array_lab/measured/rank.rs",
        "tests/array_lab/measured/witness.rs",
    )
    pins = {"crates/nexa-audiod/" + name: "x" for name in paths}
    digest = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
    monkeypatch.setattr(rank, "NATIVE_SHA256", digest)
    monkeypatch.setattr(rank.exp, "digest", lambda _: "x")
    assert pins.items() <= rank.sources()["runners"].items()
    monkeypatch.setattr(rank, "NATIVE_SHA256", "0" * 64)
    with pytest.raises(rank.exp.Invalid, match="changed_native_recipe"):
        rank.sources()


def test_unsealed_receipt_and_duplicate_fields_do_not_create_a_report(tmp_path):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "run.json").write_text("{}")
    data = tmp_path / "record.jsonl"
    data.write_text('{"index": 4, "index": 4}\n')
    output = tmp_path / "audit"
    assert (
        rank.main(
            [
                "--producer",
                rank.PRODUCER,
                str(baseline),
                str(data),
                rank.exp.digest(data),
                str(output),
            ]
        )
        == 2
    )
    assert not output.exists()
    with pytest.raises(rank.exp.Invalid, match="duplicate_json_field"):
        list(rank.native.records(data))


def test_the_first_producer_is_invalid_for_the_second_recipe(tmp_path, capsys):
    out = tmp_path / "audit"
    first = "5bc1d508d1ba441390f530f6b74f97384232dbcc"
    assert rank.main(["--producer", first, "a", "b", "c", str(out)]) == 2
    assert capsys.readouterr().err.strip() == "wrong_native_producer"
    assert not out.exists()


def comparison_input(base, version, raw):
    path = base / f"candidate_{version}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in raw))
    producer, files, reader = direct.RECIPES[version - 1]
    archive = base / f"audit_{version}"
    archive.mkdir()
    record = {
        "schema": f"nexa-synthetic-stable-rank-v{version}",
        "expected_producer_git": producer,
        "expected_native_sources_sha256": files,
        "source": {
            "dirty": False,
            "git": str(version) * 40,
            "runners": {"tests-v2/voice_lab/stable_rank.py": reader},
        },
        "inputs": direct.PINS,
        "baseline_sha256": rank.REFERENCE,
        "trials_per_arm": len(raw),
        "synthetic_recordings": 30,
        "synthetic_only": True,
        "production_authorized_by_report": False,
        "rollout_eligible": False,
        "state": "complete",
        "blockers": [],
        "arms": {
            a: {k: {"totals": {"n": len(raw)}} for k in rank.OPERATIONS}
            for a in rank.ARMS
        },
        "candidate_sha256": rank.exp.digest(path),
    }
    receipt = archive / "run.json"
    receipt.write_text(json.dumps(record))
    return str(archive), rank.exp.digest(receipt), str(path)


def test_policy_comparison_binds_distinct_readers_even_for_identical_rows(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(rank.exp, "source", lambda: {"runners": {}})
    monkeypatch.setattr(direct, "N", 2)
    raw = rows(view(1), view(1))
    one = comparison_input(tmp_path, 1, raw)
    two = comparison_input(tmp_path, 2, raw)
    output = tmp_path / "report"
    assert direct.main([*two, *one, str(output)]) == 2
    assert direct.main([*one, *two[:2], one[2], str(output)]) == 2
    assert not output.exists()
    assert direct.main([*one, *two, str(output)]) == 0
    result = json.loads((output / "run.json").read_text())
    assert result["checked_elections"] == 6
    assert result["state"] == "equal_on_matrix"
    assert not result["rollout_eligible"]
    assert direct.main([*one, *two, str(output)]) == 2


def test_identical_summary_cannot_hide_changed_witness_or_counter(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(rank.exp, "source", lambda: {"runners": {}})
    monkeypatch.setattr(direct, "N", 2)
    raw = rows(view(1), view(1))
    one = comparison_input(tmp_path, 1, raw)
    raw[1]["observed"]["arms"]["primary"]["counts"][ROOMS[2]]["detected"] += 1
    raw[0]["observed"]["arms"]["desk_p12"]["publications"][0]["witness"]["start"] += 1
    two = comparison_input(tmp_path, 2, raw)
    output = tmp_path / "report"
    assert direct.main([*one, *two, str(output)]) == 3
    data = json.loads((output / "run.json").read_text())
    changes = data["arms_changed"]
    assert changes["primary"] == [{"row": 1, "fields": ["counts"]}]
    assert changes["desk_p12"] == [{"row": 0, "fields": ["publications"]}]
    assert changes["all_p12"] == []


def test_comparison_invalid_for_truncated_rows_or_a_change_in_inputs():
    a = rows(view(1), view(1))
    b = deepcopy(a)
    with pytest.raises(rank.exp.Invalid, match="incomplete_comparison"):
        direct.compare(a, b, 3)
    b[1]["observed"]["arms"]["desk_p12"]["scores_sha256"][0] = "j"
    with pytest.raises(rank.exp.Invalid, match="different_input"):
        direct.compare(a, b, 2)


def test_three_claim_model_has_no_cycle_in_the_final_tiebreak():
    """Model only. The native test separately exercises real begin and finish."""

    def cycle(starts, slots, voice, enabled):
        # IDs are in increasing registration order. A -1 start predates any
        # simulated barrier. Earlier fields (win, level and score) are equal.
        decisions = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            simultaneous = starts[a] >= 0 and starts[a] == starts[b]
            voiced = voice[a] > 0 and voice[a] == voice[b]
            if enabled and simultaneous and voiced and slots[a] != slots[b]:
                decisions.append(slots[a] < slots[b])
            else:
                decisions.append(a < b)
        return all(decisions) or not any(decisions)

    # A fabricated, peak-only comparison with unequal sustained strengths
    # would cycle if slot priority were applied in that branch.
    case = ((0, 0, 0), (1, 2, 0), (2, 1, 2))
    assert cycle(*case, True)
    assert not cycle(*case, False)
    checked = 0
    for starts in combinations_with_replacement((-1, 0, 1, 2), 3):
        for slots in product(range(4), repeat=3):
            for identical in (True, False):
                for sustained in (True, False):
                    # Tied sustained levels imply equal voices. When levels
                    # mean peaks, the sustained voices can differ freely.
                    voices = (
                        ((v, v, v) for v in range(3))
                        if sustained
                        else product(range(3), repeat=3)
                    )
                    for voice in voices:
                        assert not cycle(starts, slots, voice, identical and sustained)
                        checked += 1
    assert checked == 76_800
