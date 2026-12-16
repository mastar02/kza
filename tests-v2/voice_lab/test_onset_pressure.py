"""LP4 uses only tiny generated frames and synthetic LP1 event doubles here."""

from copy import deepcopy

import pytest

import late_pressure as sealed
import late_pressure_inputs as lp
import onset_pressure as ot
from experiment import Invalid
from late_pressure_test import F, N, event, signal


def sample(data=None):
    data = data or signal()
    row, pcm, ticks = data
    meta = ot.schedule(row, ticks)
    runs = []
    for index, slot in enumerate(lp.arms(row | {"slots": ot.physical(meta)})):
        run = event(data, slot, start=9 if index == 1 else 8)
        if slot["p"] is not None:
            run["timeline"]["no_speech"] = [slot["p"] + 32]
        runs.append(run)
    left = meta | {"runs": runs}
    right = deepcopy(left)
    right["runs"][1]["clips"][0]["cut"] = True
    return row, pcm, ticks, left, right


def test_anchor_alias_and_counters_are_not_independent_trials():
    args = sample()
    parts = ot.aggregate(*args)
    assert [s["run"] for s in args[3]["slots"]] == [1, 2, 3, 1, 2, 3]
    assert parts["waves"]["runs_per_arm"] == 5
    assert parts["waves"]["eligible_slots"] == 6
    assert parts["waves"]["aliases"] == 3
    assert parts["waves"]["pressure_any_new_mark_late"] == 1
    assert parts["control"]["n"] == 1
    assert parts["control"]["complete_b"] == 1
    assert parts["causal_31"]["new_mark"] == parts["annotated_31"]["new_mark"] == 1
    assert parts["causal_35"]["n"] == parts["causal_35"]["alias"] == 1
    assert parts["causal_35"]["new_mark"] == 0
    total = parts["pressure"]
    assert total["n"] == total["clips"] == total["owner_first"] == 3
    assert total["coverage_loss"] == total["new_mark"] == 1
    assert total["prefix_samples"] == F - 2
    assert total["new_mark_late"] == total["new_mark_causal_late"] == 1
    assert total["new_mark_whole_request"] == total["new_mark_disagree"] == 0
    assert total["unmarked_late_a"] == 1 and total["unmarked_late_b"] == 0
    assert total["complete_a"] == total["complete_b"] == 2
    assert parts["causal_31"]["quiet_strong32"] == 1
    assert parts["causal_35"]["strong32"] == 0
    assert total["quiet_strong_rejected32"] == 2
    assert total["quiet_strong_rejected32_new_mark"] == 1


def test_unequal_gaps_at_same_position_and_same_gap_at_distinct_positions():
    row, pcm, ticks = signal(first=12)
    # Move annotation one frame earlier. No change to the waveform.
    row["onset"] -= F
    args = sample((row, pcm, ticks))
    assert [s["run"] for s in args[3]["slots"]] == [1, 2, 3, 4, 1, 5]
    parts = ot.aggregate(*args)
    assert parts["pressure"]["n"] == 5
    assert parts["causal_32"]["new_mark"] == parts["annotated_31"]["new_mark"] == 1
    assert parts["causal_31"]["new_mark"] == 0
    assert parts["pressure"]["new_mark"] == 1
    assert parts["pressure"]["disagree"] == 4


def test_no_causal_does_not_erase_controls_or_waves_without_crossings():
    row, pcm, ticks = signal(first=None)
    ticks = [lp.Tick(0, t.score, t.rms) for t in ticks]
    row["natural"] = lp.served(ticks)
    meta = ot.schedule(row, ticks)
    assert meta["causal"] is None
    assert [s["why"] for s in meta["slots"]] == ["prefix"] * 3 + ["no_causal"] * 3
    runs = []
    for arm in lp.arms(row | {"slots": ot.physical(meta)}):
        p = arm["p"]
        trace = dict(
            detected=[] if p is None else [p],
            selected=[],
            published=0,
            dropped=0,
            no_speech=[] if p is None else [p + 32],
            yielded=[],
            incomplete=[],
            blocked=[],
            states="N" * len(ticks),
            voice=[0, 0, 0],
            denied=[0, 0],
            denied_voice=[0, 0],
        )
        runs.append(
            {k: arm[k] for k in ("gap", "p", "served")} | dict(timeline=trace, clips=[])
        )
    side = meta | {"runs": runs}
    parts = ot.aggregate(row, pcm, ticks, side, side)
    assert parts["no_causal_pressure"]["n"] == parts["no_crossing_pressure"]["n"] == 3
    assert parts["pressure"]["no_speech"] == 3
    assert parts["pressure"]["published"] == 0
    assert parts["causal_32"]["reason_no_causal"] == 1
    assert parts["causal_32"]["n"] == 0


def test_combined_threshold_and_prior_crossing_precedence():
    row, _, ticks = signal(first=9, onset=40, frames=54)
    ticks[N + 9] = lp.Tick(lp.bits(0.10), lp.bits(0.40), lp.native_score(0.003))
    ticks[N + 10] = lp.Tick(lp.bits(0.5) - 1, 0, lp.native_score(0.006))
    ticks[N + 11] = lp.Tick(lp.bits(0.5), 0, lp.cache.probability(lp.bits(0.006) - 1))
    ticks[N + 12] = lp.Tick(lp.bits(0.5), 0, lp.native_score(0.006))
    meta = ot.schedule(row, ticks)
    assert meta["causal"] == 12
    first, second = meta["slots"][:2]
    assert first["why"] == "prior_crossing"
    assert first["run"] is first["served"] is None
    assert second["why"] == "wav"
    assert second["run"] == 1


def test_anchor_past_annotation_is_not_relocated_and_tail_is_not_padded():
    row, _, ticks = signal(first=8, onset=8, frames=45)
    ticks = [lp.Tick(0, t.score, t.rms) for t in ticks]
    ticks[-1] = lp.Tick(lp.bits(1), 0, 0.01)
    s = ot.schedule(row, ticks)["slots"][3]
    assert s["why"] == "after_onset"
    assert s["strong31"] is True and s["strong32"] is None
    assert s["run"] is None and s["p"] == N + 44 - 31


def test_mark_on_whole_triggers_review_including_no_pulse():
    row, pcm, ticks, left, right = sample()
    for i in (0, -1):
        right["runs"][i]["clips"][0]["cut"] = True
    result = ot.Summary()
    result.add(row, pcm, ticks, left, right)
    row = row | dict(request=False, action=False)
    result.add(row, pcm, ticks, left, right)
    report = result.finish()
    assert report["review_whole_requests"] and not report["production_authorized"]
    assert report["groups"]["all"]["control"]["new_mark"] == 2
    assert report["groups"]["all"]["control"]["new_mark_whole_request"] == 1
    assert report["groups"]["actions"]["control"]["new_mark"] == 1
    assert report["banks"]["tune"]["named_controls"]["pressure"]["new_mark"] == 1
    assert report["voices"]["tune"]["0"]["waves"]["n"] == 2
    assert row["id"].encode() not in sealed.encode(report)


def test_second_clip_also_counts_without_rescuing_a_missing_first_onset():
    row, pcm, ticks, left, right = sample()
    ticks[N + 16] = lp.Tick(lp.bits(0.0), lp.bits(0.5), ticks[N + 16].rms)
    row["natural"] = lp.served(ticks)
    # Construct the pair with the new served identities, then attach two clips.
    row, pcm, ticks, left, right = sample((row, pcm, ticks))
    for side in (left, right):
        run = side["runs"][1]
        first = event((row, pcm, ticks), run, 9, 13)["clips"][0]
        second = event((row, pcm, ticks), run, 14, 19)["clips"][0]
        second.update(score=lp.bits(0.5), cut=side is right, ambiguous=True, solo=False)
        run["clips"] = [first, second]
        run["timeline"].update(
            detected=[run["p"], N + 10, N + 16], selected=[N + 12, N + 18], published=2
        )
    parts = ot.aggregate(row, pcm, ticks, left, right)["annotated_31"]
    assert parts["multiple"] == parts["owner_first"] == parts["owner_later"] == 1
    assert parts["ambiguous_clips"] == parts["new_mark_ambiguous"] == 1
    assert parts["new_mark_first"] == 0 and parts["new_mark_late"] == 1
    assert parts["complete_b"] == 0 and parts["coverage"] == 4 * F


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("slots.3.run", True, "schedule_mismatch"),
        ("slots.1.strong32", 1, "schedule_mismatch"),
        ("slots.4.prior_max_vad", 1, "schedule_mismatch"),
        ("causal", 9, "schedule_mismatch"),
        ("wav", "0" * 64, "schedule_mismatch"),
        ("runs.0.clips.0.cut", True, "control_or_order"),
        ("runs.2.served", "0" * 64, "wrong_arm"),
        ("runs.1.timeline.dropped", 1, "changed_trace"),
        ("runs.2.timeline.voice", [5, 0, 0], "guard_partition"),
        ("runs.2.clips.0.cut", 1, "bad_clip"),
        ("runs.1.clips.0.pcm", "f" * 64, "clip_not_unique"),
        ("runs.1.clips.0.solo", False, "changed_publication"),
        ("runs.1.clips.0.ambiguous", True, "changed_publication"),
    ],
)
def test_untrusted_evidence(field, value, code):
    args = sample()
    item = args[-1]
    *path, key = field.split(".")
    for name in path:
        item = item[int(name) if name.isdecimal() else name]
    item[key] = value
    with pytest.raises(Invalid, match=code):
        ot.aggregate(*args)


def test_cannot_remove_mark_or_move_control_geometry():
    row, pcm, ticks, left, right = sample()
    with pytest.raises(Invalid, match="changed_publication"):
        ot.check(row, pcm, ticks, right, left)
    right["runs"][2] = event((row, pcm, ticks), right["runs"][2], start=9)
    right["runs"][2]["timeline"] = left["runs"][2]["timeline"]
    with pytest.raises(Invalid, match="changed_publication"):
        ot.check(row, pcm, ticks, left, right)


def test_wrong_owner_or_overlap_even_when_both_arms_agree():
    args = sample()
    for side in args[-2:]:
        side["runs"][1]["clips"][0]["score"] = lp.bits(0.99)
    with pytest.raises(Invalid, match="wrong_owner"):
        ot.check(*args)
    for side in args[-2:]:
        side["runs"][1]["timeline"]["no_speech"] = [N + 10]
    with pytest.raises(Invalid, match="overlap"):
        ot.check(*args)


def test_identical_pulse_and_natural_score_use_claim_sequence():
    row, pcm, ticks = signal()
    ticks[N + 10] = lp.Tick(lp.bits(0.5), lp.bits(0.99), ticks[N + 10].rms)
    row["natural"] = lp.served(ticks)
    args = sample((row, pcm, ticks))
    for side in args[-2:]:
        for run in side["runs"]:
            run["clips"][0]["score"] = lp.bits(0.99)
    parts = ot.aggregate(*args)
    assert parts["pressure"]["owner_first"] == 3
    assert parts["pressure"]["owner_pulse"] == 0
    for side in args[-2:]:
        side["runs"][1]["timeline"]["dropped"] = 1
    assert ot.aggregate(*args)["pressure"]["owner_unknown"] == 1


def test_producers_have_same_harness_and_distinct_capture(monkeypatch):
    # The CLI requires both frozen commit objects. Unit tests also work in shallow clones.
    trees = dict(ot.ARMS.values())
    monkeypatch.setattr(sealed, "git", lambda op, rev: trees[rev.split(":")[0]])

    def show(command, **kwargs):
        rev = command[-1]
        return rev.encode() if rev.endswith("/runtime.rs") else b"same source with LF\n"

    monkeypatch.setattr(ot.subprocess, "check_output", show)
    a, b = (ot.header(k) for k in ot.ARMS)
    assert a["tree"] != b["tree"]
    assert a["compiled"]["tests/onset_pressure.rs"] == lp.sha(b"same source with LF\n")
    assert a["compiled"]["src/runtime.rs"] != b["compiled"]["src/runtime.rs"]
    assert (
        a["compiled"]["tests/onset_pressure.rs"]
        == b["compiled"]["tests/onset_pressure.rs"]
    )


@pytest.fixture
def miniature(monkeypatch, tmp_path):
    """Use the real CLI verifier with one synthetic case and a tiny local plan."""
    root = tmp_path.resolve()
    row, pcm, ticks, left, right = sample()
    plan = root / "plan.json"
    monkeypatch.setattr(lp, "SPLITS", {"tune": 1})
    monkeypatch.setattr(lp, "inputs", lambda root: iter([(row, pcm, ticks)]))
    monkeypatch.setattr(sealed, "identify", lambda: ("test", {}))
    monkeypatch.setattr(ot, "PLAN", sealed.save(plan, sealed.plan([row], {})))
    monkeypatch.setattr(ot, "header", lambda k: dict(arm=k, plan=ot.PLAN))
    args = [str(root), str(plan)]
    for arm, side in (("A", left), ("B", right)):
        source = root / (arm + ".jsonl")
        data = b"".join(
            map(sealed.encode, [ot.header(arm), side, dict(complete=1, plan=ot.PLAN)])
        )
        source.write_bytes(data)
        args.extend(["--" + arm.lower(), str(source), lp.sha(data)])
    report = root / "report.json"
    return args + ["--report", str(report)], report


def test_cli_compares_then_rechecks_bytes_and_refuses_to_clobber(miniature, capsys):
    args, path = miniature
    assert ot.main(args) == 0
    pin = sealed.parse(capsys.readouterr().out)["sha256"]
    data = sealed.pinned(path, pin)
    assert sealed.parse(data)["groups"]["all"]["pressure"]["n"] == 3
    assert path.stat().st_mode & 0o077 == 0
    assert ot.main(args) == 1
    assert ot.main([*args, "--verify", pin]) == 0
    assert ot.main([*args, "--verify", "0" * 64]) == 1
    path.write_bytes(data + b" ")
    assert ot.main([*args, "--verify", lp.sha(data + b" ")]) == 1


@pytest.mark.parametrize(
    "error", ["swapped", "pin", "missing_footer", "extra", "duplicate", "wrong_wave"]
)
def test_cli_incomplete_or_relabelled_observations_fail_without_report(
    miniature, error, capsys
):
    args, report = miniature
    path = report.parent / "B.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if error == "swapped":
        lines[0] = sealed.encode(ot.header("A"))
    elif error == "missing_footer":
        lines.pop()
    elif error == "extra":
        lines.append(lines[-1])
    elif error == "duplicate":
        lines[1] = b'{"id":"untrusted_input",' + lines[1][1:]
    elif error == "wrong_wave":
        lines[1] = sealed.encode(sealed.parse(lines[1]) | dict(id="untrusted_input"))
    raw = b"".join(lines)
    path.write_bytes(raw)
    args[7] = lp.sha(raw) if error != "pin" else "a" * 64
    assert ot.main(args) == 1
    assert not report.exists()
    out = capsys.readouterr()
    assert not out.out and "untrusted_input" not in out.err
