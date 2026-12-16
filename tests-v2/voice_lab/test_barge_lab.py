"""Synthetic contract tests. No model access, speaker, sockets or Rust process."""

import json
import tempfile
from copy import deepcopy
from pathlib import Path

import barge_lab as lab
import corpus
import experiment as exp
import pytest


def cases():
    data = {}
    for voice in range(3):
        for phrase, (text, label) in enumerate(corpus.phrases("tune")):
            for distance in range(2):
                key = f"tune-{voice}-{phrase:03}-{distance}"
                data[key] = {
                    "id": key,
                    "split": "tune",
                    "sha256": "a" * 64,
                    "request": label != "none",
                    "named": text.startswith("Nexa, "),
                    "onset": 30 * lab.FRAME + 320 * distance,
                    "end": 50 * lab.FRAME,
                    "samples": 116 * lab.FRAME,
                }
    return data


@pytest.mark.parametrize("room", ["pair", "diffuse", "moving"])
def test_local_off_changes_only_the_request(room):
    options = dict(contrast=True, named_playback=True, acoustics=room)
    original = lab.make_plan(cases(), False, **options)
    local = lab.make_plan(cases(), False, local_off=True, **options)
    assert local["trials"] == original["trials"]
    assert len(local["trials"]) == 264
    sources = {t["source"] for t in local["trials"]}
    assert {local["samples"][i]["id"] for i in sources} == {
        f"tune-{voice}-001-{j}" for voice in range(3) for j in range(2)
    }
    for i, sample in enumerate(local["samples"]):
        if i not in sources:
            assert sample == original["samples"][i]
    with pytest.raises(exp.Invalid, match="conflicting_grid"):
        lab.make_plan(cases(), True, local_off=True)


def native(plan):
    for i, t in enumerate(plan["trials"]):
        sample = plan["samples"][t["source"]]
        span = sample["end"] - sample["onset"]
        coverage = {
            "samples": span,
            "retained": span,
            "leading_lost": 0,
            "prefix_kept": 4 * lab.FRAME,
            "speech": span - 1000,
            "speech_kept": span - 1000,
            "unmatched_chunks": 0,
            "masked": 0,
            "masked_prefix": 0,
        }
        yes = t["user"]
        stop = yes and t.get("mode") != "reference"
        yield {
            "index": i,
            "observed": {
                "stop_sample": 33 * lab.FRAME if stop else None,
                "burst_us": 27_100 if stop else None,
                "onnx_us": 2_600 if stop else None,
                "threshold_frames": int(yes),
                "masked_frames": 0,
                "guard_blocked": 0,
                "incomplete": 0,
                "detected": int(yes),
                "published": int(yes),
                "dropped": 0,
                "no_speech": 0,
                "blocked": 0,
                "leading_speech_cut": False,
                "coverage": coverage if yes else None,
            },
        }


def native_cancel(plan, *, echo_filter="sparse", motion=False):
    for t, row in zip(plan["trials"], native(plan), strict=True):
        sample = plan["samples"][t["source"]]
        live = deepcopy(row["observed"])
        live["cancel"] = {
            "same_input": True,
            "modified_frames": 0,
            "active_ns": [200000, 400000] if t.get("mode") != "reference" else [],
            "total_ns": 620000,
            "processed": deepcopy(live["coverage"]),
            "deviation": {
                "samples": sample["end"] - sample["onset"]
                if t["user"]
                else sample["samples"],
                "input_error": 1.0 if t["gain"] else 0.0,
                "output_error": 1.0 if t["gain"] else 0.0,
            },
        }
        if motion:
            live["cancel"]["motion"] = dict(
                matched_samples=sample["samples"],
                rejected=0,
                proposed=0,
                checked=0,
                warnings=0,
                first_check=None,
                first_warning=None,
                observer_ns=0,
            )
        if echo_filter != "sparse":
            row["echo_filter"] = lab.FILTERS[echo_filter]
        yield {**row, "candidate": live, "shadow": None}


@pytest.mark.parametrize(
    "name, label, other",
    [
        ("robust", "causal_multipath_v2", "guarded"),
        ("guarded", "causal_guarded_multipath_v3", "robust"),
        ("predictive", "causal_predictive_multipath_v4", "guarded"),
    ],
)
def test_filter_identity_changes_neither_grid_nor_scoring(name, label, other):
    plan = lab.make_plan(cases(), False, contrast=True, named_playback=True)
    original = deepcopy(plan)
    first = lab.score_cancellation(plan, native_cancel(plan))
    rows = list(native_cancel(plan, echo_filter=name))
    second = lab.score_cancellation(plan, rows, echo_filter=name)
    assert first["cancel_echo"].pop("filter") == "causal_sparse_two_path_v1"
    assert second["cancel_echo"].pop("filter") == label
    assert first == second
    assert original == plan
    with pytest.raises(exp.Invalid, match="invalid_comparison"):
        lab.score_cancellation(plan, rows)
    with pytest.raises(exp.Invalid, match="unknown_echo_filter"):
        lab.score_cancellation(plan, rows, echo_filter="other")
    rows[-1]["echo_filter"] = lab.FILTERS[other]
    with pytest.raises(exp.Invalid, match="invalid_comparison"):
        lab.score_cancellation(plan, rows, echo_filter=name)
    del rows[-1]["echo_filter"]
    with pytest.raises(exp.Invalid, match="invalid_comparison"):
        lab.score_cancellation(plan, rows, echo_filter=name)


def test_filter_choice_requires_cancellation(capsys):
    for choice in lab.FILTERS:
        args = ["bank", "models", "report", "--ort", "ort", "--echo-filter", choice]
        assert lab.main(args) == 2
        assert "echo_filter_requires_cancel_echo" in capsys.readouterr().err


def test_cancel_compares_on_the_same_grid_and_never_credits_filtered_audio_as_original():
    plan = lab.make_plan(cases(), False, contrast=True, named_playback=True)
    rows = list(native_cancel(plan))
    live = rows[2]["candidate"]
    info = live["cancel"]
    info["modified_frames"] = 1
    info["deviation"]["output_error"] = 0.25
    live["coverage"].update(
        retained=0,
        speech_kept=0,
        prefix_kept=0,
        leading_lost=live["coverage"]["samples"],
    )
    i = next(
        i
        for i, t in enumerate(plan["trials"])
        if t.get("mode") == "mention" and t["gain"] == 700
    )
    rows[i]["shadow"] = deepcopy(rows[i]["candidate"])
    rows[i]["candidate"]["cancel"]["same_input"] = False
    rows[i]["candidate"].update(
        stop_sample=32 * lab.FRAME,
        burst_us=1234,
        onnx_us=789,
        published=1,
        detected=1,
        threshold_frames=2,
    )
    data = lab.score_cancellation(plan, rows)
    assert data["groups"] == lab.score(plan, native(plan))["groups"]
    result = data["cancel_echo"]
    assert result["trials"] == 264 and result["shadow_replays"] == 1
    assert result["cost"]["active_frame_ms"] == {
        "n": 480,
        "p50": 0.2,
        "p95": 0.4,
        "p99": 0.4,
    }
    closed = result["closed_loop"]
    fixed = result["same_input"]
    assert closed["paired"]["mention"]["all"]["false_stop"]["gained"] == 1
    assert fixed["paired"]["mention"]["all"]["false_publication"]["gained"] == 0
    assert closed["paired"]["control"]["all"]["false_stop"]["gained"] == 0
    assert closed["paired"]["user"]["all"]["processed_interval_delivered"]["pct"] == 100
    assert closed["groups"]["all"]["interval_retained"]["pct"] < 100
    assert (
        fixed["paired"]["user"]["all"]["output_error_rms"]
        < fixed["paired"]["user"]["all"]["input_error_rms"]
    )
    assert fixed["paired"]["user"]["all"]["trials"] == 60
    assert fixed["contrast"]["no_playback"]["user"]["trials"] == 12


@pytest.mark.parametrize(
    "bad",
    ["missing", "shadow", "mismatch", "identity", "oracle", "cost", "untrusted", "vad"],
)
def test_cancel_rejects_mismatched_inputs_cost_and_inflated_coverage(bad):
    plan = lab.make_plan(cases(), False)
    rows = list(native_cancel(plan))
    r = rows[2]
    info = r["candidate"]["cancel"]
    if bad == "missing":
        info["same_input"] = False
    if bad == "shadow":
        r["shadow"] = deepcopy(r["candidate"])
    if bad == "mismatch":
        info["same_input"] = False
        r["shadow"] = deepcopy(r["candidate"])
    if bad == "identity":
        info["modified_frames"] = 1
        info["processed"]["speech_kept"] -= 1
    if bad == "oracle":
        info["deviation"]["output_error"] = float("nan")
    if bad == "cost":
        info["total_ns"] = 100
    if bad == "untrusted":
        info["raw"] = []
    if bad == "vad":
        for c in [r["candidate"]["coverage"], info["processed"]]:
            c["speech"] += 1
    with pytest.raises(exp.Invalid):
        lab.score_cancellation(plan, rows)


@pytest.mark.parametrize("profile", ["moving", "diffuse"])
def test_stress_grid_changes_only_the_echo_path(profile):
    args = dict(full=False, contrast=True, named_playback=True)
    base = lab.make_plan(cases(), **args)
    stress = lab.make_plan(cases(), **args, acoustics=profile)
    assert len(stress["trials"]) == 264
    for trial in stress["trials"]:
        assert trial.pop("acoustics") == profile
    assert stress == base
    with pytest.raises(exp.Invalid, match="unknown_acoustics"):
        lab.make_plan(cases(), **args, acoustics="other")


def test_paired_grid_uses_other_voices_and_no_call_replies():
    plan = lab.make_plan(cases(), False)
    assert len(plan["trials"]) == 120
    assert len(lab.make_plan(cases(), True)["trials"]) == 2040
    assert lab.make_plan(dict(reversed(cases().items())), False) == plan
    for yes, no in zip(plan["trials"][::2], plan["trials"][1::2], strict=True):
        assert yes["user"] and no == {**yes, "user": False}
        a = plan["samples"][yes["source"]]["id"]
        b = plan["samples"][yes["reply"]]["id"]
        assert a[5] != b[5] and b.endswith("-049-0")
    assert set(lab.MIXES) == {(0, 0), (200, 80), (200, 200), (700, 80), (700, 200)}


def test_contrast_preserves_the_original_grid_and_pairs_no_playback_by_wav_and_lead():
    frozen = cases()
    base = lab.make_plan(frozen, False)
    both = lab.make_plan(frozen, False, contrast=True, named_playback=True)
    assert both["trials"][:120] == base["trials"]
    assert both["samples"][: len(base["samples"])] == base["samples"]
    assert len(both["trials"]) == 120 + 24 + 120
    full = lab.make_plan(cases(), True, contrast=True, named_playback=True)
    assert len(full["trials"]) == 2040 + 408 + 2040
    refs = [t for t in both["trials"] if t.get("mode") == "reference"]
    assert refs == [{**t, "mode": "reference"} for t in base["trials"] if not t["gain"]]
    for t in both["trials"]:
        if t.get("mode") in ("mention", "invocation"):
            reply = both["samples"][t["reply"]]["id"]
            assert not t["user"] and not frozen[reply]["request"]
            assert reply[5] != both["samples"][t["source"]]["id"][5]
            assert reply.endswith("-055-0" if t["mode"] == "mention" else "-056-0")
    observed = lab.score(both, list(native(both)))
    assert observed["groups"] == lab.score(base, native(base))["groups"]
    assert observed["contrast"]["no_playback"]["inputs"] == 6
    assert observed["contrast"]["no_playback"]["user"]["trials"] == 12
    assert observed["named_playback"]["mention"]["g700_d80"]["trials"] == 12


def test_unpaired_counts_cannot_hide_crossed_losses_or_detector_failures():
    plan = lab.make_plan(cases(), False, contrast=True)
    rows = list(native(plan))

    def miss(i, *, threshold=0, detected=0):
        r = rows[i]["observed"]
        r.update(published=0, threshold_frames=threshold, detected=detected)
        c = r["coverage"]
        c.update(retained=0, leading_lost=c["samples"], speech_kept=0, prefix_kept=0)
        return r

    # First two paired windows have opposite outcomes at each step. Counts
    # alone misleadingly show no difference in the published_once total.
    miss(120)
    miss(10, threshold=1)["blocked"] = 1
    echo = miss(2)
    echo["masked_frames"] = 1
    echo["coverage"].update(masked=lab.FRAME, masked_prefix=lab.FRAME)
    miss(4, threshold=1, detected=1)["no_speech"] = 1
    result = lab.score(plan, rows)
    c = result["contrast"]
    assert c["playback_vs_no_playback"]["published_once"] == {
        "both": 10,
        "lost": 1,
        "gained": 1,
        "neither": 0,
    }
    assert c["echo_vs_playback"]["g200_d80"]["published_once"] == {
        "both": 10,
        "lost": 1,
        "gained": 1,
        "neither": 0,
    }
    assert c["paths"]["g200_d80"]["published_once"]["010"] == 1
    assert c["paths"]["g200_d80"]["published_once"]["101"] == 1
    assert c["no_playback"]["repeat_disagreements"]["detected"] == 1
    assert c["no_playback"]["user"]["unpublished_stages"]["no_threshold"] == 1
    dry = result["groups"]["g0_d0"]["user"]
    assert dry["unpublished_stages"]["not_admitted"] == 1
    assert result["groups"]["g200_d80"]["prefix_320ms_masked"]["hits"] == lab.FRAME
    failed = result["groups"]["g200_d200"]["user"]["unpublished_stages"]
    assert failed["after_detection"] == 1


def test_named_negatives_never_enter_positive_or_original_control_totals():
    plan = lab.make_plan(cases(), False, named_playback=True)
    rows = list(native(plan))
    i = next(
        i
        for i, t in enumerate(plan["trials"])
        if t.get("mode") == "invocation" and t["gain"] == 700 and t["delay_ms"] == 200
    )
    rows[i]["observed"].update(
        stop_sample=31 * lab.FRAME,
        burst_us=5100,
        onnx_us=1100,
        threshold_frames=3,
        detected=2,
        published=2,
    )
    data = lab.score(plan, rows)
    assert "contrast" not in data
    assert data["groups"]["all"]["control_interruptions"]["hits"] == 0
    assert data["groups"]["all"]["control_publications"] == 0
    assert data["named_playback"]["mention"]["all"]["false_detections"]["hits"] == 0
    f = data["named_playback"]["invocation"]["g700_d200"]
    assert f["false_detections"] == f["false_stops"] == f["false_publications"]
    assert f["false_stops"] == lab.rate(1, 12)
    assert f["published"] == f["detected"] == 2
    assert f["duplicate_trials"] == 1


@pytest.mark.parametrize(
    "bad", ["stop", "mask", "fake_reference", "named_user", "masked_retained"]
)
def test_reject_cross_contamination_between_control_and_user_paths(bad):
    plan = lab.make_plan(cases(), False, contrast=True, named_playback=True)
    rows = list(native(plan))
    ref = next(i for i, t in enumerate(plan["trials"]) if t.get("mode") == "reference")
    named = next(i for i, t in enumerate(plan["trials"]) if t.get("mode") == "mention")
    if bad == "stop":
        rows[ref]["observed"].update(stop_sample=31 * lab.FRAME, burst_us=10, onnx_us=1)
    if bad == "mask":
        rows[ref]["observed"]["masked_frames"] = 1
    if bad == "fake_reference":
        plan["trials"][ref]["gain"] = 200
    if bad == "named_user":
        plan["trials"][named]["user"] = True
    if bad == "masked_retained":
        rows[0]["observed"]["coverage"].update(masked=1280, masked_prefix=1280)
    with pytest.raises(exp.Invalid):
        lab.score(plan, rows)


def test_timing_preserves_phase_and_separates_early_late_missed_and_control_stops():
    plan = lab.make_plan(cases(), False)
    rows = list(native(plan))
    summary = lab.score(plan, rows)["groups"]
    assert summary["near"]["audio_ms"]["p50"] == 240
    assert summary["far"]["audio_ms"]["p50"] == 220
    assert summary["all"]["burst_to_receipt_ms"]["p95"] == 27.1
    assert summary["all"]["onnx_ms"]["p99"] == 2.6
    rows[2]["observed"].update(stop_sample=29 * lab.FRAME, burst_us=None, onnx_us=None)
    rows[3]["observed"].update(stop_sample=32 * lab.FRAME, burst_us=5000, onnx_us=1250)
    rows[4]["observed"].update(stop_sample=53 * lab.FRAME)
    rows[6]["observed"].update(stop_sample=None, burst_us=None, onnx_us=None)
    data = lab.score(plan, rows)
    total = data["groups"]["all"]
    assert total["stop"] == {"early": 1, "late": 1, "missed": 1, "during": 57}
    assert total["audio_ms"]["n"] == 58
    assert total["control_interruptions"]["hits"] == 1
    assert total["during_with_single_publication_and_clean_control"]["hits"] == 57
    assert data["vs_no_echo"]["g200_d80"]["new_control_interruptions"] == 1


def test_lost_audio_keeps_its_denominator_and_repeats_never_boost_retention():
    plan = lab.make_plan(cases(), False)
    rows = list(native(plan))
    missing = rows[2]["observed"]
    missing["published"] = 0
    c = missing["coverage"]
    c.update(retained=0, leading_lost=c["samples"], speech_kept=0, prefix_kept=0)
    rows[4]["observed"].update(published=3, detected=3, threshold_frames=3)
    rows[5]["observed"].update(published=2, detected=2, threshold_frames=2)
    report = lab.score(plan, rows)
    total = report["groups"]["all"]
    assert total["user"]["unpublished"] == 1
    assert (
        total["user"]["duplicate_trials"] == 1
        and total["user"]["excess_publications"] == 2
    )
    assert (
        total["control"]["duplicate_trials"] == 1 and total["control_publications"] == 2
    )
    assert total["prefix_320ms_retained"]["pct"] == 98.33
    assert total["speech_retained"]["pct"] < 100
    assert total["leading_lost_ms"]["p99"] == 1600
    assert report["vs_no_echo"]["g200_d80"]["lost_publications"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "short",
        "repeat",
        "early_cost",
        "bad_stop",
        "unknown",
        "bad_voice",
        "altered_vad",
        "negative",
        "overclaimed_activation",
        "unregistered_publication",
    ],
)
def test_malformed_results_never_reach_the_summary(change):
    plan = lab.make_plan(cases(), False)
    rows = list(native(plan))
    r = rows[2]["observed"]
    if change == "short":
        rows.pop()
    if change == "repeat":
        rows[3] = rows[2]
    if change == "early_cost":
        r["stop_sample"] = 29 * lab.FRAME
    if change == "bad_stop":
        r["stop_sample"] += 1
    if change == "unknown":
        r["unregistered"] = []
    if change == "bad_voice":
        r["coverage"]["speech_kept"] += 1
    if change == "altered_vad":
        r["coverage"]["speech"] += 1
    if change == "negative":
        rows[1]["observed"]["coverage"] = r["coverage"]
    if change == "overclaimed_activation":
        r["blocked"] = 1
    if change == "unregistered_publication":
        r["detected"] = 0
    with pytest.raises((exp.Invalid, ValueError)):
        lab.score(plan, rows)


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--local-off", "--contrast", "--named-playback"],
        ["--contrast", "--named-playback"],
        ["--contrast", "--named-playback", "--cancel-echo"],
        [
            "--contrast",
            "--named-playback",
            "--cancel-echo",
            "--motion",
            "--echo-filter",
            "predictive",
        ],
        *[
            ["--contrast", "--named-playback", "--cancel-echo", "--echo-filter", key]
            for key in lab.FILTERS
        ],
    ],
)
def test_cli_records_model_identity_and_rejects_a_change_during_measurement(
    monkeypatch,
    options,
):
    monkeypatch.setenv("NEXA_BARGE_MOTION", "inherited-must-not-reach-runner")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        bank = root / "bank"
        bank.mkdir()
        for name in [
            "ort.so",
            "vad/silero_vad.onnx",
            "wakeword/nexa.onnx",
            "wakeword/melspectrogram.onnx",
            "wakeword/embedding_model.onnx",
        ]:
            f = root / name
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(b"synthetic")
        monkeypatch.setattr(exp, "source", lambda: {"git": "a" * 40})
        monkeypatch.setattr(
            exp,
            "validate_bank",
            lambda _: (cases(), {"split": "tune", "manifest_sha256": "c" * 64}),
        )
        changed = False
        name = options[-1] if "--echo-filter" in options else "sparse"

        def invoke(cmd, env):
            assert "--ignored" in cmd and "--offline" in cmd and "hardware" in cmd
            assert env["ORT_DYLIB_PATH"] == str(root / "ort.so")
            assert env["NEXA_BARGE_THRESHOLD"] == "0.37"
            cancel = "--cancel-echo" in options
            assert env["NEXA_BARGE_CANCEL"] == str(int(cancel))
            assert env["NEXA_BARGE_FILTER"] == name
            motion = "--motion" in options
            assert env.get("NEXA_BARGE_MOTION") == ("1" if motion else None)
            plan = json.loads(Path(env["NEXA_BARGE_PLAN"]).read_text())
            with Path(env["NEXA_BARGE_RESULTS"]).open("x") as handle:
                result = (
                    native_cancel(plan, echo_filter=name, motion=motion)
                    if cancel
                    else native(plan)
                )
                handle.writelines(json.dumps(row) + "\n" for row in result)
            if changed:
                (root / "vad/silero_vad.onnx").write_bytes(b"changed")
            return 0

        monkeypatch.setattr(exp, "invoke", invoke)
        out = root / "ok.json"
        extra = ["--ort", str(root / "ort.so"), "--threshold", "0.37", *options]
        assert lab.main([str(bank), str(root), str(out), *extra]) == 0
        raw = out.read_text()
        report = json.loads(raw)
        assert report["assets"]["wake"]["files"] == 3
        assert not report["production_authorized_by_report"]
        assert report["groups"]["all"]["user"]["trials"] == 60
        assert report.get("local_off", False) == ("--local-off" in options)
        if "--local-off" in options:
            assert report["plan"] == lab.make_plan(
                cases(), False, contrast=True, named_playback=True, local_off=True
            )
        if "--cancel-echo" in options:
            assert report["schema"] == "nexa-synthetic-barge-v3"
            assert report["cancel_echo"]["trials"] == 264
            assert report["cancel_echo"]["filter"] == lab.FILTERS[name]
            assert len(report["runner_sha256"]["robust.rs"]) == 64
            assert report["plan"] == lab.make_plan(
                cases(), False, contrast=True, named_playback=True
            )
            assert "active_ns" not in raw
            assert ("motion" in report["cancel_echo"]) == ("--motion" in options)
            assert "first_warning" not in raw
        elif options:
            assert report["schema"] == "nexa-synthetic-barge-v2"
            assert report["contrast"]["no_playback"]["user"]["trials"] == 12
            assert report["named_playback"]["invocation"]["all"]["trials"] == 60
        else:
            assert report["schema"] == "nexa-synthetic-barge-v1"
            assert "contrast" not in report and "named_playback" not in report
        assert all(
            x not in raw for x in (str(root), "pcm", "Nexa,", "transcript", "observed")
        )
        changed = True
        bad = root / "bad.json"
        assert lab.main([str(bank), str(root), str(bad), *extra]) == 2
        assert not bad.exists()


def observed_motion(result, *, at=None, checked=32):
    info = result["cancel"]
    info.update(active_ns=[200] * 26)
    info["motion"].update(
        rejected=1,
        proposed=1,
        checked=int(checked is not None),
        warnings=int(at is not None),
        first_check=checked,
        first_warning=at,
        observer_ns=35,
    )


@pytest.mark.parametrize("local", [False, True])
def test_motion_shadow_preserves_plan_and_score_without_a_second_credit(local):
    plan = lab.make_plan(
        cases(),
        False,
        contrast=True,
        named_playback=True,
        local_off=local,
        acoustics="moving",
    )
    plain = lab.score_cancellation(
        plan, native_cancel(plan, echo_filter="predictive"), echo_filter="predictive"
    )
    rows = list(native_cancel(plan, echo_filter="predictive", motion=True))
    original = deepcopy(rows)
    result = lab.score_cancellation(plan, rows, echo_filter="predictive", motion=True)
    data = result["cancel_echo"].pop("motion")
    assert result == plain and rows == original
    assert data["closed_loop"] == data["same_input"]
    assert data["closed_loop"]["outcome"] == "no_control_stops"
    groups = data["closed_loop"]["groups"]
    assert groups["user"]["stopped"]["not_evaluable"] == 60
    assert groups["reference_user"]["no_stop"]["not_evaluable"] == 12


def test_motion_counts_same_frame_as_too_late_and_keeps_shadow_separate():
    plan = lab.make_plan(cases(), False, contrast=True, named_playback=True)
    rows = list(native_cancel(plan, echo_filter="predictive", motion=True))
    mentions = [
        r
        for r, t in zip(rows, plan["trials"], strict=True)
        if t.get("mode") == "mention" and t["gain"]
    ]
    for i, at in enumerate([32, 33, 34, None, None]):
        r = mentions[i]["candidate"]
        mentions[i]["shadow"] = deepcopy(r)
        r["cancel"]["same_input"] = False
        r.update(stop_sample=33 * lab.FRAME, burst_us=5, onnx_us=4)
        observed_motion(r, at=at, checked=None if i == 4 else at or 32)
    observed_motion(rows[2]["candidate"], at=32)
    observed_motion(rows[3]["candidate"], at=32)
    data = lab.score_cancellation(plan, rows, echo_filter="predictive", motion=True)[
        "cancel_echo"
    ]["motion"]
    live, fixed = data["closed_loop"], data["same_input"]
    assert live["outcome"] == "rejected"
    assert live["control_stops"] == 5 and live["unanticipated_control_stops"] == 4
    assert live["warned_user_deliveries"] == 1
    assert live["groups"]["user"]["warned_with_single_speech"] == 1
    assert live["groups"]["control"]["no_stop"]["warning"] == 1
    mention = live["groups"]["mention"]
    assert mention["stopped"] == dict(
        before=1, same=1, after=1, no_warning=1, not_evaluable=1
    )
    assert mention["stops_without_prior_check"] == 3
    assert mention["lead_ms"] == dict(n=3, p50=0, p95=80, p99=80)
    assert mention["proposed"] == 5 and mention["checked"] == 4
    assert mention["observer_ns"] == 175
    assert mention["not_evaluable_by_cause"] == dict(
        no_rejection=55, no_halving=0, no_valid_next_block=1
    )
    assert fixed["control_stops"] == 0 and fixed["outcome"] == "rejected"
    assert fixed["groups"]["mention"]["no_stop"]["not_evaluable"] == 60


@pytest.mark.parametrize(
    "bad",
    [
        "count",
        "cost",
        "size",
        "late",
        "early",
        "absent",
        "bool",
        "sequence",
        "spare",
        "missing",
    ],
)
def test_motion_rejects_partial_or_impossible_reports(bad):
    plan = lab.make_plan(cases(), False)
    rows = list(native_cancel(plan, echo_filter="predictive", motion=True))
    candidate = rows[2]["candidate"]
    observed_motion(candidate, at=32)
    data = candidate["cancel"]["motion"]
    if bad == "missing":
        rows[-1]["candidate"]["cancel"].pop("motion")
    else:
        data.update(
            {
                "count": dict(checked=2),
                "cost": dict(observer_ns=-1),
                "size": dict(matched_samples=data["matched_samples"] - 1),
                "late": dict(first_warning=200),
                "early": dict(first_check=1),
                "absent": dict(first_check=None),
                "bool": dict(checked=True),
                "sequence": dict(first_warning=31),
                "spare": dict(paths=[]),
            }[bad]
        )
    with pytest.raises(exp.Invalid):
        lab.score_cancellation(plan, rows, echo_filter="predictive", motion=True)


def test_motion_cannot_run_on_another_filter_or_leak_into_a_default_report(capsys):
    plan = lab.make_plan(cases(), False)
    for choice in ("sparse", "robust", "guarded"):
        assert (
            lab.main(
                [
                    "bank",
                    "models",
                    "out",
                    "--ort",
                    "ort",
                    "--cancel-echo",
                    "--motion",
                    "--echo-filter",
                    choice,
                ]
            )
            == 2
        )
        assert "motion_requires_predictive" in capsys.readouterr().err
    with pytest.raises(exp.Invalid):
        lab.score_cancellation(
            plan,
            native_cancel(plan, echo_filter="predictive", motion=True),
            echo_filter="predictive",
        )


def test_only_early_warning_on_control_preserves_hypothesis_for_study():
    plan = lab.make_plan(cases(), False)
    rows = list(native_cancel(plan, echo_filter="predictive", motion=True))
    control = rows[3]["candidate"]
    control.update(stop_sample=33 * lab.FRAME, burst_us=5, onnx_us=4)
    observed_motion(control, at=32)
    result = lab.score_cancellation(plan, rows, echo_filter="predictive", motion=True)
    view = result["cancel_echo"]["motion"]["closed_loop"]
    assert view["outcome"] == "study_only"
    assert view["control_stops"] == 1 and not view["unanticipated_control_stops"]
    assert view["groups"]["control"]["lead_ms"]["p50"] == 80


@pytest.mark.parametrize("users", [[], [False], [True], [True, False, True]])
def test_incomplete_motion_helper_must_not_infer_missing_groups(users):
    plan = lab.make_plan(cases(), False)
    rows = list(native_cancel(plan, echo_filter="predictive", motion=True))
    records = []
    for user in users:
        candidate = rows[0 if user else 1]["candidate"]
        records.append((candidate, candidate["cancel"]))
    with pytest.raises(exp.Invalid, match="missing_motion_pair"):
        lab.motion_variant(dict(trials=[dict(user=x) for x in users]), records)


@pytest.mark.parametrize("offset", [-1, 1])
def test_motion_rejects_subframe_stops_even_one_sample_from_a_warning(offset):
    plan = lab.make_plan(cases(), False)
    rows = list(native_cancel(plan, echo_filter="predictive", motion=True))
    candidate = rows[2]["candidate"]
    observed_motion(candidate, at=32)
    candidate["stop_sample"] = 32 * lab.FRAME + offset
    with pytest.raises(exp.Invalid, match="invalid_stop"):
        lab.score_cancellation(plan, rows, echo_filter="predictive", motion=True)
    with pytest.raises(exp.Invalid, match="invalid_stop"):
        lab.motion_group([(candidate, candidate["cancel"])], True)


def test_motion_risk_counts_only_ordinary_user_trials_with_publications():
    plan = lab.make_plan(cases(), False, contrast=True, named_playback=True)
    rows = list(native_cancel(plan, echo_filter="predictive", motion=True))
    mention = next(
        r["candidate"]
        for r, t in zip(rows, plan["trials"], strict=True)
        if t.get("mode") == "mention" and t["gain"]
    )
    mention.update(published=1, detected=1, threshold_frames=1)
    observed_motion(mention, at=32)
    # A repeated publication in a user trial counts as a single exposed trial.
    user = rows[2]["candidate"]
    user.update(published=2, detected=2, threshold_frames=2)
    observed_motion(user, at=32)
    result = lab.score_cancellation(plan, rows, echo_filter="predictive", motion=True)
    live = result["cancel_echo"]["motion"]["closed_loop"]
    groups = live["groups"]
    assert groups["mention"]["warned_with_publication"] == 1
    assert groups["reference_user"]["published_trials"] == 12
    assert groups["reference_user"]["warned_with_publication"] == 0
    assert groups["user"]["published_trials"] == 60
    assert groups["user"]["warned_with_single_speech"] == 0
    assert (
        live["warned_user_deliveries"] == groups["user"]["warned_with_publication"] == 1
    )


@pytest.mark.parametrize("which", ["candidate", "shadow"])
def test_motion_requested_but_missing_invalidates_the_comparison(which):
    plan = lab.make_plan(cases(), False)
    rows = list(native_cancel(plan, echo_filter="predictive", motion=True))
    row = rows[2]
    row["shadow"] = deepcopy(row["candidate"])
    row["candidate"]["cancel"]["same_input"] = False
    row[which]["cancel"].pop("motion")
    with pytest.raises(exp.Invalid, match="invalid_cancellation_cost"):
        lab.score_cancellation(plan, rows, echo_filter="predictive", motion=True)
