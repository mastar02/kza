"""Synthetic counterexamples for the paired, test-only persistence veto."""

import copy
import json
import math
import os
from collections import Counter

import array_persistence as runner
import array_persistence_score as score
import experiment as exp
import pytest
import test_array_witness as original

bits = original.bits
rooms = score.lab.ROOMS


def decide(own, rival=None):
    quiet = [0] * len(own)
    return score.decide([own, rival or quiet, quiet, quiet], 0)


@pytest.mark.parametrize("rotation", range(4))
def test_identical_previous_peaks_different_temporal_support(rotation):
    # One loud impulse spanning two blocks joined to a single normal block.
    old = [3, 80, 80, 0, 0, 0, 0]
    genuine = [3, 80, 80, 0, 0, 3, 0]
    peer = [1.5] * 7
    assert score.verify_peak(list(map(bits, old)), 2, None) == [2, bits(3)]
    assert score.verify_peak(list(map(bits, genuine)), 2, None) == [2, bits(3)]
    for signal, expected in ((old, "one_triple"), (genuine, "persistent")):
        channels = [signal, peer, [0] * 7, peer]
        moved = channels[-rotation:] + channels[:-rotation]
        assert score.decide(moved, rotation)[0] == expected
        assert score.decide([list(reversed(v)) for v in moved], rotation)[0] == expected


def test_boundary_is_strict_and_one_vote_per_winner_frame():
    below = score.baseline.positive(bits(math.sqrt(2)))
    above = score.baseline.positive(bits(math.sqrt(2)) + 1)
    assert decide([below] * 4, [1] * 4) == ("few_votes", 4, 42, 0)
    assert decide([above] * 4, [1] * 4) == ("persistent", 4, 42, 4)
    assert decide([3, 0, 0, 3])[0] == "few_votes"
    assert decide([0, 3, 3, 3, 0])[0] == "one_triple"
    assert decide([3, 0, 3, 3])[0] == "persistent"


def test_lag_radius_includes_two_not_three_and_no_wraparound():
    signal = [5, 5, 5, 5, 0, 0, 0]
    for pos, expected in ((5, "one_triple"), (6, "persistent")):
        rival = [0] * len(signal)
        rival[pos] = 4
        assert decide(signal, rival)[0] == expected
        assert decide(signal[::-1], rival[::-1])[0] == expected


@pytest.mark.parametrize("missing", [None, [], [0], [0] * 6])
def test_incomplete_channel_is_not_silence(missing):
    loud, quiet = [4] * 5, [0] * 5
    assert score.decide([loud, quiet, quiet, missing], 0)[0] == "unusable"
    assert score.decide([loud, quiet, quiet], 0)[0] == "unusable"
    assert score.decide([loud, quiet, quiet, quiet], 0)[0] == "persistent"


def sample(own=(4, 4, 4, 4), other=(1, 1, 1, 1), *, absent=False, ambiguous=False):
    levels = [own, other, [0] * 4, [0] * 4]
    data = [dict(usable=True, strength=list(map(bits, seq))) for seq in levels]
    peaks = [score.verify_peak(record["strength"], 8, None) for record in data]
    if peaks[0] is None:
        peaks = [None] * 4
    if absent:
        data[-1] = None
    span = dict(start=8, limit=12, present=[True] * 3 + [not absent], peaks=peaks)
    event = original.event(ambiguous=ambiguous) | dict(solo=not ambiguous)
    reason = original.read(span, hall=11 if absent else 13)
    return span | dict(event=event, reason=reason), data


def assess(clip, data, result="correct"):
    row = original.row([clip["event"]], result)
    return score.assess(row, [clip], [data])


def test_never_use_labels_to_allow_or_veto_and_no_reopening():
    for correct in ("correct", "wrong"):
        clip, data = sample(own=(90, 90, 3, 0))
        saved = copy.deepcopy((clip, data))
        info, cost = assess(clip, data, correct)
        assert (
            info["margin"] == correct + "_clear"
            and info["after"] == correct + "_vetoed"
        )
        assert info["reason"] == "one_triple" and cost["votes"] == 3
        assert (clip, data) == saved
        for case in (
            sample(ambiguous=True),
            sample(absent=True),
            sample(other=(4,) * 4),
            sample(other=(8,) * 4),
            sample(own=(0, 0, 0, 0)),
        ):
            info, cost = assess(*case, result=correct)
            assert info["after"] == info["margin"] and not info["after"].endswith(
                "_clear"
            )
            assert cost is None
    clip, data = sample()
    data[3]["usable"] = False
    assert assess(clip, data)[0]["reason"] == "unusable"


@pytest.mark.parametrize(
    "bad", [-1, False, bits(0.1), bits(-1), bits(float("nan")), 2**32]
)
def test_impossible_or_invalid_strength_rejected_even_on_an_earlier_veto(bad):
    clip, data = sample(ambiguous=True)
    data[2]["strength"][2] = bad
    with pytest.raises(exp.Invalid):
        assess(clip, data)


def test_absent_invented_truncated_shifted_or_future_frame_rejected():
    clip, data = sample(absent=True)
    data[3] = data[2]
    with pytest.raises(exp.Invalid, match="missing_not_silent"):
        assess(clip, data)
    for malformed in ([bits(4)] * 3, [bits(4)] * 5, [0] + [bits(4)] * 3, [bits(5)] * 4):
        clip, data = sample()
        data[0]["strength"] = malformed
        with pytest.raises(exp.Invalid):
            assess(clip, data)
    clip, data = sample()
    data[1]["usable"] = 1
    with pytest.raises(exp.Invalid):
        assess(clip, data)


def test_omissions_and_duplicates_keep_the_bounded_categories():
    info, cost = score.assess(original.row([], "lost"), [], [])
    assert info["after"] == "missing" and cost is None
    clip, data = sample()
    row = original.row([clip["event"]] * 2, "duplicate")
    info, cost = score.assess(row, [clip] * 2, [data] * 2)
    assert info["after"] == "duplicate" and cost is None


def test_threshold_requires_original_denominator_all_arms_and_controls():
    source = dict(
        before=Counter(correct_clear=100),
        margin=Counter(correct_clear=98),
        after=Counter(correct_clear=98, correct_vetoed=2),
    )
    groups = {
        "kind/source": source,
        "overall": dict(after=Counter()),
        "kind/quiet": dict(after=Counter(missing=3)),
        "kind/tie": dict(after=Counter(single_vetoed=1)),
        "kind/fallback": dict(after=Counter(correct_ambiguous=1)),
    }
    assert score.assessment(groups)["eligible"]
    for key, label in (
        ("kind/source", "wrong_clear"),
        ("overall", "duplicate"),
        ("kind/tie", "single_clear"),
        ("kind/quiet", "unexpected_vetoed"),
        ("kind/fallback", "correct_clear"),
    ):
        other = copy.deepcopy(groups)
        other[key]["after"][label] += 1
        assert not score.assessment(other)["eligible"]
    source["before"]["correct_clear"] += 1
    stats = score.assessment(groups)
    assert stats["retained_pct_margin"] == 100 and not stats["eligible"]
    source["before"]["correct_clear"] = 0
    assert not score.assessment(groups)["eligible"]


def simulation():
    plan, rows, evidence, series, native = {"trials": []}, [], [], [], []
    for i, (kind, label, params) in enumerate(
        (
            ("source", "correct", {}),
            ("source", "wrong", dict(own=(80, 80, 4, 0))),
            ("fallback", "correct", dict(absent=True)),
            ("tie", "single", dict(other=(4,) * 4)),
            ("quiet", "rejected", {}),
        )
    ):
        plan["trials"].append(dict(profile=kind))
        item, archive, bundles, states = {}, {}, {}, {}
        for arm in runner.probe.ARMS:
            clip, levels = sample(**params)
            active = kind != "quiet"
            events = [clip["event"]] if active else []
            item[arm] = original.row(events, label, kind)
            archive[arm] = [clip] if active else []
            bundles[arm] = [levels] if active else []
            signals = {
                room: dict(frames=13 if ok else 11)
                for room, ok in zip(rooms, clip["present"], strict=True)
            }
            span = {k: v for k, v in clip.items() if k not in ("event", "reason")}
            states[arm] = dict(
                signals=signals,
                publications=[
                    event | dict(witness=span | dict(series=levels)) for event in events
                ],
            )
        rows.append(dict(index=i, arms=item))
        evidence.append(archive)
        series.append(bundles)
        native.append(dict(index=i, observed=dict(arms=states)))
    return plan, rows, evidence, series, native


def test_paired_complete_summary_and_one_arm_failure():
    plan, rows, evidence, series, _ = simulation()
    result = score.summarize(plan, rows, evidence, series)
    assert result["candidate_for_independent_test"]
    for arm in runner.probe.ARMS:
        stats = result["source"][arm]
        assert (
            stats["n"] == 2 and stats["wrong_margin"] == 1 and stats["wrong_after"] == 0
        )
        assert stats["retained_pct_original"] == 100 and result["cost"][arm]["n"] == 2
        assert (
            result["by_arm"][arm]["source/order/reverse"]["after"]["wrong_vetoed"] == 1
        )
    series[1]["desk_p12"][0][0]["strength"][-1] = bits(3)
    changed = score.summarize(plan, rows, evidence, series)
    assert changed["source"]["desk_p12"]["wrong_after"] == 1
    assert not changed["candidate_for_independent_test"]


def test_collector_rejects_changed_receipts_and_does_not_keep_extra_fields():
    _, _, archived, series, native = simulation()
    collector = runner.Collector(archived)
    for row in copy.deepcopy(native):
        cleaned = collector(row)
        for state in cleaned["observed"]["arms"].values():
            assert all(
                set(event) == {"room", "solo", "ambiguous", "recovered"}
                for event in state["publications"]
            )
    assert collector.archive == archived and collector.series == series
    native[0]["observed"]["arms"]["primary"]["publications"][0]["solo"] = False
    with pytest.raises(exp.Invalid, match="different_witness"):
        runner.Collector(archived)(native[0])


@pytest.fixture
def cli(tmp_path, monkeypatch):
    plan, rows, evidence, _, native = simulation()
    base, prior, archive = (tmp_path / name for name in ("primary", "pair", "witness"))
    base.write_text("{}")
    shared = dict(
        plan_sha256="p",
        trace_sha256="t",
        models={"m": "pin"},
        bank={"split": "tune"},
        probe_sha256="probe",
        threshold_f32=0.4,
        probe_min_f32=0.9,
    )
    src = dict(git=runner.previous.REFERENCE, dirty=False)
    raw = dict(
        **shared,
        source=src,
        plan=plan,
        results=rows,
        trace_summary={"a": 1},
        observations_sha256="new",
    )
    prior.write_text(json.dumps(raw))
    pins = exp.digest(base), exp.digest(prior)
    w = dict(
        **shared,
        schema="nexa-synthetic-array-witness-v1",
        preregistration=runner.previous.PROTOCOL,
        reference_git=src["git"],
        source=src,
        primary_report_sha256=pins[0],
        counterfactual_report_sha256=pins[1],
        full=True,
        recovery="pair",
        frame_ms=80,
        rooms=rooms,
        provider="cpu",
        production_authorized_by_report=False,
        rollout_eligible=False,
        asr_measured=False,
        actions_measured=False,
        service_latency_measured=False,
        service_secondary_policy=False,
        matched_trials=len(rows),
        observations=evidence,
        summary=runner.previous.summarize(plan, rows, evidence, True),
    )
    archive.write_text(json.dumps(w))
    monkeypatch.setattr(runner, "source", lambda: src)
    monkeypatch.setattr(runner, "TRIALS", len(rows))
    monkeypatch.setitem(runner.previous.PINS, True, pins)
    monkeypatch.setattr(runner, "EXPECTED", exp.digest(archive))
    monkeypatch.setattr(
        runner.engine, "verify", lambda *args: ({}, raw["bank"], raw["models"])
    )
    monkeypatch.setattr(runner.lab, "make_plan", lambda *args: plan)
    monkeypatch.setattr(runner.probe, "configure", lambda *args: {})
    monkeypatch.setattr(runner.probe, "metadata", lambda *args: {})
    monkeypatch.setattr(exp, "validate_bank", lambda *args: ({}, raw["bank"]))
    monkeypatch.delenv(runner.FLAG, raising=False)
    runs = []

    def invoke(*args, witness):
        assert exp.environment()[runner.FLAG] == "strength-v1"
        runs.append(True)
        for row in copy.deepcopy(native):
            witness(row)
        return raw

    monkeypatch.setattr(runner.engine, "invoke", invoke)

    def run(output, reuse=None, expected=0):
        args = [
            tmp_path / "tune",
            output,
            base,
            prior,
            "--full",
            "--witness",
            archive,
            runner.EXPECTED,
        ]
        args += (
            ["--reuse", *reuse]
            if reuse
            else [
                "--onnx",
                tmp_path / "models",
                tmp_path / "ort",
                "vad",
                "ort",
                "--p12",
                tmp_path / "head" / "p12",
            ]
        )
        code = runner.main(list(map(str, args)))
        assert code == expected and runner.FLAG not in os.environ
        if expected == 0:
            return exp.read_json(output)
        assert not output.exists()

    return run, runs, raw, archive


def test_regenerate_and_verified_offline_replay_use_the_same_measurements(
    cli, tmp_path
):
    invoke, runs, _, _ = cli
    previous = tmp_path / "previous.json"
    first = invoke(previous)
    assert first["summary"]["candidate_for_independent_test"]
    assert not (first["rollout_eligible"] or first["production_authorized_by_report"])
    assert previous.stat().st_mode & 0o777 == 0o600
    second = invoke(tmp_path / "second.json", (previous, exp.digest(previous)))
    assert second["summary"]["by_arm"] == first["summary"]["by_arm"]
    assert second["series_sha256"] == first["series_sha256"]
    assert len(runs) == 1
    invoke(tmp_path / "wrong", (previous, "1" * 64), 2)
    first["series"][0]["primary"][0][0]["strength"][-1] = 0
    previous.write_text(json.dumps(first))
    invoke(tmp_path / "changed", (previous, exp.digest(previous)), 2)
    assert len(runs) == 1


@pytest.mark.parametrize(
    "field", ["trace_sha256", "plan_sha256", "archive", "trace_summary"]
)
def test_never_accept_changes_to_pairing_inputs(cli, tmp_path, field):
    invoke, runs, raw, archive = cli
    if field == "archive":
        archive.write_text("{}")
    else:
        raw[field] = "wrong"
    invoke(tmp_path / "never.json", expected=2)
    assert len(runs) == int(field != "archive")
