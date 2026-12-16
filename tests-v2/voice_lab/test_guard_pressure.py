"""GP1 fixtures use one registered synthetic label and no native inference."""

import json
import wave
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import guard_pressure as gp
import guard_pressure_score as score
import pytest
import rebind_reads as binder
import test_bridge_proof as fixture
import test_experiment as fake

S = gp.inputs.FRAME
N = fixture.N


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(
        exp, "version", lambda cmd: fake.HEAD if "rev-parse" in cmd else ""
    )

    def forbidden(*_, **__):
        pytest.fail("no model invocation, rebind or ASR permitted")

    monkeypatch.setattr(exp, "invoke", forbidden)
    monkeypatch.setattr(binder, "execute", forbidden)
    monkeypatch.setattr(binder, "rebind", forbidden)

    def create(split="tune"):
        bank = fake.bank(tmp_path / split, split)
        path = next(bank.glob("*.wav"))
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(bytes(N * S * 2))
        manifest = bank / "manifest.jsonl"
        case = exp.read_json(manifest) | dict(
            samples=N * S, onset=8 * S, end=56 * S, sha256=exp.digest(path)
        )
        fake.write(manifest, case)
        pin = exp.digest(manifest)
        monkeypatch.setattr(exp, "expected_grid", lambda *_: {case["id"]})
        monkeypatch.setitem(binder.BANKS, split, pin)
        events, sides = {}, {}
        for name, count in gp.ARMS.items():
            e = fixture.capture(case, "current")
            e["trace"][16][0] = 0.42
            e["trace"][18][0] = 0.70
            e["guard"] = int(count > 0) + int(count == 9)
            if count != 9:
                clip = fixture.clip() | dict(kind=1, score=0.42, end=57 * S)
                if count:
                    clip.update(
                        start=10 * S,
                        end=55 * S,
                        score=0.70,
                        leading_speech_cut=True,
                    )
                e.update(selected=1, detected=1, clips=[clip])
            events[name] = e
            side = fixture.sidecar("current", pin, N)
            side["cache_sha256"] = gp.CACHES[split]
            if count:
                side["policy"]["guard_rejections"] = count
            sides[name] = side
        data = SimpleNamespace(
            root=tmp_path,
            output=tmp_path / "result",
            case=case,
            events=events,
            reports=sides,
            bank=bank,
            wav=path,
        )
        argv = prepare(data)
        monkeypatch.setitem(gp.ORIGINAL, split, tuple(argv[4:6]))
        return data

    return create


def prepare(s):
    argv = [s.bank, s.output]
    for arm in gp.ARMS:
        event = s.events[arm]
        for i, key in enumerate(("peak", "secondary", "max_wake_ms")):
            event[key] = max(t[i] for t in event["trace"])
        path = s.root / (arm + ".jsonl")
        fake.write(path, event)
        side = s.reports[arm]
        side.update(
            capture_sha256=exp.digest(path),
            recorded_wake_sum_ms=sum(t[2] for t in event["trace"]),
        )
        fake.write(gp.sidecar(path), side)
        argv.extend(["--" + arm, path, exp.digest(path), exp.digest(gp.sidecar(path))])
    return list(map(str, argv))


def run(s, code=0, argv=None):
    status = gp.main(argv or prepare(s))
    report = exp.read_json(s.output / "run.json")
    assert status == code, report
    assert report["state"] == {0: "complete", 3: "blocked", 2: "error"}[code]
    assert all(
        report[k] is False
        for k in (
            "production_authorized_by_report",
            "timings_measured",
            "asr_measured",
            "actions_measured",
            "parakeet_weights_verified",
        )
    )
    assert s.output.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in s.output.iterdir())
    path = s.output / "cases.jsonl"
    if code == 2:
        assert not path.exists() and "result" not in report
        return report
    assert report["cases_sha256"] == exp.digest(path)
    assert report["protocol_sha256"] == gp.fingerprint(report["protocol"])
    case = exp.read_json(path)
    assert "private synthetic" not in json.dumps([case, report])
    return report["result"], case


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_gp1_computes_paired_losses_and_shift_on_the_same_wave(sample, split):
    s = sample(split)
    s.events["normal"]["clips"][0]["shadow_ms"] += 200
    result, case = run(s)
    assert result["requests"]["n"] == result["actions"]["n"] == int(split != "guard")
    assert result["nonrequests"]["n"] == int(split == "guard")
    assert result["named"]["n"] == 1
    assert not result["control_drift_ids"] and not case["control_drift"]
    assert result["unnamed"]["arms"]["normal"]["per_hour"]["detected"] is None
    arms = result["all"]["arms"]
    assert arms["strict"]["first"]["late_over_100ms"] == 1
    assert arms["cooldown"]["events"]["guard"] == 2
    assert arms["cooldown"]["missed"] == 1
    shifts = result["all"]["vs_normal"]["strict"]
    assert shifts["detected"]["both"] == shifts["published"]["both"] == 1
    cuts = shifts["both_published"]
    assert cuts["geometry_changed"] == cuts["new_late_over_100ms"] == 1
    assert cuts["new_early_end"] == cuts["new_leading_speech_cut"] == 1
    assert cuts["first_start_shift_ms"]["p95"] == 160
    assert cuts["first_end_shift_ms"]["p50"] == -160
    loss = result["all"]["vs_normal"]["cooldown"]
    assert loss["detected"]["lost"] == loss["published"]["lost"] == 1
    assert loss["published_lost_with_blocked_frame"] == 1
    assert loss["both_published"]["first_start_shift_ms"]["p50"] is None
    assert gp.main(prepare(s)) == 2


def test_counts_exposure_on_all_unnamed_waves_and_keeps_gains_and_multiples(sample):
    s = sample()
    case = s.case | {"named": False, "action": False, "request": False}
    events = s.events
    a = score.compare(case, events)
    events["normal"] = events["original"] = deepcopy(events["cooldown"])
    events["cooldown"] = deepcopy(events["strict"])
    e = events["cooldown"]
    e.update(detected=2, selected=2)
    e["clips"].append(fixture.clip())
    b = score.compare(case, events)
    unnamed = score.summarize([a, b])["unnamed"]
    assert unnamed["synthetic_hours"] == 2 * N * 0.08 / 3600
    assert unnamed["arms"]["cooldown"]["per_hour"]["publications"] == 468.75
    assert unnamed["arms"]["cooldown"]["multiple_publications"] == 1
    counts = unnamed["vs_normal"]["cooldown"]["published"]
    assert counts == dict(lost=1, gained=1, both=0, neither=0)


@pytest.mark.parametrize(
    "field", ["leading_speech_cut", "shadow", "start", "tail", "guard"]
)
def test_identical_policy_with_unstable_control_blocks_attribution(sample, field):
    s = sample()
    control = s.events["normal"]
    if field == "guard":
        control["guard"] = 1
    else:
        key, value = {
            "shadow": ("shadow", "different"),
            "start": ("start", 7 * S),
            "tail": ("command_tail", "continued"),
            "leading_speech_cut": ("leading_speech_cut", True),
        }[field]
        control["clips"][0][key] = value
    result, case = run(s, 3)
    assert result["control_drift_ids"] == [case["id"]] and case["control_drift"]
    assert result["all"]["n"] == 1


@pytest.mark.parametrize(
    "what",
    [
        "unregistered_original",
        "read_mode",
        "missing_marker",
        "alternate_marker",
        "zero_marker",
        "bool_marker",
        "float_marker",
        "probe",
        "delay",
        "unknown_field",
        "stored_head",
        "adapter",
        "cache",
        "bank",
        "wave",
        "trace",
        "time",
        "clip_score",
        "end",
        "id",
        "guard_frames",
        "selected",
        "bool_counter",
    ],
)
def test_changed_or_mixed_inputs_fail_even_if_resigned(sample, what):
    s = sample()
    e = s.events["strict"]
    p = s.reports["strict"]
    policy = p["policy"]
    mutations = {
        "unregistered_original": lambda: s.events["original"].update(guard=1),
        "read_mode": lambda: p.update(mode="write"),
        "missing_marker": lambda: policy.pop("guard_rejections"),
        "alternate_marker": lambda: policy.update(guard_rejections=9),
        "zero_marker": lambda: s.reports["normal"]["policy"].update(guard_rejections=0),
        "bool_marker": lambda: policy.update(guard_rejections=True),
        "float_marker": lambda: policy.update(guard_rejections=3.0),
        "probe": lambda: p["requested"].update(probe=binder.PROBE),
        "delay": lambda: policy.update(settle_ms=720),
        "unknown_field": lambda: p.update(source_clock={}),
        "stored_head": lambda: p["stored"].update(probe=None),
        "adapter": lambda: p["requested"].update(adapter=[]),
        "cache": lambda: p.update(cache_sha256=gp.CACHES["guard"]),
        "bank": lambda: p["requested"].update(manifest="1" * 64),
        "wave": lambda: s.wav.write_bytes(b"changed"),
        "trace": lambda: e["trace"][3].__setitem__(1, 0.11),
        "time": lambda: e["trace"][3].__setitem__(2, 0.11),
        "clip_score": lambda: e["clips"][0].update(score=0.79),
        "end": lambda: e["clips"][0].update(end=55 * S - 1),
        "id": lambda: e.update(id="tune-1-001-0"),
        "guard_frames": lambda: e.update(guard=3),
        "selected": lambda: e.update(no_speech=1),
        "bool_counter": lambda: e.update(guard=True),
    }
    mutations[what]()
    run(s, 2)


@pytest.mark.parametrize("arm", ["strict", "cooldown"])
def test_control_cannot_be_relabeled_as_pressure(sample, arm):
    s = sample()
    s.events[arm] = deepcopy(s.events["normal"])
    run(s, 2)


def test_primary_at_strict_f32_boundary_can_still_be_selected(sample):
    s = sample()
    for event in s.events.values():
        event["trace"][18][0] = gp.FLOOR[3]
    s.events["strict"]["clips"][0]["score"] = gp.FLOOR[3]
    run_hash = tuple(prepare(s)[4:6])
    # This fixture also updates the synthetic trace in the historical anchor.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(gp.ORIGINAL, "tune", run_hash)
        result, _ = run(s)
    assert gp.FLOOR[3] < 0.45
    assert result["requests"]["arms"]["strict"]["published"]["hits"] == 1


@pytest.mark.parametrize("score", [0.63, gp.FLOOR[9]])
def test_secondary_only_loss_does_not_require_a_blocked_primary_frame(
    sample, monkeypatch, score
):
    s = sample()
    for arm, event in s.events.items():
        event["trace"][16][:2] = [0.2, score]
        event["trace"][18][0] = 0.2
        event["guard"] = 0
        if arm != "cooldown" or score >= gp.FLOOR[9]:
            event.update(
                selected=1, detected=1, clips=[fixture.clip() | {"score": score}]
            )
    monkeypatch.setitem(gp.ORIGINAL, "tune", tuple(prepare(s)[4:6]))
    result, _ = run(s)
    loss = result["all"]["vs_normal"]["cooldown"]
    assert loss["published"]["lost"] == int(score < gp.FLOOR[9])
    assert loss["published_lost_with_blocked_frame"] == 0
    assert loss["detected_lost_with_blocked_frame"] == 0


def test_detection_can_survive_without_a_publication(sample):
    s = sample()
    s.events["strict"].update(selected=0, no_speech=1, clips=[])
    result, _ = run(s)
    pair = result["requests"]["vs_normal"]["strict"]
    assert pair["detected"]["both"] == pair["published"]["lost"] == 1
    assert pair["changed_counters"]["no_speech"] == 1
    assert pair["both_published"]["n"] == 0


@pytest.mark.parametrize(
    "defect", ["duplicate_field", "truncated", "sha", "alias", "symlink"]
)
def test_external_evidence_is_bound_to_independent_files(sample, defect):
    s = sample()
    args = prepare(s)
    path = Path(args[7])
    if defect == "duplicate_field":
        side = gp.sidecar(path)
        side.write_text('{"mode":"write",' + side.read_text()[1:])
        args[9] = exp.digest(side)
    elif defect == "truncated":
        path.write_bytes(b"")
        args[8] = exp.digest(path)
    elif defect == "sha":
        args[9] = "0" * 64
    elif defect == "alias":
        path.unlink()
        path.hardlink_to(Path(args[3]))
    else:
        path.unlink()
        path.symlink_to(Path(args[3]))
        assert gp.main(args) == 2 and not s.output.exists()
        return
    run(s, 2, args)


def test_rechecks_all_inputs_before_publishing(sample, monkeypatch):
    s = sample()
    main = gp.summarize

    def mutate(rows):
        (s.root / "cooldown.jsonl").write_bytes(b"changed")
        return main(rows)

    monkeypatch.setattr(gp, "summarize", mutate)
    assert run(s, 2)["error"] == "invalid_pin"
