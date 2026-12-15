"""Synthetic capture-only CLI. No ASR, mock decision or hardware fixtures."""

import json
import wave
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import bridge_proof as lab
import experiment as exp
import pytest
import rebind_reads as binder
import test_experiment as fake

S = lab.FRAME
N = 96


def clip():
    return dict(
        start=8 * S,
        end=55 * S,
        kind=5,
        score=binder.PROBE_MIN,
        rms=0.1,
        solo=True,
        leading_speech_cut=False,
        shadow="private synthetic string",
        shadow_ms=21,
        command_tail="quiet",
    )


def capture(case, name):
    trace = [[0.15, 0.25, 1.5] for _ in range(N)]
    if name == "h90":
        trace[24][1] = binder.PROBE_MIN
    published = name != "current"
    return dict(
        id=case["id"],
        sha256=case["sha256"],
        frames=N,
        trace=trace,
        threshold=binder.THRESHOLD,
        detected=int(published),
        selected=int(published),
        guard=0,
        incomplete=0,
        dropped=0,
        no_speech=0,
        clips=[clip()] if published else [],
    )


def sidecar(name, bank, frames):
    primary = name == "current"
    model = dict(
        format=binder.CACHE,
        manifest=bank,
        adapter=[exp.digest(exp.ROOT / f) for f in binder.ADAPTERS],
        arch="cpu",
        ort="2" * 64,
        rate=16000,
        frame=S,
        vad="3" * 64,
        primary=binder.PRIMARY,
        bank=True,
        probe=None if primary else binder.PROBE,
    )
    policy = dict(
        threshold=binder.THRESHOLD,
        settle_ms=0,
        probe_min=None if primary else binder.PROBE_MIN,
        probe_delay_ms=0,
    )
    if name == "subordinate":
        policy["probe_subordinate"] = True
    return deepcopy(
        dict(
            schema=binder.CACHE,
            mode="read",
            cache_sha256="f" * 64,
            stored=model | dict(probe=binder.PROBE),
            requested=model,
            policy=policy,
            cases=1,
            frames=frames,
            trace_wake_timing="recorded_native_ms",
            replay_lookup_sum_ms=1.0,
            pipeline_wall_sum_ms=2.0,
            parakeet="live",
        )
    )


@pytest.fixture
def bank(tmp_path, monkeypatch):
    monkeypatch.setattr(
        exp, "version", lambda cmd: fake.HEAD if "rev-parse" in cmd else ""
    )

    def no_inference(*_, **__):
        pytest.fail("unexpected ASR or rebind")

    monkeypatch.setattr(exp, "invoke", no_inference)
    monkeypatch.setattr(binder, "execute", no_inference)
    monkeypatch.setattr(binder, "rebind", no_inference)

    def create(split="tune"):
        root = tmp_path
        folder = fake.bank(root / split, split)
        path = next(folder.glob("*.wav"))
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(bytes(N * S * 2))
        manifest = folder / "manifest.jsonl"
        case = exp.read_json(manifest) | dict(samples=N * S, sha256=exp.digest(path))
        fake.write(manifest, case)
        pin = exp.digest(manifest)
        monkeypatch.setattr(exp, "expected_grid", lambda *_: {case["id"]})
        monkeypatch.setitem(binder.BANKS, split, pin)
        events = {k: capture(case, k) for k in lab.METHODS}
        reports = {k: sidecar(k, pin, N) for k in lab.METHODS}
        return SimpleNamespace(
            root=root,
            output=root / "proof",
            events=events,
            reports=reports,
            case=case,
            bank=folder,
            wav=path,
        )

    return create


def prepare(s, *, causal=False):
    argv = [s.bank, s.output]
    for n in lab.METHODS:
        e = s.events[n]
        path = s.root / (n + ".jsonl")
        report = Path(str(path) + ".cache.json")
        for i, k in enumerate(("peak", "secondary", "max_wake_ms")):
            e[k] = max(t[i] for t in e["trace"])
        fake.write(path, e)
        side = s.reports[n]
        side.update(
            capture_sha256=exp.digest(path),
            recorded_wake_sum_ms=sum(t[2] for t in e["trace"]),
        )
        fake.write(report, side)
        argv.extend(["--" + n, path, exp.digest(path), exp.digest(report)])
    if causal:
        path = s.root / "cases.jsonl"
        row = {k: s.case[k] for k in ("id", "sha256", "request", "action")}
        for k in ("current", "h90"):
            row[k] = dict(
                event_sha256=lab.fingerprint(s.events[k]),
                publications=len(s.events[k]["clips"]),
            )
        row.update(
            resolution=dict(
                reason="quiet_prefix", endpoint=54, frame=78, first_probe=24
            ),
            audit=dict(conditional=True, terminal_tail="quiet"),
            conditional_gain=False,
        )
        fake.write(path, row)
        argv.extend(["--causal", path, exp.digest(path)])
    return list(map(str, argv))


def invoke(s, code=0, argv=None, *, causal=False):
    status = lab.main(argv or prepare(s, causal=causal))
    report = exp.read_json(s.output / "run.json")
    assert status == code, report
    assert report["state"] == {0: "complete", 3: "blocked", 2: "error"}[code]
    assert (
        report["production_authorized_by_report"]
        is report["timings_measured"]
        is report["actions_measured"]
        is report["asr_measured"]
        is False
    )
    assert s.output.stat().st_mode & 0o777 == 0o700
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in s.output.iterdir())
    details = s.output / "cases.jsonl"
    if status == 2:
        assert not details.exists() and "result" not in report
        return report
    assert report["cases_sha256"] == exp.digest(details)
    assert report["protocol_sha256"] == lab.fingerprint(report["protocol"])
    row = exp.read_json(details)
    assert "private synthetic" not in json.dumps([report, row])
    return report["result"], row


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_proves_one_exact_extra_and_no_asr_activity(bank, split):
    s = bank(split)
    s.events["subordinate"]["clips"][0]["shadow_ms"] = 200
    totals, row = invoke(s, causal=True)
    assert (
        row["verified_extra"]
        and row["clips_sha256"]["h90"] == row["clips_sha256"]["subordinate"]
    )
    assert totals["verified_extras"]["controls"] == int(split == "guard")
    assert totals["prediction"] == dict(
        both=1, neither=0, prediction_only=0, native_only=0
    )
    assert totals["blocked_entries"] == totals["ordinary_clips"] == 0


def ordinary(s):
    base = s.events["current"]
    base.update(
        detected=1, selected=1, clips=[clip() | {"kind": 1, "score": 0.6, "shadow": ""}]
    )
    base["trace"][15][0] = 0.6
    s.events["h90"]["trace"][15][0] = 0.6
    s.events["subordinate"] = deepcopy(base)
    return s.events["subordinate"]["clips"][0]


def test_only_volatile_verifier_time_can_change_on_an_ordinary_clip(bank):
    s = bank()
    ordinary(s)["shadow_ms"] = 900
    totals, row = invoke(s)
    assert totals["ordinary_clips"] == 1 and totals["new_publications"] == 0
    assert not row["issues"] and row["predicted"] is None
    assert lab.main(prepare(s)) == 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("start", S),
        ("end", 54 * S),
        ("kind", 5),
        ("rms", 0.09),
        ("solo", False),
        ("score", 0.60000001),
        ("leading_speech_cut", True),
        ("command_tail", "continued"),
        ("shadow", "new"),
    ],
)
def test_an_ordinary_clip_cannot_be_replaced_even_with_valid_pins(bank, key, value):
    s = bank()
    ordinary(s)[key] = value
    report, row = invoke(s, 3)
    assert (
        report["ordinary_changed_entries"] == 1
        and "ordinary_clips_changed" in row["issues"]
    )


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("kind", 1, "unverified_extra"),
        ("command_tail", "unknown", "unverified_extra"),
        ("command_tail", "continued", "unverified_extra"),
        ("solo", False, "unverified_extra"),
        ("leading_speech_cut", True, "unverified_extra"),
        ("shadow", " ", "unverified_extra"),
        ("score", 0.96, "unanchored_extra"),
        ("start", 0, "unanchored_extra"),
        ("end", 73 * S, "unanchored_extra"),
        ("end", 55 * S + 1, "unanchored_extra"),
    ],
)
def test_identical_does_not_mean_eligible(bank, key, value, reason):
    s = bank()
    for n in ("h90", "subordinate"):
        s.events[n]["clips"][0][key] = value
    _, row = invoke(s, 3)
    assert reason in row["issues"] and not row["verified_extra"]


@pytest.mark.parametrize("i", [0, 24, 54, 55, 78, 79, 95])
@pytest.mark.parametrize("lane,score", [(0, 0.4), (1, 0.55)])
def test_crossings_including_the_final_tail_frame_and_later_risks(bank, i, lane, score):
    s = bank()
    for e in s.events.values():
        e["trace"][i][lane] = max(score, e["trace"][i][lane])
    _, row = invoke(s, 3)
    assert (
        "ordinary_crossing_through_tail" if i < 79 else "later_ordinary_crossing"
    ) in row["issues"]


@pytest.mark.parametrize("lane", [0, 1, 2])
def test_an_ordinary_trace_including_recorded_time_is_immutable(bank, lane):
    s = bank()
    s.events["subordinate"]["trace"][1][lane] += 0.01
    _, row = invoke(s, 3)
    assert "ordinary_trace_changed" in row["issues"]


@pytest.mark.parametrize("source", ["h90", "subordinate"])
def test_a_second_publication_cannot_be_folded_into_the_first(bank, source):
    s = bank()
    e = s.events[source]
    e["clips"].append(clip())
    e.update(detected=2, selected=2)
    _, row = invoke(s, 3)
    assert "contested_or_failed_capture" in row["issues"]


@pytest.mark.parametrize("idx", [4, 5, 8, 9, 12, 13, 16])
def test_all_six_external_pins_and_optional_prediction_are_mandatory(bank, idx):
    s = bank()
    args = prepare(s, causal=True)
    args[idx] = "0" * 64
    assert invoke(s, 2, args)["error"] == "invalid_pin"


@pytest.mark.parametrize(
    "fault",
    [
        "header",
        "sidecar",
        "policy",
        "threshold",
        "settle",
        "latency",
        "not_read",
        "unmarked",
        "boolean",
        "extra",
        "probe",
        "stored",
        "models",
        "cache",
        "changed_wav",
        "frames",
        "id",
        "counter",
        "guard",
        "bank",
        "symlink",
    ],
)
def test_damaged_evidence_rejected_even_with_fresh_external_hashes(bank, fault):
    s = bank()
    side = s.reports["subordinate"]
    event = s.events["subordinate"]
    if fault == "header":
        event["unexpected"] = 1
    elif fault == "sidecar":
        side["schema"] = "unknown"
    elif fault == "policy":
        side["policy"]["probe_delay_ms"] = 640
    elif fault == "threshold":
        side["policy"]["threshold"] = 0.4
    elif fault == "settle":
        side["policy"]["settle_ms"] = 720
    elif fault == "latency":
        event["trace"][1][2] = -1.0
    elif fault == "not_read":
        side["mode"] = "write"
    elif fault == "unmarked":
        del side["policy"]["probe_subordinate"]
    elif fault == "boolean":
        side["policy"]["probe_subordinate"] = 1
    elif fault == "extra":
        s.reports["h90"]["policy"]["probe_subordinate"] = False
    elif fault == "probe":
        side["requested"]["probe"][0] = "5" * 64
    elif fault == "stored":
        side["stored"]["probe"] = None
    elif fault == "models":
        side["requested"]["vad"] = "6" * 64
    elif fault == "cache":
        side["cache_sha256"] = "9" * 64
    elif fault == "changed_wav":
        s.wav.write_bytes(b"broken")
    elif fault == "frames":
        event["trace"].pop()
    elif fault == "id":
        event["id"] = "guard-0-000-0"
    elif fault == "counter":
        event["detected"] = True
    elif fault == "guard":
        event["clips"][0]["leading_speech_cut"] = 0
    elif fault == "bank":
        (s.bank / "manifest.jsonl").write_text("{}")
    elif fault == "symlink":
        original = s.wav.rename(s.wav.with_suffix(".source"))
        s.wav.symlink_to(original)
    invoke(s, 2)


def test_swapping_the_roles_of_identically_configured_heads_fails(bank):
    s = bank()
    args = prepare(s)
    args[7:10], args[11:14] = args[11:14], args[7:10]
    invoke(s, 2, args)


def test_recheck_pins_after_processing_and_before_publishing(bank, monkeypatch):
    s = bank()
    args = prepare(s)
    compare = lab.compare

    def change(*a):
        result = compare(*a)
        with Path(args[11] + ".cache.json").open("ab") as f:
            f.write(b" ")
        return result

    monkeypatch.setattr(lab, "compare", change)
    assert invoke(s, 2, args)["error"] == "invalid_pin"


def test_same_clips_in_another_order_are_not_conserved(bank):
    s = bank()
    ordinary(s)
    for method in ("current", "subordinate"):
        e = s.events[method]
        e["clips"].append(clip())
        e.update(detected=2, selected=2)
    s.events["subordinate"]["clips"].reverse()
    result, row = invoke(s, 3)
    assert (
        result["ordinary_changed_entries"] == 1
        and "multiple_publications" in row["issues"]
    )


def test_existing_clip_cannot_disappear(bank):
    s = bank()
    ordinary(s)
    s.events["subordinate"].update(clips=[], detected=0, selected=0)
    report, row = invoke(s, 3)
    assert report["ordinary_changed_entries"] == 1
    assert "unexpected_counters" in row["issues"]


def test_an_unexpected_drop_is_visible_and_distinct_from_a_missed_prediction(bank):
    s = bank()
    s.events["subordinate"].update(clips=[], dropped=1)
    report, row = invoke(s, 3, causal=True)
    assert report["prediction"]["prediction_only"] == 1
    assert (
        report["dropped_by_method"]["subordinate"] == 1 and "new_drop" in row["issues"]
    )


def test_an_unpublished_forecast_is_not_an_unexpected_new_effect(bank):
    s = bank()
    s.events["subordinate"] = deepcopy(s.events["current"])
    report, row = invoke(s, causal=True)
    assert report["prediction"]["prediction_only"] == 1
    assert not row["issues"] and not row["verified_extra"]


def test_predicted_status_never_authorizes_a_different_h90_clip(bank):
    s = bank()
    s.events["subordinate"]["clips"][0]["shadow"] = "different"
    _, row = invoke(s, 3, causal=True)
    assert row["predicted"] and "not_first_h90_clip" in row["issues"]


@pytest.mark.parametrize(
    "fault",
    ["event", "label", "tail", "end", "conditional", "other_bank", "publication"],
)
def test_prediction_must_belong_to_the_exact_input_pair(bank, fault):
    s = bank()
    args = prepare(s, causal=True)
    p = Path(args[15])
    row = exp.read_json(p)
    if fault == "event":
        row["h90"]["event_sha256"] = "f" * 64
    elif fault == "label":
        row["request"] = False
    elif fault == "tail":
        row["audit"]["terminal_tail"] = "unknown"
    elif fault == "end":
        row["resolution"]["frame"] = 79
    elif fault == "conditional":
        row["audit"]["conditional"] = 1
    elif fault == "other_bank":
        row["sha256"] = "a" * 64
    elif fault == "publication":
        row["current"]["publications"] = 1
    fake.write(p, row)
    args[16] = exp.digest(p)
    invoke(s, 2, args)


def test_extra_unpredicted_by_the_acoustic_run_blocks_with_evidence(bank):
    s = bank()
    args = prepare(s, causal=True)
    p = Path(args[15])
    row = exp.read_json(p)
    row["resolution"].update(reason="no_prior_vad", frame=24, endpoint=None)
    row["audit"].update(conditional=False, terminal_tail=None)
    fake.write(p, row)
    args[16] = exp.digest(p)
    result, detail = invoke(s, 3, args)
    assert detail["issues"] == ["not_predicted"]
    assert result["prediction"]["native_only"] == 1


def test_an_extra_on_top_of_a_preserved_ordinary_clip_is_counted_and_blocked(bank):
    s = bank()
    ordinary(s)
    e = s.events["subordinate"]
    e["clips"].append(clip())
    e.update(detected=2, selected=2)
    totals, row = invoke(s, 3)
    assert totals["new_publications"] == 1 and row["new_publication"]
    assert totals["verified_extras"]["total"] == 0
    assert "multiple_publications" in row["issues"]


@pytest.mark.parametrize(
    "key,value",
    [("reason", "experimental_channel"), ("first_probe", 23), ("frame", True)],
)
def test_claimed_causal_resolution_cannot_be_retimed_or_renamed(bank, key, value):
    s = bank()
    args = prepare(s, causal=True)
    p = Path(args[15])
    row = exp.read_json(p)
    row["resolution"][key] = value
    if key == "reason":
        row["audit"]["conditional"] = False
    fake.write(p, row)
    args[16] = exp.digest(p)
    invoke(s, 2, args)
