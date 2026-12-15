"""Synthetic markers, no inference. Exercise the real CLI and evidence binding."""

import json
import struct
import wave
from pathlib import Path

import causal_cover_cache as cache
import experiment as exp
import flow_pairs as lab
import flow_pairs_analysis as analysis
import flow_pairs_bank as bank
import flow_pairs_inputs as inputs
import flow_pairs_score as scoring
import pytest
import recognize
import test_bridge_proof as fixture
import test_experiment as fake
import test_flow_pairs as generator

pair = generator.pair
F = bank.FRAME
ZONES = [dict(onset=12, end=22, request=True), dict(onset=33, end=55, request=False)]


def clip(a, b, **fields):
    return fixture.clip() | dict(start=a, end=b) | fields


def score(*clips, zones=ZONES, **changes):
    event = dict.fromkeys(scoring.COUNTERS, 0)
    event.update(clips=clips, selected=len(clips), detected=len(clips))
    return scoring.score(event | changes, zones)


def test_half_open_boundaries_and_duplicate_taints_the_whole_position():
    assert score(clip(22, 33))["clips"][0]["shape"] == "outside"
    assert score(clip(21, 33))["clips"][0]["overlap"] == [1, 0]
    assert score(clip(21, 33))["positions"]["first"]["status"] == "partial"
    both = score(clip(11, 34))
    assert both["positions"]["second"]["exposed"]
    assert both["positions"]["first"]["status"] == "mixed"
    assert both["clips"][0]["overlap"] == [10, 1]
    ordinary = score(clip(12, 33))
    assert ordinary["positions"]["first"]["whole"]
    double = score(clip(12, 33), clip(21, 22))
    assert double["positions"]["first"]["status"] == "duplicate"
    delta = scoring.contrast(ordinary, double, same_wave=True)
    assert delta["first"]["new_duplicate"] and delta["first"]["lost"]
    assert not delta["changed_ordinary"]
    mix = scoring.contrast(ordinary, both, same_wave=True)
    assert mix["new_mixed"] == mix["unmatched"] == 1
    assert mix["first"]["lost"] and mix["second"]["new_exposure"]


def test_flagged_clips_and_unknown_drop_have_no_inferred_cause_or_position():
    bad = score(
        clip(10, 22, command_tail="unknown", shadow=" ", leading_speech_cut=True),
        clip(33, 55, kind=1, shadow="", solo=False, command_tail="continued"),
        detected=4,
        selected=3,
        dropped=1,
        no_speech=1,
    )
    assert bad["unresolved_selection"] and bad["unlocated_outcome"]
    first, second = bad["clips"]
    assert first["cut"] and first["unknown"] and first["unverified"]
    assert second["continued"] and not second["unverified"] and second["contested"]
    assert all(
        p["whole"] and not p["unflagged_whole"] for p in bad["positions"].values()
    )
    assert all("dropped" not in p for p in bad["positions"].values())
    idle = score()
    assert not idle["unresolved_selection"] and not idle["unlocated_outcome"]
    assert score(detected=1, dropped=1)["unlocated_outcome"]


def test_preserve_order_and_counters_and_exclude_only_verifier_time():
    a, b = clip(11, 22), clip(34, 53)
    old = score(a, b)

    def diff(*items):
        return scoring.contrast(old, score(*items), same_wave=True)

    assert not diff(a | {"shadow_ms": 999}, clip(22, 33), b)["changed_ordinary"]
    assert diff(a | {"shadow": "changed"}, b)["missing_ordinary"] == 1
    assert diff(a | {"command_tail": "unknown"}, b)["unmatched_flagged"] == 1
    assert diff(b, a)["changed_ordinary"] and not diff(b, a)["missing_ordinary"]
    assert scoring.contrast(score(a, a), score(a), same_wave=True)["changed_ordinary"]


def test_ambiguous_aligned_match_rejected_including_a_partial_last_frame():
    block = b"\001\000" * F
    remainder = b"\002\000" * F
    pcm = block + remainder + block + remainder
    with pytest.raises(exp.Invalid, match="ambiguous_clip_location"):
        inputs.unique(pcm, clip(0, F + 1))
    inputs.unique(pcm, clip(F, 2 * F + 1))
    with pytest.raises(exp.Invalid, match="ambiguous_clip_location"):
        inputs.unique(pcm, clip(1, F + 2))


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def wave_record(root, case):
    frames = []
    with wave.open(str(root / (case["id"] + ".wav")), "rb") as audio:
        for _ in range(case["samples"] // F):
            samples = cache.S16.unpack(audio.readframes(F))
            frames.append(cache.PCM.pack(*(v / 32768 for v in samples)))
    return dict(
        signal=dict(
            id=case["id"],
            wav=case["sha256"],
            pcm=bank.digest(b"".join(frames)),
            frames=[bank.digest(f) for f in frames],
        ),
        scores=[
            dict(
                primary=bits(0.6),
                bank=bits(0.25),
                probe=bits(0.1),
                vad=bits(0.8),
                native_wake_ms=bits(1.5),
            )
            for _ in frames
        ],
    )


def native(case, label, name):
    event = fixture.capture(case, name)
    count = case["samples"] // F
    trace = [[0.6, 0.25, 1.5] for _ in range(count)]
    ordinary = clip(29 * F, 35 * F, kind=1, shadow="", shadow_ms=0, score=0.6)
    second = label["zones"][1]
    clips = [ordinary]
    if name == "h90" and label["gap_frames"] == 4:
        clips = [clip(29 * F, second["onset"] + 1)]
    if name == "subordinate" and label["gap_frames"] == 8:
        clips.append(clip(second["onset"] // F * F, second["end"]))
    if name == "current" and label["gap_frames"] == 24:
        clips = []
    event.update(
        frames=count,
        trace=trace,
        peak=0.6,
        secondary=0.25,
        max_wake_ms=1.5,
        clips=clips,
        detected=len(clips),
        selected=len(clips),
    )
    return event


@pytest.fixture
def setup(pair, monkeypatch, tmp_path):
    root, run, _ = generator.generate(tmp_path, pair)
    recipe = run["protocol"]
    monkeypatch.setattr(inputs, "MANIFEST", recipe["manifest_sha256"])
    monkeypatch.setattr(inputs, "ZONES", recipe["zones_sha256"])
    cases = recognize.indexed(root / "manifest.jsonl")
    labels = recognize.indexed(root / "zones.jsonl")
    reports = {
        k: fixture.sidecar(k, inputs.MANIFEST, recipe["frames"])
        for k in analysis.METHODS
    }
    record = dict(
        key=reports["h90"]["stored"],
        waves=[wave_record(root, c) for c in cases.values()],
    )
    events = {
        k: [native(c, labels[c["id"]], k) for c in cases.values()] for k in reports
    }

    def write(*, writer=False, fault=None):
        if writer:
            reports["h90"].update(
                mode="write", trace_wake_timing="native_ms", replay_lookup_sum_ms=None
            )
        if fault:
            fault(events, reports, record)
        archive = tmp_path / "synthetic.cache"
        payload = json.dumps(record, separators=(",", ":")).encode()
        fake.write(archive, dict(bank=record, sha256=bank.digest(payload)))
        args = [
            "analyze",
            tmp_path / "results",
            "--tune",
            pair[0],
            "--guard",
            pair[1],
            "--bank",
            root,
            exp.digest(root / "run.json"),
            "--cache",
            archive,
            exp.digest(archive),
        ]
        for k, side in reports.items():
            path = tmp_path / (k + ".jsonl")
            report = Path(str(path) + ".cache.json")
            fake.write(path, *events[k])
            side.update(
                cases=bank.TOTAL,
                cache_sha256=exp.digest(archive),
                capture_sha256=exp.digest(path),
                recorded_wake_sum_ms=recipe["frames"] * 1.5,
            )
            fake.write(report, side)
            args.extend(["--" + k, path, exp.digest(path), exp.digest(report)])
        return list(map(str, args))

    return write


@pytest.mark.parametrize("writer", [False, True])
def test_cli_reports_by_position_and_pairs_same_gap_and_long_reference(setup, writer):
    args = setup(writer=writer)
    target = Path(args[1])
    status = lab.main(args)
    result = exp.read_json(target / "run.json")
    assert status == 0 and result["state"] == "complete", result
    assert (
        result["production_authorized_by_report"] is False
        and result["actions_measured"] is False
    )
    assert result["protocol_sha256"] == analysis.fingerprint(result["protocol"])
    cases = target / "cases.jsonl"
    assert result["cases_sha256"] == exp.digest(cases)
    assert all("private synthetic" not in p.read_text() for p in target.iterdir())
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in target.iterdir())
    rows = recognize.indexed(cases)
    by_gap = result["result"]["by_gap"]
    assert len(rows) == 5 and set(by_gap) == set(map(str, bank.GAPS))
    allrows = result["result"]["overall"]
    assert allrows["methods"]["current"]["first"]["whole"] == 4
    assert allrows["methods"]["h90"]["shapes"]["mixed"] == 1
    assert allrows["methods"]["subordinate"]["second"]["exposed"] == 1
    assert allrows["versus_current"]["subordinate"]["counterexample"]
    assert allrows["versus_current"]["subordinate"]["second"]["new_exposure"] == 1
    assert allrows["versus_current"]["h90"]["first"]["lost"] == 1
    assert allrows["versus_current"]["h90"]["first"]["gained"] == 1
    assert allrows["versus_long"]["current"]["first"]["lost"] == 1
    assert by_gap["24"]["versus_long"]["current"]["first"]["lost"] == 1
    assert by_gap["96"]["versus_long"]["current"]["wavs"] == 0
    assert allrows["versus_long"]["current"]["wavs"] == 4
    assert allrows["versus_current"]["subordinate"]["changed_ordinary"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        lambda events, reports, record: events["current"].reverse(),
        lambda events, reports, record: events["subordinate"][0]["trace"][
            0
        ].__setitem__(0, 0.5),
        lambda events, reports, record: reports["h90"]["policy"].update(probe_min=0.80),
        lambda events, reports, record: reports["subordinate"]["policy"].pop(
            "probe_subordinate"
        ),
        lambda events, reports, record: record["waves"][0]["scores"][0].update(
            native_wake_ms=bits(1.51)
        ),
        lambda events, reports, record: record["waves"][0]["scores"][0].update(
            probe=bits(1)
        ),
        lambda events, reports, record: record["waves"][0]["signal"].update(
            pcm="a" * 64
        ),
        lambda events, reports, record: reports["h90"]["requested"].update(bank=False),
    ],
)
def test_reject_incompatible_proofs_even_with_new_external_pins(setup, fault):
    args = setup(fault=fault)
    assert lab.main(args) == 2
    assert not (Path(args[1]) / "cases.jsonl").exists()
    assert "result" not in exp.read_json(Path(args[1]) / "run.json")


def test_refuse_external_pin_substitution(setup):
    args = setup()
    args[-1] = "0" * 64
    assert lab.main(args) == 2
    assert exp.read_json(Path(args[1]) / "run.json")["error"] == "invalid_pin"


def test_two_orders_are_not_duplicates_and_a_control_first_counts_even_when_partial():
    req = [z | dict(request=True) for z in ZONES]
    a = clip(12, 22)
    b = clip(33, 55)
    rr = score(a, b, zones=req)
    control_first = score(
        clip(21, 22), b, zones=[ZONES[0] | dict(request=False), req[1]]
    )
    rows = [dict(methods=dict(current=record)) for record in (rr, control_first)]
    totals = analysis.method(rows, "current")
    assert totals["two_requests"] == totals["both_whole"] == 1
    assert totals["first"]["exposed"] == totals["first"]["controls"] == 1
    assert totals["first"]["duplicates"] == totals["second"]["duplicates"] == 0
    assert totals["second"]["whole"] == 2
    assert totals["shapes"] == dict(whole=3, partial=1, mixed=0, outside=0)
    one = score(a, zones=req)
    contrast = scoring.contrast(rr, one, same_wave=False)
    assert not contrast["first"]["lost"] and contrast["second"]["lost"]
    assert "changed_ordinary" not in contrast


def test_signature_can_change_despite_identical_waveform_and_order():
    a, b = clip(12, 22), clip(33, 55)
    new = score(a, b | dict(score=0.7))
    change = scoring.contrast(score(a, b), new, same_wave=True)
    assert change["changed_ordinary"] and change["missing_ordinary"] == 1
    assert not change["first"]["lost"] and not change["second"]["new_exposure"]
    altered = analysis.differences(
        [dict(versus_current=dict(subordinate=change))], "versus_current", "subordinate"
    )
    assert altered["counterexample"]


def test_no_published_record_if_derived_bank_changed_even_with_original_run(setup):
    args = setup()
    root = Path(args[args.index("--bank") + 1])
    wavefile = next(root.glob("*.wav"))
    wavefile.write_bytes(wavefile.read_bytes() + b" ")
    assert lab.main(args) == 2
    target = Path(args[1])
    assert exp.read_json(target / "run.json")["error"] == "pair_mismatch"
    assert not (target / "cases.jsonl").exists()
