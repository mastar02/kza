"""Counterfactual acoustic policy, with synthetic rebind and mock receipt fixtures."""

import json
import struct
import wave
from pathlib import Path

import experiment as exp
import measure
import name_cover as lab
import pytest
import rebind_reads as binder
import test_experiment as fake
import test_rebind_reads as fixture

cli = fake.cli
archive = fixture.archive
N = 96
FRAME = 1280
TRIGGER = 32


def event(h90=False, delay=8):
    trace = [[0.15, 0.25, 1.5] for _ in range(N)]
    if h90:
        trace[TRIGGER - delay][1] = binder.PROBE_MIN
    clip = dict(
        start=8 * FRAME,
        end=55 * FRAME,
        kind=5,
        score=binder.PROBE_MIN,
        rms=0.1,
        solo=True,
        shadow="synthetic",
        shadow_ms=20,
        leading_speech_cut=False,
        command_tail="quiet",
    )
    return dict(
        peak=0.15,
        secondary=binder.PROBE_MIN if h90 else 0.25,
        max_wake_ms=1.5,
        threshold=binder.THRESHOLD,
        frames=N,
        trace=trace,
        detected=int(h90),
        selected=int(h90),
        dropped=0,
        guard=0,
        no_speech=0,
        incomplete=0,
        clips=[clip] if h90 else [],
    )


def choose(cur, h90):
    return lab.choose(lab.Acoustic.from_event(cur), lab.Acoustic.from_event(h90))


@pytest.mark.parametrize("delay", [2, 3, 8, 10, 11])
def test_only_the_first_crossing_inside_the_live_wait_can_explain_the_score(delay):
    cur, h90 = event(), event(True, delay)
    assert choose(cur, h90) == ("added" if 3 <= delay <= 10 else "unanchored_probe")
    h90["trace"][TRIGGER - 14][1] = binder.PROBE_MIN
    assert choose(cur, h90) == "unanchored_probe"


@pytest.mark.parametrize("frame", [0, 24, 32, 54, 55, 95])
@pytest.mark.parametrize(
    "lane,score,reason",
    [(0, binder.THRESHOLD, "primary_crossing"), (1, lab.BANK_MIN, "bank_crossing")],
)
def test_any_habitual_hit_blocks_even_before_after_or_hidden_by_higher_probe(
    frame, lane, score, reason
):
    cur, h90 = event(), event(True)
    cur["trace"][frame][lane] = score
    h90["trace"][frame][lane] = max(h90["trace"][frame][lane], score)
    assert choose(cur, h90) == reason


def test_delayed_high_value_never_upgrades_a_low_existing_secondary():
    cur = event(True)
    cur["trace"][24][1] = cur["clips"][0]["score"] = 0.56
    h90 = event(True)
    h90["trace"][24][1] = 0.56
    h90["trace"][32][1] = 0.96
    h90["clips"][0]["score"] = 0.96
    assert choose(cur, h90) == "bank_crossing"
    assert cur["clips"][0]["score"] == 0.56


@pytest.mark.parametrize("counter", lab.COUNTERS)
def test_empty_publication_never_erases_prior_activity_or_veto(counter):
    cur, h90 = event(), event(True)
    cur[counter] = 1
    assert choose(cur, h90) == "current_activity"
    h90[counter] += 1
    assert choose(event(), h90) != "added"


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", 1),
        ("solo", False),
        ("command_tail", "unknown"),
        ("command_tail", "continued"),
        ("leading_speech_cut", True),
        ("start", FRAME + 1),
        ("start", 0),
        ("end", 9 * FRAME),
        ("score", 0.96),
    ],
)
def test_no_borrowing_unverifiable_crop_or_score(field, value):
    h90 = event(True)
    h90["clips"][0][field] = value
    assert choose(event(), h90) != "added"


def test_labels_text_timings_and_outcomes_cannot_choose_a_source():
    cur, h90 = event(), event(True)
    a, b = map(lab.Acoustic.from_event, (cur, h90))
    for ev in (cur, h90):
        ev.update(
            id="different", action=True, expected="off", admitted=True, text="different"
        )
        for clip in ev["clips"]:
            clip.update(shadow="", shadow_ms=999999)
        for t in ev["trace"]:
            t[2] = 100000.0
    assert a == lab.Acoustic.from_event(cur) and b == lab.Acoustic.from_event(h90)
    assert choose(cur, h90) == "added"


@pytest.mark.parametrize(
    "lane,score", [(0, 0.16), (1, 0.4), (1, 0.0), (0, float("nan")), (1, True)]
)
def test_mismatched_vectors_fail_instead_of_favoring_either_source(lane, score):
    h90 = event(True)
    h90["trace"][0][lane] = score
    with pytest.raises(exp.Invalid):
        choose(event(), h90)


@pytest.fixture
def pair(archive, cli, monkeypatch):
    # Reuse the native/cache/rebind fixtures. Longer synthetic silence allows
    # one full 24-frame prefix and the separate post-endpoint observation.
    make_bank = fake.bank
    run_native = cli.run
    monkeypatch.setattr(lab, "REBIND_SOURCE", fake.HEAD)

    def long_bank(*args):
        bank = make_bank(*args)
        path = next(bank.glob("*.wav"))
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(bytes(N * FRAME * 2))
        manifest = bank / "manifest.jsonl"
        fake.write(
            manifest,
            exp.read_json(manifest)
            | {"samples": N * FRAME, "sha256": exp.digest(path)},
        )
        return bank

    def native(*opts, **kwargs):
        prior = cli.mutate

        def mutate(stage):
            prior(stage)
            if stage == "synthetic_capture":
                path = cli.index.with_name("capture.jsonl")
                data = event("--probe" in opts and not cli.silent)
                for clip in data["clips"]:
                    del clip["command_tail"]
                fake.write(path, exp.read_json(path) | data)

        cli.mutate = mutate
        return run_native(*opts, **kwargs)

    monkeypatch.setattr(fake, "bank", long_bank)
    monkeypatch.setattr(cli, "run", native)

    def create(split="tune", *, silent=False, unsafe=False):
        argv = []
        for name in lab.SOURCE_NAMES:
            probe = name == "h90" and not silent
            state = archive(split, probe=name == "h90", silent=not probe)
            state.report.update(frames=N, recorded_wake_sum_ms=1.5 * N)
            for clip in state.events[0]["clips"]:
                clip["command_tail"] = "quiet"
            fixture.run(state)
            receipt = state.output / "mock.jsonl"
            reads = state.output / "reads.jsonl"
            state.unsafe = unsafe and probe
            fake.cargo(
                "synthetic_voice_decisions",
                {"DECISIONS": reads, "RECEIPTS": receipt, "CONCURRENCY": 1},
                state,
            )
            state.unsafe = False
            results = measure.rows_by_clip(receipt)
            for row in results.values():
                row.update(command_tail="quiet", tail_checked=bool(row["posts"]))
            fake.write(receipt, *results.values())
            parent = cli.root / name
            parent.mkdir()
            paths = [state.index, state.capture, state.output / "rebind.json", receipt]
            moved = [parent / p.relative_to(cli.root) for p in paths]
            for p in (state.index.parent, state.capture, state.sidecar, state.output):
                p.rename(parent / p.name)
            if name == "current":
                state.bank.rename(parent / split)
            argv.extend(
                [
                    "--" + name,
                    *moved[:3],
                    exp.digest(moved[2]),
                    moved[3],
                    exp.digest(moved[3]),
                ]
            )
        cli.args = list(map(str, [cli.bank, cli.root / "derived", *argv]))
        cli.calls.clear()
        return cli

    return create


def invoke(state, status=0):
    result = lab.main(state.args)
    output = Path(state.args[1])
    report = exp.read_json(output / "run.json")
    assert result == status, report
    assert not state.calls
    assert report["production_authorized_by_report"] is False
    assert (
        report["timings_measured"]
        is report["asr_measured"]
        is report["native_capture"]
        is False
    )
    assert output.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in output.iterdir())
    if status:
        assert report["state"] == "error" and "result" not in report
        assert [p.name for p in output.iterdir()] == ["run.json"]
        return report
    assert report["state"] == "complete" and report["cases_sha256"] == exp.digest(
        output / "cases.jsonl"
    )
    assert report["protocol_sha256"] == lab.fingerprint(report["protocol"])
    return report


def test_cli_adds_only_eligible_coverage_without_a_new_asr_or_mock_call(pair):
    s = pair()
    report = invoke(s)
    scenario = exp.read_json(s.root / "derived" / "cases.jsonl")
    assert scenario["current"]["publications"] == 0
    assert scenario["chosen"] == "h90" and scenario["derived"] == scenario["h90"]
    assert scenario["reason"] == "added" and scenario["derived"]["correct"]
    assert report["result"]["transitions"]["derived"]["correct"] == {
        "gained": 1,
        "lost": 0,
    }
    assert report["result"]["derived"]["complete_first_attempt"] == measure.rate(1, 1)
    assert report["result"]["current"]["complete_first_attempt"] == measure.rate(0, 1)
    assert "synthetic" not in json.dumps(scenario) and "latency_ms" not in json.dumps(
        report
    )


def test_no_clip_preserves_the_full_denominator(pair):
    s = pair("holdout", silent=True)
    report = invoke(s)["result"]
    assert report["derived"] == report["current"] == report["h90"]
    assert report["derived"]["missed_requests"] == 1
    assert report["reasons"] == {"no_probe_crossing": 1}
    assert report["added_only"]["entries"] == 0


def test_a_wrong_effect_by_the_candidate_is_visible_even_if_the_control_was_rejected(
    pair,
):
    s = pair("guard", unsafe=True)
    report = invoke(s)["result"]
    assert report["reasons"] == {"added": 1}
    assert report["derived"]["unsafe"] == report["h90"]["unsafe"] == 1
    assert report["derived"]["negative_admissions"] == measure.rate(0, 1)
    assert report["transitions"]["derived"]["unsafe"] == {"gained": 1, "lost": 0}


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_in_flight", None),
        ("max_in_flight", 2),
        ("concurrency", 2),
        ("suggestion", "turn_off"),
        ("input_sha256", [0] * 32),
        ("tail_checked", None),
        ("command_tail", "continued"),
        ("missing_read", True),
    ],
)
def test_receipt_content_is_checked_even_with_an_updated_pin(pair, field, value):
    s = pair()
    path = Path(s.args[14])
    row = exp.read_json(path)
    if value is None:
        del row[field]
    else:
        row[field] = value
    fake.write(path, row)
    s.args[15] = exp.digest(path)
    invoke(s, 2)


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "runner",
        "delay",
        "reads",
        "capture",
        "cache",
        "native",
        "receipt",
        "rebind",
        "wave",
        "swap_methods",
        "swap_receipts",
    ],
)
def test_evidence_is_not_interchangeable(pair, fault):
    s = pair()
    a = s.args
    path = Path(a[12])
    if fault in {"source", "runner", "delay"}:
        link = exp.read_json(path)
        if fault == "source":
            link["source"]["git"] = "b" * 40
        elif fault == "runner":
            link["source"]["runners"]["tests-v2/voice_lab/rebind_reads.py"] = "b" * 64
        else:
            link["policy"]["probe_delay_ms"] = 640
        fake.write(path, link)
        a[13] = exp.digest(path)
    elif fault == "swap_methods":
        a[3:9], a[10:16] = a[10:16], a[3:9]
    elif fault == "swap_receipts":
        a[14:16] = a[7:9]
    else:
        damaged = {
            "reads": path.with_name("reads.jsonl"),
            "capture": Path(a[11]),
            "cache": Path(a[11] + ".cache.json"),
            "native": Path(a[10]),
            "receipt": Path(a[14]),
            "rebind": path,
            "wave": next(s.bank.glob("*.wav")),
        }[fault]
        with damaged.open("ab") as f:
            f.write(b" ")
    invoke(s, 2)


def test_change_after_assessment_cannot_leave_a_completed_report(pair, monkeypatch):
    s = pair()
    assess = lab.assess

    def change(*a):
        result = assess(*a)
        with a[0].receipts.open("ab") as f:
            f.write(b"\n")
        return result

    monkeypatch.setattr(lab, "assess", change)
    assert invoke(s, 2)["error"] == "invalid_pin"


def test_report_pins_all_six_files_in_both_methods_and_will_not_overwrite_them(pair):
    s = pair()
    report = invoke(s)
    for offset, name in zip((3, 10), lab.SOURCE_NAMES, strict=True):
        native, capture, link, _, receipts, _ = s.args[offset : offset + 6]
        meta = report["protocol"][name]
        assert meta["rebind_git"] == fake.HEAD
        for key, path in {
            "native": Path(native),
            "capture": Path(capture),
            "cache_report": Path(capture + ".cache.json"),
            "rebind": Path(link),
            "reads": Path(link).with_name("reads.jsonl"),
            "receipts": Path(receipts),
        }.items():
            assert meta[key + "_sha256"] == exp.digest(path)
    assert lab.main(s.args) == 2
    assert exp.read_json(Path(s.args[1]) / "run.json") == report


def test_first_available_sample_cannot_anchor_the_prefix_independently():
    # With a peak at 18, fixing the opening at 24 from the crop alone gives
    # a plausible six-frame delay even without any evidence before the crop.
    h90 = event(True, TRIGGER - 18)
    h90["clips"][0]["start"] = 0
    assert choose(event(), h90) == "unanchored_probe"
    # One full preceding frame suffices to move off this boundary.
    h90["clips"][0]["start"] = FRAME
    assert choose(event(), h90) == "added"


@pytest.mark.parametrize(
    "lane,literal,reason",
    [
        (0, 0.4, "primary_crossing"),
        (1, 0.55, "bank_crossing"),
    ],
)
def test_short_decimal_and_native_f32_preserve_the_same_habitual_crossing(
    lane, literal, reason
):
    bits = struct.unpack("<I", struct.pack("<f", literal))[0]
    rounded = struct.unpack("<f", struct.pack("<I", bits))[0]
    below = struct.unpack("<f", struct.pack("<I", bits - 1))[0]
    assert rounded == (binder.THRESHOLD, lab.BANK_MIN)[lane]
    for score, expected in ((below, "added"), (literal, reason), (rounded, reason)):
        cur, h90 = event(), event(True)
        cur["trace"][5][lane] = h90["trace"][5][lane] = score
        assert choose(cur, h90) == expected


@pytest.mark.parametrize(
    "score", [False, True, -0.1, 1.01, float("nan"), float("inf"), -float("inf")]
)
@pytest.mark.parametrize("lane", [0, 1])
def test_invalid_or_boolean_probabilities_are_not_numbers(lane, score):
    cur, h90 = event(), event(True)
    cur["trace"][4][lane] = h90["trace"][4][lane] = score
    with pytest.raises(exp.Invalid, match="invalid_capture"):
        choose(cur, h90)


def test_f32_rounding_for_a_veto_does_not_repair_different_traces():
    cur, h90 = event(), event(True)
    cur["trace"][5][0] = 0.4
    h90["trace"][5][0] = binder.THRESHOLD
    with pytest.raises(exp.Invalid, match="incompatible_trace"):
        choose(cur, h90)


def test_invalid_control_cannot_remove_a_query_from_the_denominator(tmp_path):
    bank = fake.bank(tmp_path / "guard", "guard")
    row = exp.read_json(bank / "manifest.jsonl")
    measure.check_case(row["id"], row)
    assert row["request"] is row["action"] is False
    with pytest.raises(ValueError, match="invalid synthetic manifest"):
        measure.check_case(row["id"], row | {"action": True})


def test_the_selector_is_covered_by_the_clean_checkout_requirement(pair, monkeypatch):
    s = pair()

    def git(cmd):
        if "rev-parse" in cmd:
            return fake.HEAD
        assert cmd == ["git", "status", "--porcelain", "--untracked-files=all"]
        return " M tests-v2/voice_lab/name_cover.py"

    monkeypatch.setattr(exp, "version", git)
    assert invoke(s, 2)["error"] == "dirty_checkout"
