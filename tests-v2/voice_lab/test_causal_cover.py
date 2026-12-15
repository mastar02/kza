"""End-to-end synthetic archives, simulated receipts and prefix invariance."""

import hashlib
import json
import struct
import wave
from pathlib import Path
from types import SimpleNamespace

import causal_cover as lab
import experiment as exp
import pytest
import test_experiment as fake
import test_name_cover as fixture
import test_rebind_reads as rebind

cli = fixture.cli
archive = fixture.archive
pair = fixture.pair
N = fixture.N
S = fixture.FRAME


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@pytest.fixture
def run(pair, monkeypatch):
    original = rebind.run
    linked = fixture.event
    write = wave.Wave_write.writeframes

    def create(
        *,
        split="tune",
        silent=False,
        unsafe=False,
        cache=True,
        tail="quiet",
        fault=None,
        rival=None,
    ):
        samples = [1024 if 14 <= i <= 41 else 10 for i in range(N)]
        if fault == "blank":
            samples[-20] = 0
        if fault == "continuation":
            samples[55] = samples[56] = 1024

        def sound(out, data):
            if len(data) == N * S * 2:
                data = b"".join(struct.pack("<h", x) * S for x in samples)
            write(out, data)

        def native(probe):
            e = linked(probe)
            if fault == "contested" and probe:
                e["clips"][0]["solo"] = False
            if rival:
                e["trace"][79][0] = e["peak"] = 0.6
                if rival == "publish" and not probe:
                    e.update(
                        detected=1,
                        selected=1,
                        clips=[
                            linked(True)["clips"][0]
                            | {
                                "kind": 1,
                                "score": 0.6,
                                "start": 45 * S,
                                "end": 94 * S,
                                "shadow": "",
                            }
                        ],
                    )
            return e

        def bind(s):
            if s.report["requested"]["probe"] is not None:
                ev = s.events[0]
                if ev["clips"]:
                    ev["clips"][0]["command_tail"] = tail
                pcm = [struct.pack("<f", x / 32768) * S for x in samples]
                signal = dict(
                    id=ev["id"],
                    wav=ev["sha256"],
                    pcm=digest(b"".join(pcm)),
                    frames=list(map(digest, pcm)),
                )
                scores = [
                    dict(
                        vad=bits(0.8 if 14 <= i <= 41 else 0.1),
                        primary=bits(p),
                        bank=bits(0.25),
                        probe=bits(b if b > 0.25 else 0.0),
                        native_wake_ms=bits(1.5),
                    )
                    for i, (p, b, _) in enumerate(ev["trace"])
                ]
                if fault == "frame":
                    signal["frames"][0] = "a" * 64
                if fault == "pcm":
                    signal["pcm"] = "a" * 64
                if fault == "probability":
                    scores[0]["vad"] = bits(float("nan"))
                if fault == "boolean":
                    scores[0]["vad"] = True
                if fault == "trace":
                    scores[0]["bank"] = bits(0.15)
                if fault == "delay":
                    scores[13]["vad"] = bits(0.9)
                if fault == "shift":
                    scores[24]["probe"], scores[25]["probe"] = (
                        scores[25]["probe"],
                        scores[24]["probe"],
                    )
                if fault == "continuation":
                    scores[55]["vad"] = scores[56]["vad"] = bits(0.9)
                record = dict(
                    key=s.report["stored"], waves=[dict(signal=signal, scores=scores)]
                )
                if fault == "key":
                    record["key"] = record["key"] | dict(frame=640)
                raw = json.dumps(record, separators=(",", ":")).encode()
                sha = digest(raw) if fault != "envelope" else "a" * 64
                s.cachefile = s.root / "signals.json"
                fake.write(s.cachefile, dict(sha256=sha, bank=record))
                s.report["cache_sha256"] = exp.digest(s.cachefile)
            return original(s)

        monkeypatch.setattr(fixture, "event", native)
        monkeypatch.setattr(wave.Wave_write, "writeframes", sound)
        monkeypatch.setattr(rebind, "run", bind)
        s = pair(split, silent=silent, unsafe=unsafe)
        if tail != "quiet":
            path = Path(s.args[14])
            row = exp.read_json(path)
            fake.write(path, row | {"command_tail": tail})
            s.args[15] = exp.digest(path)
        if cache:
            s.args.extend(["--cache", str(s.cachefile), exp.digest(s.cachefile)])
        return s

    return create


def invoke(s, code=0):
    result = lab.main(s.args)
    output = Path(s.args[1])
    summary = exp.read_json(output / "run.json")
    assert result == code, summary
    assert not s.calls
    assert output.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in output.iterdir())
    assert (
        summary["asr_measured"]
        is summary["timings_measured"]
        is summary["native_capture"]
        is summary["verifier_availability_known"]
        is summary["production_authorized_by_report"]
        is False
    )
    if code:
        assert summary["state"] == "error" and not (output / "cases.jsonl").exists()
        return summary
    assert summary["state"] == "complete"
    assert summary["protocol_sha256"] == lab.base.fingerprint(summary["protocol"])
    assert summary["cases_sha256"] == exp.digest(output / "cases.jsonl")
    row = exp.read_json(output / "cases.jsonl")
    assert summary["protocol"]["resolution_sha256"] == lab.base.fingerprint(
        {row["id"]: row["resolution"]}
    )
    assert "synthetic" not in json.dumps(row)
    return summary, row


@pytest.mark.parametrize("cache", [False, True])
def test_no_future_crossing_retroactively_changes_the_choice(run, cache):
    report, row = invoke(run(cache=cache, rival="cross"))
    assert report["protocol"]["mode"] == (
        "reconstructed_vad" if cache else "conditional_terminal_only"
    )
    assert row["resolution"] == dict(
        reason="quiet_prefix" if cache else "needs_terminal_certificate",
        first_probe=24,
        endpoint=54,
        frame=78,
    )
    assert row["audit"]["future_crossings"] == {"primary": [79], "bank": []}
    assert row["audit"]["ordinary_collision"]
    assert row["conditional_gain"] and not row["both_would_post"]
    assert report["result"]["conditional"]["unique_gain"] == 1
    assert report["result"]["retrospective_risk"]["gains_in_collision"] == 1


def test_a_later_customary_publication_does_not_count_the_same_success_twice(run):
    report, row = invoke(run(rival="publish"))
    assert row["resolution"]["reason"] == "quiet_prefix"
    assert row["audit"]["sample_overlap"]
    assert (
        row["both_would_post"]
        and row["reserved"]["correct"]
        and row["current"]["correct"]
    )
    assert not row["conditional_gain"]
    assert report["result"]["retrospective_risk"]["both_would_publish"] == 1
    assert report["result"]["conditional"]["already_correct"] == 1


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("tail", ["unknown", "continued"])
def test_absent_terminal_proof_never_qualifies_an_otherwise_complete_opportunity(
    run, cache, tail
):
    report, row = invoke(run(cache=cache, tail=tail))
    assert row["resolution"]["reason"] == (
        "quiet_prefix" if cache else "needs_terminal_certificate"
    )
    assert not row["audit"]["conditional"] and not row["conditional_gain"]
    assert report["result"]["conditional"]["eligible"] == 0
    assert report["result"]["retrospective_risk"]["terminal_mismatch"] == int(cache)


def test_false_effect_visible_even_on_rejected_control(run):
    report, row = invoke(run(split="guard", unsafe=True))
    assert not row["request"] and not row["reserved"]["admitted"]
    assert report["result"]["conditional"]["unsafe"] == 1


def test_missing_capture_stays_in_the_denominator(run):
    report, row = invoke(run(split="holdout", silent=True))
    assert row["resolution"]["reason"] == "no_probe"
    assert row["reserved"] is None and not row["conditional_gain"]
    assert report["result"]["current"]["complete_first_attempt"]["n"] == 1


@pytest.mark.parametrize(
    "fault",
    ["frame", "pcm", "probability", "boolean", "trace", "shift", "key", "envelope"],
)
def test_linked_cache_with_bad_contents_cannot_be_used(run, fault):
    invoke(run(fault=fault), 2)


@pytest.mark.parametrize("idx", [6, 8, 13, 15, 18])
def test_precommitted_input_fingerprints_are_required(run, idx):
    s = run()
    s.args[idx] = "f" * 64
    invoke(s, 2)


@pytest.mark.parametrize(
    "fault,reason", [("delay", "unanchored_probe"), ("blank", "digital_blank")]
)
def test_cached_frame_evidence_can_refute_the_terminal_result(run, fault, reason):
    report, row = invoke(run(fault=fault))
    assert row["resolution"]["reason"] == reason
    assert report["result"]["conditional"]["eligible"] == 0


@pytest.mark.parametrize("fault", ["blank", "continuation"])
def test_terminal_quiet_cannot_upgrade_an_invalid_acoustic_tail(run, fault):
    summary, row = invoke(run(fault=fault))
    assert row["audit"]["terminal_tail"] == "quiet"
    assert row["audit"]["terminal_mismatch"] and not row["audit"]["conditional"]
    assert summary["result"]["retrospective_risk"]["terminal_mismatch"] == 1


@pytest.mark.parametrize("tail", ["unknown", "continued", "quiet"])
def test_good_query_evidence_still_requires_a_quiet_tail(tail, monkeypatch, tmp_path):
    # Hold the downstream answer fixed to isolate the reporting policy.
    a, b = fixture.event(), fixture.event(True)
    b["clips"][0]["command_tail"] = tail
    key = "synthetic-query"
    a["sha256"] = b["sha256"] = "0" * 64
    current = SimpleNamespace(events={key: a}, receipts=tmp_path / "empty.jsonl")
    current.receipts.touch()
    h90 = SimpleNamespace(events={key: b})
    decisions = lab.resolve(current, h90, None)

    def score(arm, *_):
        return {
            key: dict(
                correct=arm is h90,
                duplicate=False,
                unsafe=False,
                post=False,
                admitted=arm is h90,
                publications=int(arm is h90),
            )
        }

    monkeypatch.setattr(lab.base, "assess", score)

    def first(arm, eligible):
        assert bool(eligible) is (tail == "quiet")
        return score(arm) if eligible else {}

    monkeypatch.setattr(lab.report, "score_first", first)
    cases = {key: dict(request=True, action=False, sha256="0" * 64)}
    rows = lab.report.rows(current, h90, cases, "", decisions)
    assert bool(rows[0]["reserved"]) is (tail == "quiet")
    assert rows[0]["conditional_gain"] is (tail == "quiet")
    assert lab.report.summarize(rows)["conditional"]["queries_gained"] == int(
        tail == "quiet"
    )


@pytest.mark.parametrize("fault", ["short_read", "bad_header", "early_eof"])
def test_failure_reading_an_already_verified_wave_leaves_only_an_error_report(
    run, monkeypatch, fault
):
    s = run()
    original = lab.cache.observe
    validations = 0
    validate = exp.validate_bank

    def check(*a, **kw):
        nonlocal validations
        evidence = validate(*a, **kw)
        validations += 1
        return evidence

    def broken(*_):
        if fault == "short_read":
            return b"\0\0"
        if fault == "bad_header":
            raise wave.Error("private diagnostic")
        raise EOFError("private diagnostic")

    def observe(*a):
        # Break only this second read, after the signed references and WAV
        # have been authenticated in both branches.
        assert validations >= 2
        with monkeypatch.context() as changes:
            if fault == "short_read":
                changes.setattr(wave.Wave_read, "readframes", broken)
            else:
                changes.setattr(wave, "open", broken)
            return original(*a)

    monkeypatch.setattr(exp, "validate_bank", check)
    monkeypatch.setattr(lab.cache, "observe", observe)
    failure = invoke(s, 2)
    assert "private diagnostic" not in json.dumps(failure)


@pytest.mark.parametrize("when", ["before", "after"])
def test_the_sidecar_is_pinned_both_before_and_after_scoring(run, monkeypatch, when):
    s = run()
    sidecar = Path(s.args[11] + ".cache.json")
    score = lab.report.rows

    def change():
        with sidecar.open("ab") as out:
            out.write(b" ")

    def mutate(*a):
        rows = score(*a)
        change()
        return rows

    if when == "before":
        change()
    else:
        monkeypatch.setattr(lab.report, "rows", mutate)
    assert invoke(s, 2)["error"] == "invalid_pin"


@pytest.mark.parametrize("position", [4, 7, 11, 14, 17])
def test_output_never_claims_a_missing_input_filename(run, position):
    s = run()
    destination = Path(s.args[1])
    s.args[position] = str(destination)
    assert lab.main(s.args) == 2
    assert not destination.exists()


def test_output_can_be_a_new_sibling_of_a_standalone_input_file(run):
    s = run()
    s.args[1] = str(Path(s.args[11]).with_name("new-analysis"))
    report, _ = invoke(s)
    assert report["result"]["conditional"]["unique_gain"] == 1


@pytest.mark.parametrize("tail", ["unknown", "continued"])
def test_rival_with_ineligible_tail_is_a_recorded_overlap_not_two_conditional_posts(
    run, tail
):
    report, row = invoke(run(rival="publish", tail=tail))
    risk = report["result"]["retrospective_risk"]
    assert report["result"]["conditional"]["eligible"] == 0
    assert risk["both_would_post"] == risk["both_would_publish"] == 0
    assert row["reserved"] is None and not row["both_would_post"]
    assert risk["terminal_tail"] == {tail: 1}
    assert row["audit"]["ordinary_collision"] and row["audit"]["sample_overlap"]
    assert row["audit"]["excluded_both_posted"] and risk["excluded_both_posted"] == 1
    assert row["h90"]["unsafe"] and row["current"]["correct"]


def test_unverified_reservation_never_scores_but_keeps_later_rival_evidence(run):
    report, row = invoke(run(rival="publish", fault="contested"))
    assert row["audit"]["terminal_tail"] == "quiet"
    assert not row["audit"]["conditional"] and row["reserved"] is None
    assert row["audit"]["ordinary_collision"] and row["audit"]["excluded_both_posted"]
    assert report["result"]["retrospective_risk"]["both_would_post"] == 0
