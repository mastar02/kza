"""Synthetic in-memory PCM and small local files only."""

import io
import wave
from pathlib import Path

import numpy as np
import pytest

import quiet_replay as r
from experiment import Invalid


def test_round_trip_extremes_and_rms():
    x = np.resize(np.array([-32768, -1, 0, 32767], dtype="<i2"), r.FRAME)
    raw, rms = r.wave_bytes(x.astype(np.float32) / 32768)
    with wave.open(io.BytesIO(raw), "rb") as w:
        assert (
            w.getnchannels(),
            w.getsampwidth(),
            w.getframerate(),
            w.getnframes(),
        ) == (1, 2, 16000, r.FRAME)
        assert w.readframes(r.FRAME) == x.tobytes()
    assert rms == [
        float(np.float32(np.sqrt(np.square(x, dtype=np.int64).mean()) / 32768))
    ]


@pytest.mark.parametrize("value", [0.0001, 1.0, -1.0001, np.nan, np.inf, -0.0])
def test_no_rounding_or_clamping(value):
    with pytest.raises(Invalid):
        r.wave_bytes(np.full(r.FRAME, value, dtype=np.float32))


def test_full_grid_identity_without_wav_files(monkeypatch):
    q = r.q
    monkeypatch.setattr(q, "validate", lambda _: {})

    def fake(*_):
        return [
            (
                "named" if i < 12 else "unnamed" if i < 24 else "background",
                np.full(41 * r.FRAME, (i + 1) / 32768, dtype=np.float32),
            )
            for i in range(28)
        ]

    monkeypatch.setattr(q, "prefixes", fake)
    ids = set()
    control_tails = {}
    for row, data, rms in r.grid(Path("unused")):
        ids.add(row["id"])
        assert (
            row["samples"]
            == (row["prefix_frames"] + 40) * r.FRAME
            == len(rms) * r.FRAME
        )
        assert row["sha256"] == r.sealed.lp.sha(data)
        with wave.open(io.BytesIO(data), "rb") as w:
            samples = (
                np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("<f4")
                / 32768
            )
        assert row["pcm_f32le_sha256"] == q.qf._sha(samples)
        tail = q.qf._sha(samples[-40 * r.FRAME :])
        assert tail == row["tail_sha256"] == control_tails.setdefault(row["tail"], tail)
    assert len(ids) == 522 and len(control_tails) == 6


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    bank = tmp_path.resolve() / "tune"
    bank.mkdir()
    directory = bank.parent / "waves"

    def scenes(_):
        for group in ("control", "named"):
            data = (group + "-synthetic").encode()
            yield dict(id=group, group=group, sha256=r.sealed.lp.sha(data)), data, []

    monkeypatch.setattr(r, "grid", scenes)
    monkeypatch.setattr(r, "ROWS", 2)
    monkeypatch.setattr(r.q, "PAIRS", 1)
    return bank, directory


@pytest.mark.parametrize(
    "fault", ["extra", "missing", "swapped", "edited", "pin", "link"]
)
def test_rebuild_before_accepting_external_material(tiny, fault):
    bank, directory = tiny
    cases, _, pins = r.material(bank, directory)
    manifest = directory / r.MANIFEST
    digest = pins[manifest]
    assert r.material(bank, directory, digest)[0] == cases
    with pytest.raises(FileExistsError):
        r.material(bank, directory)
    a, b = directory / "control.wav", directory / "named.wav"
    if fault == "extra":
        (directory / "unexpected").touch()
    if fault == "missing":
        b.unlink()
    if fault == "swapped":
        b.write_bytes(a.read_bytes())
    if fault == "edited":
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        digest = r.exp.digest(manifest)
    if fault == "pin":
        digest = "0" * 64
    if fault == "link":
        copy = bank / "synthetic"
        copy.write_bytes(b.read_bytes())
        b.unlink()
        b.symlink_to(copy)
    with pytest.raises(Invalid):
        r.material(bank, directory, digest)


def test_exact_low_window_includes_crossing_and_treats_digital_silence_as_low():
    frames = [[0.0, r.SILENT_RMS] for _ in range(80)]
    frames[33] = [r.SILENT_VAD, 0.0]
    frames[48] = [0.0, 0.0]
    assert r.window(frames, 49, 15) == dict(
        low=True, vad_failed=0, rms_failed=0, zero_frames=1, fits_after_32=True
    )
    longer = r.window(frames, 49, 26)
    assert (
        longer["vad_failed"] == 1 and not longer["low"] and not longer["fits_after_32"]
    )
    assert r.window(frames, 58, 26)["fits_after_32"]
    assert not r.window(frames, 57, 26)["fits_after_32"]
    for edge in (34, 48):
        bad = frames.copy()
        bad[edge] = [0.0, float(np.nextafter(np.float32(r.SILENT_RMS), np.float32(1)))]
        assert r.window(bad, 49, 15)["rms_failed"] == 1
    frames[48] = [r.SILENT_VAD, r.SILENT_RMS]
    assert not r.window(frames, 49, 15)["low"]
    with pytest.raises(Invalid):
        r.window(frames, 14, 15)


def observation(key="toy", p=34, highs=(15,)):
    score = [0.0] * (p + 40)
    for h in highs:
        score[p + h - 1] = r.GATE
    return dict(
        id=key,
        frames=len(score),
        sha256="a" * 64,
        trace=[[x, 0.0, 0.0] for x in score],
        max_wake_ms=0.0,
        peak=max(score),
        threshold=r.GATE,
        secondary=0.0,
        detected=int(bool(highs)),
        no_speech=0,
        selected=0,
        incomplete=0,
        dropped=0,
        guard=0,
        clips=[],
    )


def test_late_first_and_carry_compared_to_both_prefixes():
    changed = [0.0] * 74
    control = changed.copy()
    changed[48:50] = [r.GATE, r.GATE]
    changed[58] = r.GATE
    events = r.late([[0.0, 0.0]] * 74, r.classify(changed, control, 34), 34)
    assert [e["j"] for e in events] == [15, 16, 25]
    assert events[0]["direct"] and events[0]["first"] and events[0]["remaining"] == 25
    assert events[1]["carry"] and not events[1]["first"]
    assert not events[2]["carry"] and not events[2]["direct"]
    control[17] = r.GATE
    assert not r.classify(changed, control, 34)[14]["direct"]
    changed[59] = r.F32(1e-6)
    with pytest.raises(Invalid, match="history"):
        r.classify(changed, control, 34)


@pytest.mark.parametrize(
    "field,value",
    [
        ("secondary", 0.25),
        ("threshold", 0.6),
        ("detected", 2),
        ("selected", 1),
        ("guard", 1),
        ("peak", 0),
        ("incomplete", True),
        ("frames", 75),
    ],
)
def test_invalid_events_or_impossible_counts(field, value):
    case = {"toy": dict(sha256="a" * 64, samples=74 * r.FRAME)}
    incoming = {"toy": observation()}
    r.validate_capture(incoming, case)
    incoming["toy"][field] = value
    if field == "secondary":
        incoming["toy"]["trace"][0][1] = value
    with pytest.raises(Invalid):
        r.validate_capture(incoming, case)


def test_command_clip_not_authority_for_another_head():
    case = {"toy": dict(sha256="a" * 64, samples=74 * r.FRAME)}
    clip = dict(
        start=38 * r.FRAME,
        end=72 * r.FRAME,
        score=r.GATE,
        rms=0.1,
        kind=1,
        leading_speech_cut=False,
        solo=True,
        command_tail="unknown",
        shadow="",
        shadow_ms=0,
    )
    incoming = {"toy": observation() | dict(selected=1, clips=[clip])}
    r.validate_capture(incoming, case)
    for key, value in (
        ("kind", 5),
        ("score", 0.8),
        ("shadow", "unexpected"),
        ("shadow_ms", 300),
    ):
        incoming["toy"]["clips"] = [clip | {key: value}]
        with pytest.raises(Invalid, match="publication"):
            r.validate_capture(incoming, case)


@pytest.mark.parametrize(
    "pair", [[True, 0.0], [np.nan, 0.0], [0.5, 0.25], [1.01, 0.0], [0.0, 0.0, 0.0]]
)
def test_activity_rejects_unmeasured_or_inconsistent_levels(pair):
    row = dict(id="a", sha256="b" * 64, activity=[[r.SILENT_VAD, 0.0]])
    r.validate_activity({"a": row}, {"a": [0.0]})
    row["activity"] = [pair]
    with pytest.raises(Invalid):
        r.validate_activity({"a": row}, {"a": [0.0]})


def test_reject_relabeled_duplicate_or_missing_frames():
    rows = [dict(id=key, sha256=key * 64) for key in ("a", "b")]
    a, b = map(r.sealed.encode, rows)
    cases = {row["id"]: row for row in rows}
    assert r.indexed(a + b, cases) == cases
    for raw in (
        a,
        a + a,
        a + b + b,
        b + a,
        a.replace(b'"a"', b'"c"') + b,
        b'{"id":"a",' + a[1:] + b,
    ):
        with pytest.raises(Invalid):
            r.indexed(raw, cases)


def synthetic_cohort():
    """Create a QD2-equivalent report independently of the QD3 indicators."""
    q = r.q
    cases, events, activity, ref_controls = {}, {}, {}, {}
    overall = q.Summary()
    by = {k: {} for k in ("prefix", "tail", "length")}

    def trial(e):
        n = e["frames"]
        scores = dict(
            primary=[None] * 15 + [t[0] for t in e["trace"][15:]],
            probe=[None] * 11 + [0.0] * (n - 11),
        )
        return q.Trial(
            n, "same-pcm", "identical-tail", np.zeros((n, 96), dtype=np.float32), scores
        )

    for i, (family, level) in enumerate(q.TAILS):
        tail = f"{family}_{level}"
        ref_controls[tail] = dict(controls={})
        for p in q.LENGTHS:
            for k in range(29):
                key = f"tune-{10+i}-{k:03}-{p}"
                group = (
                    "control"
                    if k == 0
                    else "named"
                    if k <= 12
                    else "unnamed"
                    if k <= 24
                    else "background"
                )
                cases[key] = dict(
                    id=key,
                    prefix_frames=p,
                    group=group,
                    tail=tail,
                    pcm_f32le_sha256="same-pcm",
                    tail_sha256="identical-tail",
                )
                highs = (15, 16) if k == 1 and p == 34 and i == 0 else ()
                e = events[key] = observation(key, p, highs)
                frames = [[0.0, 0.0] for _ in range(p + 40)]
                frames[p - 1] = [0.8, 0.02]
                activity[key] = dict(activity=frames)
                if k == 0:
                    base = trial(e)
                    ref_controls[tail]["controls"][str(p)] = base.fingerprints()
                    continue
                values = q.compare(base, trial(e))
                overall.add(values)
                for name, item in (
                    ("prefix", group),
                    ("tail", tail),
                    ("length", str(p)),
                ):
                    if item not in by[name]:
                        by[name][item] = q.Summary()
                    by[name][item].add(values)
    ref = dict(
        overall=overall.report(),
        controls=ref_controls,
        by={
            n: {k: summary.report() for k, summary in values.items()}
            for n, values in by.items()
        },
        criterion=dict(primary_exclusive_first=1),
    )
    return cases, activity, events, ref


def test_full_pairing_one_exclusive_not_two_no_endpoint_imputation():
    args = synthetic_cohort()
    result = r.evaluate(*args)
    assert result["criterion"] == dict(
        direct=1, low15=1, low26=0, low15_only=1, acoustic_match=True
    )
    assert result["positions_checked"] == 20160 and result["exact_control_scores"] == 18
    assert result["treatments"]["all_crossed_frames"]["n"] == 2
    assert result["treatments"]["first_since_start"]["n"] == 1
    assert result["controls"]["waves"] == 18 and result["treatments"]["waves"] == 504
    late = result["late_waves"]
    assert len(late) == 1 and late[0]["wave_counts"]["detected"] == 1
    assert late[0]["wave_counts"]["no_speech"] == 0
    assert "selected" not in late[0]["late"][0]
    args[2][late[0]["id"]]["trace"][34 + 14][0] = 0.0
    args[2][late[0]["id"]]["trace"][34 + 16][0] = r.GATE
    with pytest.raises(Invalid, match="threshold_mismatch"):
        r.evaluate(*args)


def test_cli_recompute_and_check_evidence_without_overwrite(tiny, monkeypatch, capsys):
    bank, directory = tiny
    cases, _, pins = r.material(bank, directory)
    monkeypatch.setattr(r, "source", lambda: {"git": "a" * 40})
    monkeypatch.setattr(r, "validate_capture", lambda *_: None)
    monkeypatch.setattr(r, "validate_activity", lambda *_: None)
    monkeypatch.setattr(
        r,
        "evaluate",
        lambda *_: {"criterion": {"direct": 0}, "exact_control_scores": 18},
    )

    content = dict(
        overall={},
        by={},
        controls={},
        criterion={},
        paired_input_scores_sha256="d" * 64,
    )
    qd2 = content | dict(
        schema="nexa-quiet-memory-v1",
        state="complete",
        preregistration=r.q.PROTOCOL,
        manifest_sha256=r.q.TUNE,
        measurements_sha256=r.q.digest(content),
    )
    root = directory.parent
    ref = root / "qd2.json"
    pin = r.sealed.save(ref, qd2)
    monkeypatch.setattr(r, "REFERENCE", pin)
    monkeypatch.setattr(r, "MEASUREMENTS", qd2["measurements_sha256"])
    report = root / "qd3.json"
    args = [
        "score",
        "--bank",
        str(bank),
        "--dir",
        str(directory),
        "--manifest",
        pins[directory / r.MANIFEST],
        "--qd2",
        str(ref),
        pin,
        "--report",
        str(report),
    ]
    for name in ("activity", "capture"):
        path = root / (name + ".jsonl")
        path.write_bytes(b"".join(map(r.sealed.encode, cases.values())))
        args += ["--" + name, str(path), r.exp.digest(path)]
    assert r.main(args) == 0
    digest = r.sealed.parse(capsys.readouterr().out)["sha256"]
    assert digest == r.exp.digest(report)
    assert report.stat().st_mode & 0o777 == 0o600
    assert r.main(args) == 1  # No reuse in write mode.
    assert r.main([*args, "--verify", digest]) == 0
    original = report.read_bytes()
    changed = r.sealed.parse(original) | {"private_coverage_observed": True}
    report.write_bytes(r.sealed.encode(changed))
    assert r.main([*args, "--verify", r.exp.digest(report)]) == 1
    report.write_bytes(original)
    (root / "capture.jsonl").write_bytes(b"")
    assert r.main([*args, "--verify", digest]) == 1
    assert str(root) not in capsys.readouterr().err


def test_convergence_requires_equal_float_bits():
    a = [0.0] * 74
    b = a.copy()
    b[34 + 25] = -0.0
    with pytest.raises(Invalid, match="native_history"):
        r.classify(a, b, 34)
