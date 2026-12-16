"""QD4 checks with generated values only. No models or home recordings."""

from copy import deepcopy
from types import SimpleNamespace
import sys

import numpy as np
import pytest

import quiet_parity as p
from experiment import Invalid


def test_bit_parity_is_stricter_than_probability_equality_and_threshold():
    a = np.zeros(59, dtype="<f4")
    b = a.copy()
    b[0] = -0.0
    b[1] = np.nextafter(np.float32(0), np.float32(1))
    summary = p.statistics([("toy", 34, a, b)])
    assert summary["frames"]["bit_different"] == 2
    assert summary["waves"]["bit_different"] == 1
    assert summary["abs_error"]["max"] == float(b[1])
    assert summary["max_at"]["frame"] == 17
    assert summary["changed"] == []


def test_rank_is_ceiling_and_includes_zero_error():
    a = np.zeros(59, dtype="<f4")
    b = np.arange(59, dtype="<f4") / np.float32(64)
    summary = p.statistics([("toy", 34, a, b)])
    assert summary["abs_error"] == dict(
        mean=29 / 64, p50=29 / 64, p95=56 / 64, p99=58 / 64, max=58 / 64
    )
    assert summary["max_at"]["frame"] == 74


def test_same_crossing_totals_different_first_missing_and_extra_episodes():
    low = np.nextafter(p.GATE, np.float32(0))
    a = np.full(59, low, dtype="<f4")
    b, c, d = a.copy(), a.copy(), a.copy()
    a[[0, 1]] = p.GATE
    b[[1, 2]] = p.GATE
    c[2] = p.GATE
    summary = p.statistics(
        [("shift", 34, a, b), ("missing", 34, c, d), ("extra", 34, d, c)]
    )
    assert summary["nearest_left"]["distance"] == 0
    assert summary["frames"]["left_high"] == summary["frames"]["right_high"] == 3
    assert summary["frames"]["left_rises"] == summary["frames"]["right_rises"] == 2
    assert summary["waves"]["first_disagreements"] == 3
    assert summary["waves"]["first_earlier_left"] == 1
    assert summary["waves"]["left_only"] == summary["waves"]["right_only"] == 1
    assert summary["changed"] == [
        dict(
            id="shift", first_left=16, first_right=17, left_only=[16], right_only=[18]
        ),
        dict(
            id="missing", first_left=18, first_right=None, left_only=[18], right_only=[]
        ),
        dict(
            id="extra", first_left=None, first_right=18, left_only=[], right_only=[18]
        ),
    ]


@pytest.mark.parametrize("lead", [34, 37, 41])
def test_late_band_edges_preserve_preceding_frame(lead):
    a = np.zeros(lead + 25, dtype="<f4")
    b = a.copy()
    a[[lead - 2, lead - 1, lead + 9, lead + 10]] = 1  # +14, +15, +25, +26
    summary = p.statistics([("toy", lead, a, b)], late=True)
    assert summary["frames"]["n"] == 11
    assert summary["frames"]["left_rises"] == 1
    assert summary["changed"][0]["left_only"] == [lead + 15, lead + 25]


def test_roundtrip_wav_and_frozen_memory():
    pcm = np.resize(np.array([-1, -1 / 32768, 0, 32767 / 32768], dtype="<f4"), 1280)
    raw, _ = p.replay.wave_bytes(pcm)
    case = dict(
        samples=len(pcm), sha256=p.sealed.lp.sha(raw), pcm_f32le_sha256=p.q.qf._sha(pcm)
    )
    assert p.canonical(raw, case).tobytes() == pcm.tobytes()
    with pytest.raises(Invalid, match="bad_wave"):
        p.canonical(raw[:-2], case)
    with pytest.raises(Invalid, match="qd4_pcm"):
        p.canonical(raw, case | dict(pcm_f32le_sha256="a" * 64))


def test_hash_observer_is_passive_and_reset_per_wave():
    a = np.arange(80, dtype="<f4").reshape(10, 8)
    b = a[::-2]
    result = [b]
    observer = p.Boundary(SimpleNamespace(run=lambda *_: result))
    for _ in range(2):
        observer.reset()
        assert observer.run(None, {"x": a}) is result
        assert observer.finish(1) == (p.q.qf._sha(a), p.q.qf._sha(b))
    with pytest.raises(Invalid, match="calls"):
        observer.finish(2)
    with pytest.raises(Invalid, match="tensor"):
        observer.run(None, {"x": a.astype(np.float64)})


def test_real_stream_with_double_sessions(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    cases = {}
    pcm = np.full(74 * 1280, 0.125, dtype="<f4")
    for key in ("a", "b"):
        raw, _ = p.replay.wave_bytes(pcm)
        (root / (key + ".wav")).write_bytes(raw)
        cases[key] = dict(
            samples=len(pcm),
            sha256=p.sealed.lp.sha(raw),
            pcm_f32le_sha256=p.q.qf._sha(pcm),
            tail_sha256=p.q.qf._sha(pcm[-40 * 1280 :]),
        )
    model = root / "fake"
    model.write_bytes(b"no-onnx")
    binding = SimpleNamespace(__file__=str(model))
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime.capi",
        SimpleNamespace(onnxruntime_pybind11_state=binding),
    )
    files = {"fake": model}
    runtime = dict(onnxruntime=p.NEW, sha256={"fake": p.exp.digest(model)})

    def empty(shape):
        return SimpleNamespace(run=lambda *_: [np.zeros(shape, dtype="<f4")])

    stream = object.__new__(p.q.qf.contrast.Stream)
    stream.mel, stream.embed = empty((8, 32)), empty((1, 96))
    heads = {
        name: SimpleNamespace(window=w, name="x", session=empty((1,)))
        for name, w in p.q.WINDOWS.items()
    }
    fake = (None, stream, heads, files, p.exp.stamps(files), runtime)
    monkeypatch.setattr(p.q.qf, "load_models", lambda *_: fake)
    _, rows = p.inference(SimpleNamespace(assets=root, dir=root), cases)
    assert len(rows) == 2 and rows[0] | {"id": "b"} == rows[1]
    assert rows[0]["primary_f32le"] == "00" * (59 * 4)
    assert rows[0]["stages"]["embedding_output"] == p.sealed.lp.sha(bytes(74 * 96 * 4))


@pytest.fixture(scope="module")
def cohort():
    cases, rows, control, paired, rust = {}, [], {}, [], {}
    for i, (family, level) in enumerate(p.q.TAILS):
        tail = f"{family}_{level}"
        control[tail] = dict(controls={})
        for k in range(29):
            group = (
                "control"
                if not k
                else "named"
                if k <= 12
                else "unnamed"
                if k <= 24
                else "background"
            )
            for lead in p.q.LENGTHS:
                key = f"tune-{i+10}-{k:03}-{lead}"
                n = lead + 40
                case = cases[key] = dict(
                    id=key,
                    group=group,
                    prefix_frames=lead,
                    tail=tail,
                    samples=n * 1280,
                    pcm_f32le_sha256="a" * 64,
                    tail_sha256="b" * 64,
                )
                f = np.zeros(n - 15, dtype="<f4")
                rust[key] = f.copy()
                if i == 0 and lead == 34 and k == 1:
                    f[33] = p.GATE
                trial = p.q.Trial(
                    n,
                    case["pcm_f32le_sha256"],
                    case["tail_sha256"],
                    None,
                    dict(
                        primary=[None] * 15 + f.tolist(),
                        probe=[None] * 11 + [0.0] * (n - 11),
                    ),
                )
                fp = trial.fingerprints()
                if k:
                    paired.append((tail, group, lead, fp))
                else:
                    control[tail]["controls"][str(lead)] = fp
                rows.append(
                    dict(
                        id=key,
                        primary_f32le=f.tobytes().hex(),
                        stages=dict.fromkeys(p.STAGES, "d" * 64),
                        probe_sha256=fp["scores"]["probe"],
                    )
                )
    ref = dict(
        runtime=dict(
            onnxruntime=p.NEW, python="3.13", numpy="2.5.5", sha256={"f": "a" * 64}
        ),
        controls=control,
        paired_input_scores_sha256=p.q.digest(paired),
    )
    runtime = ref["runtime"] | dict(binding_sha256="d" * 64, machine="synthetic")
    return cases, rust, ref, runtime, rows


def test_registered_matrix_preserves_every_frame(cohort):
    report, python = p.run_report({}, *cohort)
    assert list(python) == list(cohort[0])
    assert report["qd2"] == dict(exact_controls_both_heads=18, paired_digest_equal=True)
    result = report["python_vs_rust"]
    assert not result["threshold_parity"] and not result["bit_parity"]
    assert result["all"]["frames"]["n"] == 32538
    assert result["late"]["frames"]["n"] == 522 * 11
    assert result["all"]["frames"]["exact"] == 32537
    assert result["by_prefix"]["named"]["changed"][0]["first_left"] == 49
    assert result["by_prefix"]["background"]["waves"]["n"] == 72
    assert result["controls"]["waves"]["exact"] == 18
    assert result["treatments"]["waves"]["exact"] == 503
    assert result["all"]["changed"] == result["late"]["changed"]


@pytest.mark.parametrize(
    "fault",
    [
        "nan",
        "negative",
        "over",
        "length",
        "wrong",
        "reversed",
        "missing",
        "duplicate",
        "altered_probe",
        "extra",
        "control",
        "changed_numpy",
    ],
)
def test_reject_wrong_shape_scores_order_and_reference(cohort, fault):
    cases, _, ref, runtime, rows = cohort
    data = deepcopy(rows)
    if fault in ("nan", "negative", "over"):
        val = {"nan": np.nan, "negative": -1.0, "over": 1.1}[fault]
        data[0]["primary_f32le"] = (
            np.float32(val).tobytes().hex() + data[0]["primary_f32le"][8:]
        )
    elif fault == "length":
        data[0]["primary_f32le"] += "00000000"
    elif fault == "wrong":
        data[0]["id"] = "unknown"
    elif fault == "reversed":
        data.reverse()
    elif fault == "missing":
        data.pop()
    elif fault == "duplicate":
        data[1] = data[0]
    elif fault == "altered_probe":
        data[3]["probe_sha256"] = "3" * 64
    elif fault == "extra":
        data[3]["unrequested"] = 0
    elif fault == "control":
        data[0]["primary_f32le"] = "0000803f" + data[0]["primary_f32le"][8:]
    elif fault == "changed_numpy":
        runtime = runtime | {"numpy": "other"}
    with pytest.raises(Invalid):
        p.decode(cases, data, ref, runtime)


@pytest.mark.parametrize("stage", (*p.STAGES, "primary"))
def test_stage_is_localized_only_with_same_mel_input(cohort, stage):
    rows = cohort[-1][:2]
    other = deepcopy(rows)
    if stage == "primary":
        other[0]["primary_f32le"] = "0000803f" + other[0]["primary_f32le"][8:]
    else:
        other[0]["stages"][stage] = "e" * 64
    if stage == "mel_input":
        with pytest.raises(Invalid, match="preprocessing"):
            p.index_stages(rows, other)
    else:
        summary = p.index_stages(rows, other)
        assert summary["first_difference"][stage] == 1
        assert summary["first_difference"]["equal"] == 1


def test_cli_recompute_pair_tampering_and_no_overwrite(
    cohort, tmp_path, monkeypatch, capsys
):
    cases, rust, ref, runtime, rows = cohort
    base = tmp_path.resolve()
    common = []
    for key in ("assets", "bank", "dir", "activity", "capture", "qd2", "qd3"):
        common.extend(["--" + key, str(base / key)])
    monkeypatch.setattr(p, "source", lambda: dict(git="a" * 40))
    monkeypatch.setattr(p, "inputs", lambda _: (cases, rust, ref, {}, {}))
    monkeypatch.setattr(p.replay, "confirm", lambda *_: None)
    monkeypatch.setattr(p.q, "validate", lambda _: cases)

    def issue(opts, name, expected):
        path = base / name
        call = opts + common + ["--report", str(path)]
        assert p.main(call) == 0
        summary = p.sealed.parse(capsys.readouterr().out)
        digest = p.exp.digest(path)
        assert digest == summary["sha256"]
        assert path.stat().st_mode & 0o777 == 0o600
        assert summary.items() >= expected.items()
        assert p.main(call) == 1
        assert p.main(call + ["--verify", digest]) == 0
        assert p.sealed.parse(capsys.readouterr().out) == summary
        return [str(path), digest]

    monkeypatch.setattr(p, "inference", lambda *_: (runtime, rows))
    new = issue(["run"], "new", dict(version=p.NEW, threshold_parity=False))
    oldrows = deepcopy(rows)
    oldrows[3]["primary_f32le"] = rust[oldrows[3]["id"]].tobytes().hex()
    oldrows[3]["stages"]["embedding_output"] = "b" * 64
    oldruntime = runtime | dict(onnxruntime=p.OLD, binding_sha256="a" * 64)
    monkeypatch.setattr(p, "inference", lambda *_: (oldruntime, oldrows))
    old = issue(["run"], "old", dict(version=p.OLD, bit_parity=True))
    monkeypatch.setattr(p, "inference", lambda *_: pytest.fail("unexpected decoding"))
    compare = ["compare", "--new", *new, "--old", *old]
    pair = issue(
        compare, "pair", dict(old_matches_rust_only=True, residual_with_old=False)
    )
    checked = p.sealed.parse((base / "pair").read_bytes())
    assert checked["python_stages"]["first_difference"]["embedding_output"] == 1
    assert not checked["production_authorized"]
    assert (
        p.main(
            [
                "compare",
                "--new",
                *old,
                "--old",
                *new,
                *common,
                "--report",
                str(base / "swapped"),
            ]
        )
        == 1
    )
    report = p.sealed.parse((base / "new").read_bytes())
    report["python_vs_rust"]["bit_parity"] = True
    (base / "new").write_bytes(p.sealed.encode(report))
    assert p.main([*compare, *common, "--report", pair[0], "--verify", pair[1]]) == 1
    assert (
        p.main(
            ["run", *common, "--report", new[0], "--verify", p.exp.digest(base / "new")]
        )
        == 1
    )
    assert str(base) not in capsys.readouterr().err


def test_recheck_rust_evidence_reject_wrong_projection_and_moved_file(
    tmp_path, monkeypatch
):
    # Use a second generator for the reference. No ONNX, captured files or real WAVs.
    from test_quiet_replay import synthetic_cohort

    cases, activity, events, ref = synthetic_cohort()
    root = tmp_path.resolve()
    args = SimpleNamespace(
        assets=root,
        bank=root / "tune",
        dir=root / "waves",
        qd2=root / "qd2",
        qd3=root / "qd3",
        activity=root / "activity",
        capture=root / "capture",
    )
    ref["runtime"] = dict(onnxruntime=p.NEW)
    args.qd2.write_bytes(p.sealed.encode(ref))
    (root / "lib").mkdir()
    native = root / "lib/libonnxruntime.so"
    native.write_bytes(b"synthetic-library-identity")
    for key in cases:
        cases[key].update(
            sha256=events[key]["sha256"], samples=events[key]["frames"] * 1280
        )
        activity[key].update(id=key, sha256=events[key]["sha256"])
        activity[key]["activity"] = [
            [p.replay.F32(vad), p.replay.F32(rms)]
            for vad, rms in activity[key]["activity"]
        ]
    levels = {k: [pair[1] for pair in a["activity"]] for k, a in activity.items()}
    args.activity.write_bytes(b"".join(map(p.sealed.encode, activity.values())))
    args.capture.write_bytes(b"".join(map(p.sealed.encode, events.values())))
    pins = {k: p.exp.digest(getattr(args, k)) for k in ("qd2", "activity", "capture")}
    pins.update(rust_ort=p.exp.digest(native), manifest="d" * 64)
    observed = p.replay.evaluate(cases, activity, events, ref)
    qd3 = dict(
        schema="nexa-quiet-replay-v1",
        preregistration=p.replay.PROTOCOL,
        synthetic_only=True,
        production_authorized=False,
        measurements_sha256=p.q.digest(observed),
        **{k + "_sha256": pins[k] for k in ("activity", "capture", "manifest", "qd2")},
        **observed,
    )
    pins["qd3"] = p.sealed.save(args.qd3, qd3)
    monkeypatch.setattr(p, "PINS", pins)
    monkeypatch.setattr(p.replay, "reference", lambda _: ref)
    monkeypatch.setattr(p.replay, "material", lambda *_: (cases, levels, {}))
    result = p.inputs(args)
    assert len(result[1]) == 522 and sum(map(len, result[1].values())) == 32538
    qd3["criterion"]["direct"] = 2
    args.qd3.write_bytes(p.sealed.encode(qd3))
    pins["qd3"] = p.exp.digest(args.qd3)
    with pytest.raises(Invalid, match="qd3_mismatch"):
        p.inputs(args)
    native.write_bytes(b"changed")
    with pytest.raises(Invalid, match="invalid_pin"):
        p.inputs(args)
