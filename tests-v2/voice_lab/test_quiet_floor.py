"""QF1. No models, recordings or external laboratory files."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import quiet_floor as q
from experiment import Invalid


@pytest.mark.parametrize("family", q.SEEDS)
def test_scale_changes_without_regenerating_the_background(family):
    a = q.waveform(family, 90)
    b = q.waveform(family, 512)
    assert a.dtype == np.dtype("<i2") and a.shape == (960000,)
    np.testing.assert_array_equal(a, q.waveform(family, 90))
    # Two nearest-integer quantizations of exactly the same realization.
    assert np.max(np.abs(a.astype(float) - b.astype(float) * 90 / 512)) <= 0.5 * (
        1 + 90 / 512
    )
    _, stats = q.prepare(a)
    assert abs(stats["s16"]["rms"] - 90) < 0.1
    assert stats["effective"]["rms"] < stats["s16"]["rms"]
    assert not np.array_equal(a[: q.FRAME], a[q.FRAME : 2 * q.FRAME])


def test_lowest_bit_is_visible_before_native_truncation():
    raw = np.ones(q.FRAMES * q.FRAME, dtype="<i2")
    raw[::2] *= -1
    pcm, stats = q.prepare(raw)
    assert pcm.dtype == np.float32 and not pcm.flags.writeable
    assert stats["s16"]["rms"] == 1 and stats["effective"]["rms"] == 0
    assert stats["effective"]["zero_frames"] == q.FRAMES
    assert (
        stats["effective"]["sha256"] == hashlib.sha256(bytes(2 * len(raw))).hexdigest()
    )


def test_pulses_and_pauses_are_in_the_continuous_signal():
    raw = q.waveform("pulsed", 130)
    blocks = raw.reshape(15, 50, q.FRAME).astype(float)
    assert not np.any(blocks[:, 40:])
    rms = np.sqrt(np.mean(blocks**2, axis=(0, 2)))
    assert np.mean(rms[16:18]) / rms[0] == pytest.approx(4, rel=0.04)
    assert np.mean(rms[18:30]) / rms[0] == pytest.approx(0.25, rel=0.04)
    assert np.mean(rms[30:33]) / rms[0] == pytest.approx(2, rel=0.04)
    assert q.prepare(raw)[1]["s16"]["zero_frames"] == 150


def test_filter_and_oscillator_are_distinct_from_white_noise():
    def lag_one(name):
        signal = q.waveform(name, 512).astype(float)
        return np.mean(signal[1:] * signal[:-1]) / np.mean(signal**2)

    assert abs(lag_one("white")) < 0.01
    assert lag_one("filtered") == pytest.approx(31 / 32, abs=0.002)
    signal = q.waveform("mains", 512).reshape(-1, 320).mean(axis=0)
    tones = np.abs(np.fft.rfft(signal))
    assert np.argmax(tones) == 1
    assert tones[2] / tones[1] == pytest.approx(0.45, abs=0.002)
    assert max(tones[3:]) < tones[1] * 0.005


def test_phase_boundaries_preserve_episode_onsets_and_first_maximum():
    a, b = q.GATES["primary"], q.GATES["probe"]
    scores = dict(
        primary=[None, None, 0.39, a, 0.65, 0.6, 0.39, a, a, 0.2],
        probe=[None, 0.92, 0.95, 0.1, b, b, 0.1, 0.89, 0.95, b],
    )
    full, warm, steady = (
        q.phase(scores, *bounds) for bounds in ((0, 10), (0, 5), (5, 10))
    )
    assert full["paired_frames"] == dict(
        neither=1, primary_only=2, probe_only=2, both=3
    )
    for head, peak, episodes, crossed, pending in (
        ("primary", 5, 2, 5, 2),
        ("probe", 3, 3, 6, 1),
    ):
        all_frames = full["heads"][head]
        assert all_frames["peak_frame"] == peak
        assert all_frames["pending_frames"] == pending
        assert (
            all_frames["episodes"] == episodes
            and all_frames["crossed_frames"] == crossed
        )
        assert steady["heads"][head]["carry_in"] == 1
        for key in ("episodes", "crossed_frames"):
            assert (
                all_frames[key] == warm["heads"][head][key] + steady["heads"][head][key]
            )


def test_f32_gates_include_only_the_exact_tie_and_above():
    scores = {
        k: [float(np.nextafter(np.float32(g), np.float32(0))), g, g]
        for k, g in q.GATES.items()
    }
    part = q.phase(scores, 0, 3)
    assert part["paired_frames"]["both"] == 2
    for head in part["heads"].values():
        assert head["episodes"] == 1 and head["peak_frame"] == 2


def test_criterion_counts_paired_scenes_not_frames_or_warmup_events():
    def make(level, a, b):
        scores = dict(primary=[1, *a], probe=[1, *b])
        return dict(
            level=level,
            full=q.phase(scores, 0, 5),
            warmup=q.phase(scores, 0, 1),
            steady=q.phase(scores, 1, 5),
        )

    rows = [
        make(0, [0] * 4, [1] * 4),
        make(1, [1, 0, 0, 0], [0] * 4),
        make(12, [0, 0, 0, 1], [0] * 4),
        make(90, [0] * 4, [0] * 4),
        make(130, [1, 0, 0, 0], [0, 0, 1, 0]),
        make(256, [0] * 4, [1] * 4),
    ]
    outcome = q.criterion(rows)
    assert outcome["nonzero"]["paired_scenes"] == dict(
        primary_only=2, probe_only=1, both=1, neither=1
    )
    assert outcome["nonzero"]["difference"] == 1 and outcome["nonzero"]["more_primary"]
    assert outcome["through_130"]["difference"] == 2
    assert outcome["zero"]["difference"] == -1


class Front:
    """Two features of the first sample per frame, without any model."""

    def __init__(self):
        self.calls = []

    def __call__(self, pcm):
        marker = np.abs(pcm[:: q.FRAME])
        self.calls.append(len(marker))
        vectors = np.zeros((len(marker), 96), dtype=np.float32)
        vectors[:, 0] = marker
        vectors[:, 1] = 1 - marker
        return vectors


class Head:
    def __init__(self, name, window, feature):
        self.session = self
        self.name, self.window, self.feature = name, window, feature

    def run(self, outputs, inputs):
        x = inputs[self.name]
        assert outputs is None and x.shape == (1, self.window, 96)
        return [x[0, -1, self.feature : self.feature + 1]]


def heads():
    return {"primary": Head("base", 16, 0), "probe": Head("diag", 12, 1)}


class Oracle:
    def evaluate(self, pcm):
        assert pcm.size == 12 * 16000 and not pcm.flags.writeable
        data = np.concatenate((np.abs(pcm[::1280]), np.zeros(10, dtype=np.float32)))
        return SimpleNamespace(
            recipe=q.signal.RECIPE,
            primary_peak=float(max(data)),
            primary_frame=int(data.argmax()) + 1,
            probe_peak=float(max(1 - data)),
            probe_frame=int(data.argmin()) + 1,
        )


def test_full_stream_calls_every_overlapping_window_once_per_head():
    frames = 200
    vectors = np.zeros((frames, 96), dtype=np.float32)
    vectors[:, 0] = np.arange(frames, dtype=np.float32)
    paths = heads()
    for head in paths.values():
        head.starts = []

        def run(outputs, inputs, h=head):
            x = inputs[h.name]
            assert np.shares_memory(vectors, x)
            lo = len(h.starts)
            np.testing.assert_array_equal(x[0, :, 0], np.arange(lo, lo + h.window))
            h.starts.append(lo)
            return [np.array([0.1], dtype=np.float32)]

        head.run = run
    scores = q.scan(
        np.zeros(frames * q.FRAME, dtype=np.float32), lambda _: vectors, paths
    )
    for name, head in paths.items():
        assert head.starts == list(range(frames - head.window + 1))
        assert scores[name][: head.window - 1] == [None] * (head.window - 1)
        assert len(scores[name]) == frames


def test_identity_control_includes_replay_tail_but_never_appends_it_to_evidence():
    stream, paths = Front(), heads()
    pcm, _ = q.prepare(np.full(q.FRAMES * q.FRAME, 16384, dtype="<i2"))
    scores = q.scan(pcm, stream, paths)
    proof = q.verify(pcm, scores, 30, stream, paths, Oracle())
    assert stream.calls == [750, 190]
    assert proof["heads"]["primary"] == dict(peak=0.5, frame=1, in_tail=False)
    assert proof["heads"]["probe"] == dict(peak=1.0, frame=151, in_tail=True)
    assert proof["matched_frames"] == 120
    assert q.phase(scores, 0, 750)["heads"]["probe"]["crossed_frames"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("primary_peak", 0.75),
        ("primary_frame", 2),
        ("probe_peak", 0.2),
        ("probe_frame", True),
        ("probe_frame", 152),
        ("recipe", "other"),
        ("history", 0.1),
    ],
)
def test_any_disagreement_invalidates_the_comparison(field, value):
    stream, paths = Front(), heads()
    pcm, _ = q.prepare(np.full(q.FRAMES * q.FRAME, 16384, dtype="<i2"))
    scores = q.scan(pcm, stream, paths)
    peaks = Oracle().evaluate(pcm[: q.CHECK * q.FRAME])
    if field == "history":
        scores["probe"][80] = value
    else:
        setattr(peaks, field, value)
    with pytest.raises(Invalid):
        q.verify(
            pcm, scores, 30, stream, paths, SimpleNamespace(evaluate=lambda _: peaks)
        )


@pytest.mark.parametrize(
    "bad",
    [
        np.array([0.4], np.float64),
        np.array([0.5, 0.8], np.float32),
        np.array([np.nan], np.float32),
        np.array([1.1], np.float32),
    ],
)
def test_invalid_onnx_scores_cannot_silently_count_as_misses(bad):
    paths = heads()
    paths["primary"].run = lambda *_: [bad]
    with pytest.raises(Invalid, match="qf1_score"):
        q.scan(np.zeros(50 * q.FRAME, np.float32), Front(), paths)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    assets = root / "assets"
    assets.mkdir()
    args = SimpleNamespace(assets=assets, output=root / "result.json")
    asset = assets / "fake"
    asset.write_bytes(b"simulated model identity")
    files = {"file": asset}
    stream = Front()

    def load(path):
        assert path == assets
        return (
            Oracle(),
            stream,
            heads(),
            files,
            q.exp.stamps(files),
            {"sha256": {"file": q.exp.digest(asset)}},
        )

    monkeypatch.setattr(q, "source", lambda: dict(git="1" * 40))
    monkeypatch.setattr(q, "load_models", load)
    return args, stream


def test_full_simulated_run_has_only_summary_and_one_reset_per_scene(synthetic):
    args, stream = synthetic
    report = q.run(args)
    assert stream.calls == [750, 190] * 29
    assert report == json.loads(args.output.read_text())
    assert args.output.stat().st_mode & 0o777 == 0o600
    assert report["production_authorized_by_report"] is False
    assert report["settings"]["evidence_seconds"] == 1740
    assert report["settings"]["windows"] == {"primary": 16, "probe": 12}
    assert report["overall"]["full"]["frames"] == 21750
    assert report["overall"]["warmup"]["frames"] == 870
    assert report["overall"]["steady"]["frames"] == 20880
    assert sum(report["overall"]["steady"]["paired_frames"].values()) == 20880
    assert report["criterion"]["nonzero"]["scenes"] == 28
    assert report["criterion"]["through_130"]["scenes"] == 20
    assert report["criterion"]["zero"]["scenes"] == 1
    assert [s["scenes"] for s in report["by_family"].values()] == [1, 7, 7, 7, 7]
    assert [s["scenes"] for s in report["by_level"].values()] == [1] + [4] * 7
    assert all(n >= 0 for n in report["timings"].values())
    rows = report["scenes"]
    canonical = json.dumps(
        rows, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    assert report["measurements_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert len({r["signal"]["s16"]["sha256"] for r in rows}) == 29
    for row in rows:
        assert abs(row["signal"]["s16"]["rms"] - row["level"]) < 0.5
        assert row["verification"]["matched_frames"] == 120
        assert len(row["scores_f32le_sha256"]["primary"]) == 64
        assert len(row["scores_f32le_sha256"]["probe"]) == 64
        for name in q.FILES:
            assert row["full"]["heads"][name]["episodes"] == (
                row["warmup"]["heads"][name]["episodes"]
                + row["steady"]["heads"][name]["episodes"]
            )
    assert len(canonical) < 150000 and str(args.assets) not in args.output.read_text()
    assert set(args.output.parent.iterdir()) == {args.output, args.assets}


def test_no_overwrite_including_race_at_publication(synthetic):
    args, stream = synthetic
    args.output.write_text("previous")
    with pytest.raises(Invalid, match="qf1_paths"):
        q.run(args)
    with pytest.raises(FileExistsError):
        q.publish(args.output, {"other": True})
    assert args.output.read_text() == "previous" and not stream.calls


@pytest.mark.parametrize("fault", ("asset", "source", "verification", "nonfinite"))
def test_no_output_on_any_invalid_run(synthetic, monkeypatch, fault):
    args, stream = synthetic

    def measure(*_):
        if fault == "asset":
            (args.assets / "fake").write_bytes(b"changed")
        if fault == "source":
            monkeypatch.setattr(q, "source", lambda: dict(git="2" * 40))
        if fault == "verification":
            raise Invalid("verification")
        return dict(timings={}, metric=float("inf") if fault == "nonfinite" else 0)

    monkeypatch.setattr(q, "measure", measure)
    with pytest.raises((Invalid, ValueError)):
        q.run(args)
    assert not args.output.exists() and not stream.calls


@pytest.mark.parametrize("fault", ("inside", "symlink_output", "symlink_assets", "git"))
def test_output_and_assets_separation(synthetic, fault):
    args, _ = synthetic
    if fault == "inside":
        args.output = args.assets / "new.json"
    elif fault == "symlink_output":
        args.output.symlink_to(args.output.with_suffix(".other"))
    elif fault == "symlink_assets":
        link = args.assets.parent / "link"
        link.symlink_to(args.assets)
        args.assets = link
    else:
        (args.assets.parent / ".git").mkdir()
    with pytest.raises(Invalid):
        q._paths(args)


def test_real_stream_and_replay_agree_with_in_memory_session_doubles(monkeypatch):
    monkeypatch.syspath_prepend(str(q.exp.ROOT / "workers/nexa-ml/src"))
    from nexa_ml import wake_replay

    class Mel:
        @staticmethod
        def run(outputs, feeds):
            x = feeds["input"]
            assert x.shape == (1, 1760)
            # Sample both the 480-sample overlap and the new frame.
            return [x[0, ::6][:256].reshape(8, 32).copy()]

    class Embedding:
        @staticmethod
        def run(outputs, feeds):
            history = feeds["input_1"]
            assert history.shape == (1, 76, 32, 1)
            return [history[0, [0, 34, 75], :, 0].copy().reshape(1, 96)]

    class Classifier:
        @staticmethod
        def run(outputs, feeds):
            scores = feeds["input"]
            value = 0.5 + float(scores.mean()) / 100
            return [np.array([value], dtype=np.float32)]

    def fake_head(n):
        return wake_replay._Head(Classifier(), "input", n)

    sessions = {"melspectrogram.onnx": Mel(), "embedding_model.onnx": Embedding()}
    monkeypatch.setattr(q.contrast, "session", lambda session: session)
    stream = q.contrast.Stream(sessions)
    replay = wake_replay.WakeReplay(q.exp.ROOT)
    replay._models = wake_replay._Models(
        Mel(), Embedding(), fake_head(16), fake_head(12)
    )
    row, _ = q.scene(
        "pulsed",
        90,
        30,
        replay,
        stream,
        dict(primary=fake_head(16), probe=fake_head(12)),
    )
    assert row["verification"]["matched_frames"] == 120
    assert row["full"]["heads"]["primary"]["pending_frames"] == 15
    assert row["full"]["heads"]["probe"]["pending_frames"] == 11
