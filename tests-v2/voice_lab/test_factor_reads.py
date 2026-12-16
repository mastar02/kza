"""FA1-R. Real worker aggregation on toy waveforms. No GPU or actual model."""

import hashlib
import itertools
import json
import os
import stat
import struct
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import factor_reads as fr
import numpy as np
import pytest
from experiment import Invalid
from test_spanish_inputs import fixture as synthetic_si1


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frame(n):
    return struct.pack("<hhhh", -32768, 32767, n, -n) * 320


def cohort(split):
    keys = [split + "-" + s for s in ("z", "b", "a")]
    cases = {k: {"id": k} for k in keys}
    cuts = dict(
        zip(
            keys,
            [
                (),
                (fr.sc.Cut(0, 1280, frame(1)), fr.sc.Cut(2560, 3840, frame(2))),
                (fr.sc.Cut(0, 1280, frame(3)),),
            ],
            strict=True,
        )
    )
    return cases, cuts, {"sequence_sha256": fr.sc._sequence(cuts)}


def test_all_positions_and_neighbor_pairs_in_each_eight_cut_block():
    order = [fr._order(i) for i in range(8)]
    for seq in (*order, *zip(*order, strict=True)):
        assert sorted(seq) == list(fr.CELLS)
    assert Counter(p for row in order for p in itertools.pairwise(row)) == Counter(
        itertools.permutations(fr.CELLS, 2)
    )
    assert all(fr._order(i + 8) == row for i, row in enumerate(order))


def test_views_are_exact_and_do_not_crop_at_maxisland():
    raw = frame(333) * 87
    spec, (left, right) = fr._views(fr.sc.Cut(0, len(raw) // 2, raw), 3)
    wanted = struct.pack("<ffff", -1.0, 32767 / 32768, 333 / 32768, -333 / 32768) * (
        320 * 87
    )
    assert left.tobytes() == wanted
    assert right.tobytes() == bytes(16000) + wanted + bytes(16000)
    assert spec["f32le_sha256"] == [sha(wanted), sha(right)]
    assert not left.flags.writeable and not right.flags.writeable
    for cut in (
        fr.sc.Cut(0, 1, raw),
        fr.sc.Cut(0, 0, b""),
        fr.sc.Cut(0, 88 * 1280, frame(1) * 88),
    ):
        with pytest.raises(Invalid):
            fr._views(cut, 0)


class Fake:
    def __init__(self):
        self.calls = []
        self.stop = -1
        self.keep_inputs = True

    def transcribe(self, audio, **kw):
        self.calls.append((audio.tobytes(), kw) if self.keep_inputs else None)
        if len(self.calls) == self.stop:
            raise ValueError("internal failure containing synthetic text")
        if kw["vad_filter"] and "hotwords" in kw:
            return [], None
        first = SimpleNamespace(
            text="  uno ", compression_ratio=0.1, avg_logprob=-0.85, no_speech_prob=0.71
        )
        last = SimpleNamespace(
            text=" dos ", compression_ratio=2.7, avg_logprob=-0.25, no_speech_prob=0.73
        )
        return [first, last], None


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    data = {s: cohort(s) for s in fr.SPLITS}
    state = SimpleNamespace(
        model=Fake(),
        root=root,
        out=root / "fa1-rc38fa1r1",
        records=data,
        loads=0,
        checks=[],
        head="c" * 40,
    )
    monkeypatch.setattr(fr, "_environment", lambda: None)
    monkeypatch.setattr(fr, "_source", lambda: dict(git=state.head, producer="f" * 64))
    monkeypatch.setattr(
        fr, "_packages", lambda: dict(versions=fr.VERSIONS, vad_sha256=fr.VAD)
    )
    monkeypatch.setattr(fr.si, "weights", lambda root: {"model": (1, 2)})
    monkeypatch.setattr(fr, "COUNTS", {s: (3, 3) for s in fr.SPLITS})
    monkeypatch.setattr(fr.sc, "load", lambda root, split: data[split])
    monkeypatch.setattr(fr.recognize, "gpu_mib", lambda: 2252)

    def sample(loading=False):
        state.checks.append(len(state.model.calls))
        return [4567, 56, 8] if loading else [1350, 78, 100]

    def model(root):
        state.loads += 1
        return state.model, dict(before=sample(True), load_ms=5.0, ready=sample())

    monkeypatch.setattr(fr, "_sample", sample)
    monkeypatch.setattr(fr, "_model", model)
    return state


def test_all_splits_one_real_worker_every_cut_and_no_redecode(trial, monkeypatch):
    t = trial
    seals = fr.run(t.root, t.out)
    assert list(seals) == list(fr.SPLITS)
    assert t.loads == 1 and len(t.model.calls) == 78
    assert t.checks == [0, 0, 0, 2, 22, 26, 26, 28, 48, 52, 52, 54, 74, 78]
    assert stat.S_IMODE(t.out.stat().st_mode) == 0o700
    monkeypatch.setattr(fr, "_sample", lambda *a: pytest.fail("GPU during audit"))
    monkeypatch.setattr(fr, "_worker", lambda: pytest.fail("worker during audit"))
    t.head = "d" * 40  # scoring-only commit
    for j, split in enumerate(fr.SPLITS):
        path = t.out / (split + ".json")
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert seals[split] == sha(path.read_bytes())
        cases, obs, meta = fr.load(t.root, t.out, split, seals[split])
        assert (
            list(obs)
            == list(cases)
            == list(meta["timings"])
            == list(t.records[split][0])
        )
        assert [len(k) for k in obs.values()] == [0, 2, 1]
        assert meta["cost"]["calls"] == 24 and meta["source"]["git"] == "c" * 40
        assert (meta["cost"]["loading"] is not None) == (j == 0)
        assert meta["cost"]["process_gpu_mib"] == [2252] * 3
        assert meta["synthetic_only"] and not meta["production_authorized_by_report"]
        for key, group in obs.items():
            for i, clip in enumerate(group):
                assert list(clip) == list(fr.CELLS)
                for cell, reading in clip.items():
                    assert set(meta["timings"][key][i][cell]) == {
                        "wall_ms",
                        "cpu_ms",
                        "worker_ms",
                    }
                    if cell.endswith("11"):
                        assert reading == dict(
                            text="",
                            compression_ratio=0.0,
                            avg_logprob=0.0,
                            no_speech_prob=1.0,
                        )
                    else:
                        assert reading == dict(
                            text="uno dos",
                            compression_ratio=float(np.float32(2.7)),
                            avg_logprob=float(np.float32(-0.55)),
                            no_speech_prob=float(np.float32(0.72)),
                        )
        for i in range(3):
            x = np.frombuffer(frame(i + 1), dtype="<i2").astype("<f4") / 32768
            for arm, (audio, kwargs) in zip(
                fr._order(i),
                t.model.calls[26 * j + 2 + 8 * i : 26 * j + 10 + 8 * i],
                strict=True,
            ):
                padding = bytes(16000 * int(arm[0]))
                assert audio == padding + x.tobytes() + padding
                assert kwargs.get("hotwords") == (
                    fr.recognize.HINTS if arm[2] == "1" else None
                )
                assert kwargs["vad_filter"] is (arm[1] == "1")
                assert (
                    kwargs["beam_size"] == 5
                    and kwargs["language"] == "es"
                    and kwargs["initial_prompt"] is None
                )
                assert (
                    kwargs["temperature"] == 0
                    and not kwargs["condition_on_previous_text"]
                )


def test_authenticate_actual_si1_fixture_and_reread_after_substitution(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    cases, _ = synthetic_si1(root, monkeypatch)
    monkeypatch.setitem(fr.COUNTS, "tune", (2, 1))
    verified, cuts, _ = fr._inputs(root, "tune")
    assert cases == verified and list(map(len, cuts.values())) == [1, 0]
    wav = root / "tune" / (next(iter(cases)) + ".wav")
    wav.write_bytes(wav.read_bytes()[:-2] + bytes(2))
    with pytest.raises(Invalid):
        fr._inputs(root, "tune")


def test_interrupted_bank_uses_no_partial_and_requires_prefix_and_original_source(
    trial,
):
    t = trial
    t.model.stop = 52
    with pytest.raises(ValueError):
        fr.run(t.root, t.out)
    path = t.out / "tune.json"
    assert list(t.out.iterdir()) == [path]
    pin = sha(path.read_bytes())
    with pytest.raises(Invalid):
        fr.run(t.root, t.out)
    for prior in ([], ["0" * 64], [pin, pin]):
        with pytest.raises(Invalid):
            fr.run(t.root, t.out, resume=prior)
    t.head = "d" * 40
    with pytest.raises(Invalid):
        fr.run(t.root, t.out, resume=[pin])
    t.head = "c" * 40
    assert len(t.model.calls) == 52 and t.loads == 1
    seals = fr.run(t.root, t.out, resume=[pin])
    assert seals["tune"] == pin and sha(path.read_bytes()) == pin
    assert len(t.model.calls) == 104 and t.loads == 2
    assert (
        fr.load(t.root, t.out, "guard", seals["guard"])[2]["cost"]["loading"]
        is not None
    )


@pytest.mark.parametrize("stage", ["before", "warm", "20", "tail"])
def test_budget_breach_never_publishes_partial(trial, monkeypatch, stage):
    limit = {"before": 0, "warm": 2, "20": 22, "tail": 26}[stage]
    original = fr._sample

    def sample():
        if len(trial.model.calls) == limit:
            raise Invalid("fa1_gpu_budget")
        return original()

    monkeypatch.setattr(fr, "_sample", sample)
    with pytest.raises(Invalid, match="fa1_gpu_budget"):
        fr.run(trial.root, trial.out)
    assert len(trial.model.calls) == limit and not list(trial.out.iterdir())


@pytest.mark.parametrize(
    "bad",
    [
        (1349, 55, 1),
        (1400, 79, 0),
        (4095, 50, 5),
        (4096, 77, 29),
        (4096, 76, 30),
        (8000, True, 0),
        (5000, -3, 0),
        (5000, 10, 101),
    ],
)
def test_preflight_and_ongoing_budget(bad):
    with pytest.raises(Invalid):
        fr._budget(list(bad), True)
    fr._budget([4096, 76, 29], True)
    fr._budget([1350, 78, 100], False)
    if bad[0] < 1350 or bad[1] == 79:
        with pytest.raises(Invalid):
            fr._budget(list(bad), False)


@pytest.mark.parametrize(
    "bad", ["", "N/A, 70, 0", "5600, 60, 2\n4000, 55, 0", "5000, 0", "4800, 20, NaN"]
)
def test_monitor_is_single_gpu_and_fails_closed(monkeypatch, bad):
    monkeypatch.setattr(fr, "_environment", lambda: None)

    def smi(argv, **kwargs):
        assert (
            "--id=0" in argv
            and "--query-gpu=memory.free,temperature.gpu,utilization.gpu" in argv
        )
        return bad

    monkeypatch.setattr(fr.subprocess, "check_output", smi)
    with pytest.raises(Invalid):
        fr._sample()


@pytest.mark.parametrize("key", list(fr.ENV))
def test_environment_rejects_missing_guards(monkeypatch, key):
    monkeypatch.setattr(fr.sys, "platform", "linux")
    for name, value in fr.ENV.items():
        monkeypatch.setenv(name, value)
    fr._environment()
    monkeypatch.delenv(key)
    with pytest.raises(Invalid):
        fr._environment()


@pytest.mark.parametrize(
    "field",
    [
        "order",
        "id",
        "missing",
        "swapped",
        "pcm",
        "clip",
        "count",
        "origin",
        "raw",
        "worker",
        "fraction",
        "nan",
        "inf",
        "numeric",
        "text",
        "extra",
        "timing",
        "late",
        "telemetry",
        "preflight",
        "budget",
        "prefix",
    ],
)
def test_even_a_resealed_artifact_must_pass_all_invariants(trial, field):
    t = trial
    seals = fr.run(t.root, t.out)
    path = t.out / "tune.json"
    block = json.loads(path.read_bytes())
    rows, meta = block["rows"], block["meta"]
    clips = rows[1]["clips"]
    first = clips[0]
    value = first["reads"]["000"]
    cost = meta["cost"]
    match field:
        case "order":
            first["spec"]["order"].reverse()
        case "id":
            rows[0]["id"] = rows[1]["id"]
        case "missing":
            rows.pop(0)
        case "swapped":
            rows.reverse()
        case "pcm":
            first["spec"]["f32le_sha256"].reverse()
        case "clip":
            clips.reverse()
        case "count":
            clips.pop()
        case "origin":
            meta["inputs"]["sequence_sha256"] = "f" * 64
        case "raw":
            meta["production_authorized_by_report"] = 0
        case "worker":
            meta["source"]["producer"] = "9" * 64
        case "fraction":
            value["compression_ratio"] = 1.1
        case "nan":
            value["avg_logprob"] = float("nan")
        case "inf":
            value["avg_logprob"] = float("inf")
        case "numeric":
            value["no_speech_prob"] = False
        case "text":
            value["text"] = None
        case "extra":
            value["label"] = "off"
        case "timing":
            del first["timings"]["101"]
        case "late":
            del rows[-1]["clips"][-1]["reads"]["111"]
        case "telemetry":
            cost["gpu_samples"].pop()
        case "preflight":
            cost["loading"]["before"] = [4095, 55, 0]
        case "budget":
            cost["gpu_samples"][-1] = [1350, 79, 99]
        case "prefix":
            cost["loading"] = None
    data = (json.dumps(block, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path.write_bytes(data)
    assert sha(data) != seals["tune"]
    for pin in (seals["tune"], sha(data)):
        with pytest.raises(Invalid):
            fr.load(t.root, t.out, "tune", pin)


@pytest.mark.parametrize(
    "change",
    ["bytes", "alias", "link", "trailing", "duplicate", "other", "mode", "out", "gap"],
)
def test_private_new_directory_and_canonical_bytes(trial, change):
    t = trial
    seals = fr.run(t.root, t.out)
    path = t.out / "tune.json"
    pin = seals["tune"]
    match change:
        case "bytes":
            path.write_bytes(path.read_bytes().replace(b"uno dos", b"tres"))
        case "alias":
            os.link(path, t.root / "aliased")
        case "link":
            elsewhere = t.root / "redirected"
            path.rename(elsewhere)
            path.symlink_to(elsewhere)
        case "trailing":
            data = path.read_bytes() + b"\n"
            path.write_bytes(data)
            pin = sha(data)
        case "duplicate":
            data = path.read_bytes().replace(
                b'"text":"uno dos"', b'"text":"", "text":"uno dos"', 1
            )
            path.write_bytes(data)
            pin = sha(data)
        case "other":
            (t.out / "stale.json").write_bytes(b"{}")
        case "mode":
            path.chmod(0o644)
        case "out":
            t.out.chmod(0o755)
        case "gap":
            (t.out / "guard.json").unlink()
    with pytest.raises(Invalid):
        fr.load(t.root, t.out, "tune", pin)


def test_input_regeneration_does_not_trust_saved_pin_alone(trial):
    t = trial
    seal = fr.run(t.root, t.out)["tune"]
    _, cuts, _ = t.records["tune"]
    k = next(reversed(cuts))
    cuts[k] = (replace(cuts[k][0], pcm=frame(9)),)
    with pytest.raises(Invalid):
        fr.load(t.root, t.out, "tune", seal)


def test_output_and_inputs_cannot_overlap(trial):
    t = trial
    (t.root / "fa1-link").symlink_to(t.root, target_is_directory=True)
    (t.root / "fa1-git" / ".git").mkdir(parents=True)
    for out in (
        t.root,
        t.root / "tune",
        t.root / "assets" / "fa1-test",
        t.root / "fa1-git",
        t.root / "fa1-link",
    ):
        with pytest.raises(Invalid):
            fr.run(t.root, out)
    assert not t.loads


def test_worker_or_model_must_not_modify_pcm(trial, monkeypatch):
    normal = trial.model.transcribe

    def corrupt(audio, **kwargs):
        if audio.size == 1280:
            audio.flags.writeable = True
            audio[0] = 0
        return normal(audio, **kwargs)

    monkeypatch.setattr(trial.model, "transcribe", corrupt)
    with pytest.raises(Invalid, match="fa1_mutation"):
        fr.run(trial.root, trial.out)
    assert not list(trial.out.iterdir())


@pytest.mark.parametrize("index", [1, 2, 26, 27, 78])
def test_terminal_and_worker_failures_use_only_fixed_errors(trial, capsys, index):
    t = trial
    t.model.stop = index
    args = [str(t.root), str(t.out)]
    assert fr.main(["run", *args]) == 1
    capture = capsys.readouterr()
    assert capture.err == "fa1_failed\n"
    assert "internal failure" not in capture.out
    prefix = capture.out.splitlines()
    assert len(prefix) == (index - 1) // 26
    pins = [line.split(" ")[1] for line in prefix]
    assert fr.main(["run", *args, "--resume", *pins]) == 0
    pin = sha((t.out / "holdout.json").read_bytes())
    assert fr.main(["verify", *args, "holdout", pin]) == 0
    assert fr.main(["verify", *args, "holdout", "f" * 64]) == 1
    assert fr.main(["verify", *args, "holdout", pin, "--resume"]) == 1


def test_rejected_if_producer_or_weights_change_during_bank(trial, monkeypatch):
    t = trial
    records = iter(({"model": (1, 2)}, {"model": (0, 0)}))
    monkeypatch.setattr(fr.si, "weights", lambda r: next(records))
    with pytest.raises(Invalid, match="fa1_drift"):
        fr.run(t.root, t.out)
    assert not list(t.out.iterdir())


def test_regenerated_full_grid_with_fake_short_audio(trial, monkeypatch):
    t = trial
    t.model.keep_inputs = False
    sizes = {"tune": (348, 348), "guard": (576, 601), "holdout": (280, 281)}
    monkeypatch.setattr(fr, "COUNTS", sizes)
    for s, (waves, clips) in sizes.items():
        cases = {s + "-" + str(k): {} for k in range(waves)}
        cuts = {}
        for i, key in enumerate(cases):
            n = 0 if not i else 2 if i <= clips - waves + 1 else 1
            cuts[key] = tuple(
                fr.sc.Cut(1280 * j, 1280 * (j + 1), frame(i)) for j in range(n)
            )
        t.records[s] = (cases, cuts, {"sequence_sha256": fr.sc._sequence(cuts)})
    pins = fr.run(t.root, t.out)
    assert len(t.model.calls) == 9840 + 6
    for s, (waves, clips) in sizes.items():
        cases, observations, meta = fr.load(t.root, t.out, s, pins[s])
        assert len(cases) == len(observations) == waves
        assert sum(map(len, observations.values())) == clips
        assert meta["cost"]["calls"] == clips * 8


def test_local_constructor_one_slot_frozen_asset_and_budget(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    events = []
    asset = root / "faster_whisper/assets/silero_vad_v6.onnx"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"synthetic stand-in")
    monkeypatch.setattr(fr, "VAD", sha(asset.read_bytes()))
    monkeypatch.setattr(
        fr.metadata,
        "distribution",
        lambda name: SimpleNamespace(locate_file=lambda path: root / path),
    )
    monkeypatch.setattr(fr.metadata, "version", lambda name: fr.VERSIONS[name])
    monkeypatch.setitem(fr.VERSIONS, "numpy", fr.np.__version__)
    assert fr._packages()["vad_sha256"] == fr.VAD
    monkeypatch.setattr(
        fr,
        "_worker",
        lambda: SimpleNamespace(
            assert_offline_effective=lambda: events.append("offline")
        ),
    )
    engine = SimpleNamespace(
        device="cuda", device_index=[0], compute_type="float16", is_multilingual=True
    )

    def fake(path, **kwargs):
        assert path == str(root / "assets/models/whisper-v3-turbo")
        assert kwargs == dict(
            device="cuda",
            device_index=0,
            compute_type="float16",
            cpu_threads=2,
            num_workers=1,
            local_files_only=True,
        )
        events.append("loaded")
        return SimpleNamespace(model=engine)

    package = SimpleNamespace(
        __file__=str(asset.parent.parent / "__init__.py"), WhisperModel=fake
    )
    monkeypatch.setitem(fr.sys.modules, "faster_whisper", package)

    def sample(loading=False):
        events.append("initial" if loading else "after")
        return [4591, 32, 5]

    monkeypatch.setattr(fr, "_sample", sample)
    model, load = fr._model(root)
    assert model.model is engine and load["load_ms"] >= 0
    assert events == ["offline", "offline", "initial", "loaded", "after"]
    engine.device_index = [1]
    with pytest.raises(Invalid, match="fa1_model"):
        fr._model(root)
    asset.write_bytes(b"replacement")
    for f in (fr._packages, lambda: fr._model(root)):
        with pytest.raises(Invalid, match="fa1_vad_hash"):
            f()


def test_external_versions_cannot_float(monkeypatch):
    monkeypatch.setattr(fr.metadata, "version", lambda name: "other")
    with pytest.raises(Invalid, match="fa1_version"):
        fr._packages()


def test_source_anchor_covers_preregistered_worker_and_protocol(monkeypatch):
    paths = {
        p.relative_to(fr.exp.ROOT).as_posix(): fr.exp.digest(p) for p in fr.exp.RUNNERS
    }
    monkeypatch.setattr(
        fr.exp, "source", lambda: dict(git="d" * 40, runners=paths.copy())
    )
    src = fr._source()
    assert src["protocol"] == fr.PROTOCOL
    assert src["readers"] == fr.READERS and src["plan"] == fr.PLAN
    paths[fr.nbest.WORKER] = "f" * 64
    with pytest.raises(Invalid):
        fr._source()
