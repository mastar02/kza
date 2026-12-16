"""SM1 input contracts. Tiny local integer ramps, no models or external assets."""

import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import sherpa_inputs as sm
from experiment import Invalid

N = 16 * 1280


@pytest.fixture(autouse=True)
def offline_reader(monkeypatch):
    # Exercise recognize.bank even in the lightweight Mac environment.
    # On the benchmark host the same tests exercise soundfile itself.
    if importlib.util.find_spec("soundfile") is None:

        def read(stream, dtype):
            assert isinstance(stream, io.BytesIO) and dtype == "float32"
            with wave.open(stream, "rb") as f:
                data = np.frombuffer(f.readframes(f.getnframes()), "<i2")
                return data.astype("float32") / 32768, f.getframerate()

        monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read))


@pytest.fixture
def root():
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder).resolve()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if type(data) is list:
        data = "".join(json.dumps(x) + "\n" for x in data).encode()
    path.write_bytes(data)
    return sha(data)


def fixture(root, monkeypatch, group="tune", fault=""):
    split = "tune" if group == "bounds" else group
    cases, events, rows, crops = [], [], [], {}
    for i, suffix in enumerate(["002", "000", "001"]):
        key = f"{split}-0-{suffix}-0"
        wavepath = root / split / f"{key}.wav"
        ramp = np.arange(N, dtype="<i2") - (1024 + i)
        wav = io.BytesIO()
        with wave.open(wav, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(8000 if i == 1 and fault == "format" else 16000)
            f.writeframes(ramp.tobytes())
        digest = save(wavepath, wav.getvalue())
        case = dict(
            id=key,
            split=split,
            schema="nexa-synthetic-v1",
            sha256=digest,
            samples=N,
            onset=5157,
            end=9037,
            pause_ms=0,
            clipped=0,
            seed=i,
            voice="synthetic",
            voice_sha256="a" * 64,
            speaker=0,
            length_scale=1.0,
            profile="near",
            text="frase de prueba",
            expected="none",
            action=False,
            request=False,
            room="escritorio",
            named=False,
        )
        cases.append(case)
        clip = dict(
            start=1280 * (i + 1),
            end=1280 * (i + 4),
            kind=5 if i == 2 else 1,
            score=0.81,
            rms=0.03,
            solo=True,
            leading_speech_cut=False,
            command_tail="quiet",
            shadow="prueba" if i == 2 else "",
            shadow_ms=5 if i == 2 else 0,
        )
        events.append(
            dict(
                id=key,
                sha256=digest,
                clips=[] if i == 1 else [clip],
                frames=16,
                threshold=sm.binder.THRESHOLD,
                trace=[[0.81, 0.9, 1.0]] * 16,
                peak=0.81,
                secondary=0.9,
                max_wake_ms=1.0,
                selected=1,
                detected=1,
                dropped=0,
                guard=0,
                incomplete=0,
                no_speech=0,
            )
        )
        obs = dict(
            text="texto sintético",
            model_id=sm.binder.MODEL,
            latency_ms=12,
            compression_ratio=1.0,
            avg_logprob=-0.1,
            no_speech_prob=0.02,
        )
        baseline = dict(
            schema=case["schema"],
            id=key,
            clip=0,
            sha256=digest,
            latency_ms=1,
            cpu_ms=0.5,
            reads=[obs],
        )
        if group == "bounds":
            start, end = 37, 14157
        else:
            if i == 1:
                continue
            start, end = clip["start"], clip["end"]
            baseline.update(
                {k: v for k, v in clip.items() if k not in ("start", "end")}
            )
            baseline.update(reread_padding_ms=320, reread_ms=3.0)
            baseline["reads"].append(obs | dict(text="otra lectura"))
        baseline["samples"] = end - start
        crops[key] = ramp[start:end].astype("float32") / 32768
        rows.append(baseline)

    if fault == "case_order":
        cases.reverse()
    elif fault == "duplicate":
        cases[0]["id"] = cases[1]["id"]
    elif fault == "cross":
        cases[0]["id"] = "guard-0-000-0"
    elif fault == "margin":
        cases[0]["onset"] = 5119
    elif fault == "type":
        cases[0]["samples"] = float(N)
    elif fault == "event_order":
        events.reverse()
    elif fault == "extra":
        events[0]["clips"] *= 2
    elif fault == "wrong_signal":
        events[1]["sha256"] = "a" * 64
    elif fault == "partial":
        events[0]["clips"][0]["end"] -= 1
        rows[0]["samples"] -= 1
    elif fault == "bad_tail":
        events[0]["clips"][0]["command_tail"] = "unrecognized"
    elif fault == "wrong_model":
        rows[0]["reads"][0]["model_id"] = "other"
    elif fault == "duplicate_read":
        rows[-1] = rows[0]
    elif fault == "missing_read":
        rows.pop()
    elif fault == "nonfinite":
        rows[0]["reads"][0]["avg_logprob"] = float("nan")
    elif fault == "clip":
        rows[0]["clip"] = False
    elif fault == "padded":
        rows[0]["samples"] += 5120
    elif fault == "kind":
        rows[0]["kind"] = 1
    elif fault == "reread":
        rows[0]["reads"][1]["no_speech_prob"] = 1.1
    elif fault == "unknown":
        rows[0]["other"] = 0

    manifest = root / split / "manifest.jsonl"
    monkeypatch.setitem(sm.BANKS, split, save(manifest, cases))
    if group == "bounds":
        data = root / "turbo-bounds.jsonl"
        side = root / "turbo-bounds.meta.json"
        meta = dict(
            mode="known_boundaries",
            manifest=sm.BANKS[split],
            rows=3,
            capture=None,
            device="cuda",
            options=sm.BOUND_OPTIONS.copy(),
            packages={},
            load_ms=1,
            git="c" * 40,
            runner="d" * 64,
            rss_sample_max_mib=10,
            gpu_sample_max_mib=20,
        )
        if fault == "hints":
            meta["options"]["hints"] = 0
        if fault == "origin":
            meta["mode"] = "native"
        if fault == "meta":
            meta["manifest"] = "b" * 64
        monkeypatch.setattr(sm, "BOUNDS_READS", save(data, rows))
        monkeypatch.setattr(sm, "BOUNDS_META", save(side, json.dumps(meta).encode()))
        pins = ("", "", 3, 2, 1)
    else:
        data = root / "rc26rb1" / f"h90-{split}" / "reads.jsonl"
        side = root / f"rc25pre2-h90-{split}" / "capture.jsonl"
        pins = (save(side, events), save(data, rows), 3, 2, 1)
    monkeypatch.setitem(sm.INPUTS, split, pins)
    return SimpleNamespace(
        manifest=manifest,
        data=data,
        side=side,
        cases=cases,
        rows=rows,
        crops=crops,
        skipped=root / split / f"{split}-0-000-0.wav",
    )


@pytest.mark.parametrize("group", sm.GROUPS)
def test_exact_grid_and_immutable_unpadded_crops(root, monkeypatch, group):
    source = fixture(root, monkeypatch, group)
    cases, baseline, records = sm.load(root, group)
    assert list(cases.values()) == source.cases
    assert list(baseline) == [(k, 0) for k in source.crops]
    assert list(baseline.values()) == source.rows
    assert [k for k, _, _ in records] == list(source.crops)
    for k, signal, pin in records:
        expected = source.crops[k]
        assert (
            signal.ndim == 1
            and signal.dtype == np.float32
            and signal.flags.c_contiguous
        )
        assert not signal.flags.writeable and isinstance(signal.base, bytes)
        with pytest.raises(ValueError):
            signal.setflags(write=True)
        np.testing.assert_array_equal(signal, expected)
        assert pin == sha(expected.astype("<f4").tobytes())
        assert ("kind" in baseline[k, 0]) == (group != "bounds")


@pytest.mark.parametrize("group", ["blind", "../holdout", "TUNE", "controls", "", None])
def test_group_rejected_before_reading(root, group):
    with pytest.raises(Invalid, match="sm1_group"):
        sm.load(root, group)


@pytest.mark.parametrize("group", ["bounds", "tune"])
@pytest.mark.parametrize(
    "fault",
    [
        "format",
        "duplicate",
        "cross",
        "margin",
        "type",
        "wrong_model",
        "duplicate_read",
        "missing_read",
        "nonfinite",
        "clip",
        "padded",
        "unknown",
    ],
)
def test_resealed_malformed_data(root, monkeypatch, group, fault):
    fixture(root, monkeypatch, group, fault)
    with pytest.raises(Invalid):
        sm.load(root, group)


@pytest.mark.parametrize(
    "group,fault",
    [
        *(("bounds", k) for k in ("kind", "origin", "meta", "hints")),
        *(
            ("tune", k)
            for k in (
                "case_order",
                "event_order",
                "extra",
                "wrong_signal",
                "partial",
                "bad_tail",
                "reread",
            )
        ),
    ],
)
def test_no_crossovers_or_partial_evidence(root, monkeypatch, group, fault):
    fixture(root, monkeypatch, group, fault)
    with pytest.raises(Invalid):
        sm.load(root, group)


@pytest.mark.parametrize(
    "fault",
    [
        "relative",
        "git",
        "extra",
        "root_link",
        "parent_link",
        "descriptor_link",
        "wave_link",
        "hardlink",
        "hardlink_data",
        "silently_changed",
        "corrupt_data",
    ],
)
def test_closed_paths_and_exact_files(root, monkeypatch, fault):
    x = fixture(root, monkeypatch)
    if fault == "relative":
        root = Path(root.name)
    elif fault == "git":
        (root / ".git").mkdir()
    elif fault == "extra":
        (root / "tune" / "extra").touch()
    elif fault == "root_link":
        (root / "link").symlink_to(root, target_is_directory=True)
        root = root / "link"
    elif fault in ("parent_link", "descriptor_link", "wave_link"):
        path = {
            "parent_link": x.data.parent,
            "descriptor_link": x.side,
            "wave_link": x.skipped,
        }[fault]
        original = path.rename(root / "renamed")
        path.symlink_to(original, target_is_directory=original.is_dir())
    elif fault in ("hardlink", "hardlink_data"):
        (root / "linked").hardlink_to(x.skipped if fault == "hardlink" else x.data)
    elif fault == "silently_changed":
        x.skipped.write_bytes(x.skipped.read_bytes()[:-1] + b"\xff")
    elif fault == "corrupt_data":
        x.data.write_bytes(x.data.read_bytes() + b"\n")
    with pytest.raises(Invalid):
        sm.load(root, "tune")


@pytest.mark.parametrize("group", ["bounds", "guard"])
@pytest.mark.parametrize("name", ["manifest", "data", "side", "skipped"])
def test_rechecks_stamps_even_with_the_same_bytes(root, monkeypatch, group, name):
    x = fixture(root, monkeypatch, group)
    original = sm.recognize.bank
    path = getattr(x, name)

    def replaced(*args):
        yield from original(*args)
        stamp = path.stat()
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns - 2_000_000_000))

    monkeypatch.setattr(sm.recognize, "bank", replaced)
    with pytest.raises(Invalid, match="sm1_replaced"):
        sm.load(root, group)


@pytest.mark.parametrize(
    "fault", ["shift", "shape", "wrong_id", "wrong_clip", "extra", "missing", "failure"]
)
def test_decoder_cannot_change_the_crop_or_leak_errors(root, monkeypatch, fault):
    fixture(root, monkeypatch)
    original = sm.recognize.bank

    def altered(*args):
        for case, i, clip, pcm in original(*args):
            if fault == "shift":
                pcm = np.roll(pcm, 1)
            if fault == "shape":
                pcm = pcm[:, None]
            if fault == "wrong_id":
                case = case | {"id": "tune-1-003-0"}
            if fault == "wrong_clip":
                clip = clip | {"start": clip["start"] + 1}
            if fault == "missing":
                continue
            if fault == "failure":
                raise ValueError(f"texto sintético {root}")
            yield case, i, clip, pcm
            if fault == "extra":
                yield case, i, clip, pcm

    monkeypatch.setattr(sm.recognize, "bank", altered)
    with pytest.raises(Invalid) as error:
        sm.load(root, "tune")
    assert "texto" not in str(error.value) and str(root) not in str(error.value)


@pytest.mark.parametrize("bad", [b'{"x":1,"x":2}\n', b'{"x":1e999}\n', b'{"x":1}'])
def test_reject_duplicate_nonfinite_or_incomplete_jsonl(bad):
    with pytest.raises(Invalid):
        sm._rows(bad)


def test_first_descriptor_cannot_change_during_last_wave_check(root, monkeypatch):
    x = fixture(root, monkeypatch)
    original = sm._Files.read
    calls = 0

    def race(self, path, pin):
        nonlocal calls
        raw = original(self, path, pin)
        if path == x.skipped:
            calls += 1
            if calls == 2:
                stamp = x.manifest.stat()
                os.utime(
                    x.manifest,
                    ns=(stamp.st_atime_ns, stamp.st_mtime_ns - 2_000_000_000),
                )
        return raw

    monkeypatch.setattr(sm._Files, "read", race)
    with pytest.raises(Invalid, match="sm1_replaced"):
        sm.load(root, "tune")
    assert calls == 2
