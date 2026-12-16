"""SI1. Generated frame patterns only, with independent fake archive anchors."""

import hashlib
import json
import os
import struct
import wave
from pathlib import Path

import corpus
import experiment as exp
import light_losses_inputs as ll
import measure
import pytest
import rebind_reads as binder
import solo_island_inputs as si
from test_experiment import write

SHA = "1" * 64
FRAME = 1280
N = 30


def digest(data):
    return hashlib.sha256(data).hexdigest()


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def make_wave(folder, i, voiced_second):
    split = folder.name
    key = f"{split}-0-{i:03}-0"
    path = folder / (key + ".wav")
    level = 1024 + i * 512
    samples = [
        level if (i == 0 or voiced_second) and 12 <= f < 16 else f + 8 for f in range(N)
    ]
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(b"".join(struct.pack("<h", x) * FRAME for x in samples))
    pcm = [struct.pack("<f", x / 32768) * FRAME for x in samples]
    voice, speaker, speed = corpus.VOICES[split][0]
    text, label = corpus.phrases(split)[i]
    case = dict(
        schema="nexa-synthetic-v1",
        id=key,
        split=split,
        room="escritorio",
        text=text,
        named=text.startswith("Nexa, "),
        expected=label,
        request=label != "none",
        action=label in corpus.EFFECTS,
        voice=voice,
        voice_sha256=corpus.VOICE_HASHES[voice],
        speaker=speaker,
        length_scale=speed,
        profile="near",
        onset=12 * FRAME,
        end=16 * FRAME,
        samples=N * FRAME,
        sha256=exp.digest(path),
    )
    signal = dict(
        id=key,
        wav=case["sha256"],
        pcm=digest(b"".join(pcm)),
        frames=list(map(digest, pcm)),
    )
    scores = [
        dict(
            primary=bits(0.5 if i == 0 and f == 15 else 0.125),
            bank=bits(0.25),
            probe=bits(0.95 if i == 0 and f == 13 else 0.125),
            vad=bits(0.8 if x == level else 0.1),
            native_wake_ms=bits(0.75),
        )
        for f, x in enumerate(samples)
    ]
    return case, dict(signal=signal, scores=scores)


def event(case, i, mode):
    probe = mode != "cur"
    ms = {"native": 0.75, "cur": 1.5, "h90": 2.0}[mode]
    trace = [
        [
            0.5 if not i and f == 15 else 0.125,
            0.95 if probe and not i and f == 13 else 0.25,
            ms,
        ]
        for f in range(N)
    ]
    clip = dict(
        start=6 * FRAME,
        end=20 * FRAME,
        kind=5 if probe else 1,
        score=0.95 if probe else 0.5,
        solo=True,
        rms=0.1,
        shadow="synthetic" if probe else "",
        shadow_ms=2 if probe else 0,
        leading_speech_cut=False,
    )
    if mode != "native":
        clip["command_tail"] = "quiet"
    return dict(
        id=case["id"],
        sha256=case["sha256"],
        detected=1 - i,
        selected=1 - i,
        guard=0,
        dropped=0,
        no_speech=0,
        incomplete=0,
        frames=N,
        trace=trace,
        peak=max(t[0] for t in trace),
        secondary=max(t[1] for t in trace),
        max_wake_ms=ms,
        threshold=binder.THRESHOLD,
        clips=[] if i else [clip],
    )


def seal_run(root, slot, monkeypatch):
    pins = root / ll.BATCH / slot / "input.pins"
    pins.parent.mkdir(parents=True, exist_ok=True)
    paths = [root / p for p in ll.inputs(slot)]
    pins.write_text("".join(f"{exp.digest(p)}  {p}\n" for p in paths))
    monkeypatch.setitem(ll.INPUT, slot, exp.digest(pins))


def historical(root, split, mode, events, monkeypatch):
    slot = f"{mode}-{split}"
    data, capture, record = (root / p for p in ll.inputs(slot))
    for p in (data, capture):
        p.parent.mkdir(parents=True)
    write(capture, *events)
    probe = mode == "h90"
    first = events[0]
    meta = {k: v for k, v in first["clips"][0].items() if k not in ("start", "end")}
    obs = dict(
        text="synthetic",
        model_id=binder.MODEL,
        compression_ratio=1.0,
        no_speech_prob=0.0,
        avg_logprob=-0.1,
        latency_ms=1.0,
    )
    write(
        data,
        dict(
            schema="nexa-synthetic-v1",
            id=first["id"],
            clip=0,
            sha256=first["sha256"],
            samples=14 * FRAME,
            reads=[obs, obs],
            latency_ms=1.0,
            cpu_ms=1.0,
            reread_ms=1.0,
            reread_padding_ms=320,
            **meta,
        ),
    )
    keys = measure.capture_keys({e["id"]: e for e in events})
    native = dict(
        git=next(iter(binder.SOURCES)),
        engine="turbo",
        state="complete",
        asr_input_sha256=keys["asr_input_sha256"],
        run_sha256=SHA,
        report_sha256=SHA,
        reads_sha256=SHA,
        capture_sha256=SHA,
        artifacts=dict.fromkeys(["report.json", "reads.jsonl", "capture.jsonl"], SHA),
    )
    models = {
        k: dict(files=3, sha256=v)
        for k, v in ll.rate_views.H90_MODELS.items()
        if k != "probe" or probe
    }
    for k in ("vad", "onnxruntime", binder.MODEL, exp.PARAKEET):
        models[k] = dict(files=1, sha256=SHA)
    write(
        record,
        dict(
            schema="nexa-synthetic-rebind-v1",
            scope="synthetic_mock_inputs_only",
            state="complete",
            asr_measured=False,
            timings_measured=False,
            production_authorized_by_report=False,
            asr_timing="historical",
            shadow_ms="new_capture",
            models=models,
            decoder_packages={},
            source=dict(git=ll.history.REBIND_GIT, dirty=False, runners={}),
            reference=dict(
                native=native,
                bank=dict(split=split, cases=2, manifest_sha256=binder.BANKS[split]),
                decoder=binder.DECODER | dict(cpu_threads=2),
                capture=ll.rate_views.H90 | dict(probe_min=0.9 if probe else None),
                capture_keys=keys,
            ),
            policy=dict(
                threshold=binder.THRESHOLD,
                probe_min=binder.PROBE_MIN if probe else None,
                settle_ms=0,
                probe_delay_ms=0,
            ),
            clips=1,
            changed_onset_flags=0,
            command_tail=dict(quiet=1, unknown=0, continued=0),
            cache_sha256=SHA,
            cache_report_sha256=SHA,
            capture_keys=keys,
            capture_sha256=exp.digest(capture),
            reads_sha256=exp.digest(data),
        ),
    )
    seal_run(root, slot, monkeypatch)


def archive(root, split, waves, events, monkeypatch):
    folder = root / f"rc24b-cache-{split}"
    folder.mkdir(exist_ok=True)
    path = folder / "inference.json"
    native = folder / "native.jsonl"
    side = folder / "native.jsonl.cache.json"
    key = dict(
        format=binder.CACHE,
        manifest=binder.BANKS[split],
        adapter=[SHA] * 3,
        arch="x86_64",
        ort=SHA,
        rate=16000,
        frame=FRAME,
        vad=SHA,
        primary=binder.PRIMARY,
        bank=True,
        probe=binder.PROBE,
    )
    bank = dict(key=key, waves=waves)
    write(
        path,
        dict(
            bank=bank, sha256=digest(json.dumps(bank, separators=(",", ":")).encode())
        ),
    )
    write(native, *events)
    write(
        side,
        dict(
            schema=binder.CACHE,
            mode="write",
            cases=2,
            frames=N * 2,
            parakeet="live",
            trace_wake_timing="native_ms",
            recorded_wake_sum_ms=N * 2 * 0.75,
            replay_lookup_sum_ms=None,
            pipeline_wall_sum_ms=100.0,
            policy=dict(
                threshold=binder.THRESHOLD, probe_min=binder.PROBE_MIN, settle_ms=0
            ),
            stored=key,
            requested=key,
            cache_sha256=exp.digest(path),
            capture_sha256=exp.digest(native),
        ),
    )
    monkeypatch.setitem(si.guard.CACHES, split, exp.digest(path))
    monkeypatch.setitem(si.NATIVE, split, (exp.digest(native), exp.digest(side)))


def setup(root, monkeypatch, split="tune", *, voiced_second=False):
    folder = root / split
    folder.mkdir(parents=True)
    cases, records = zip(
        *(make_wave(folder, i, voiced_second) for i in range(2)), strict=True
    )
    manifest = folder / "manifest.jsonl"
    write(manifest, *cases)
    monkeypatch.setattr(exp, "expected_grid", lambda *_: {c["id"] for c in cases})
    monkeypatch.setitem(ll.BANKS, split, len(cases))
    monkeypatch.setitem(binder.BANKS, split, exp.digest(manifest))
    monkeypatch.setattr(ll.history, "REBIND_RUNNERS", ll.fingerprint({}))
    for mode in ll.MODES:
        historical(
            root,
            split,
            mode,
            [event(c, i, mode) for i, c in enumerate(cases)],
            monkeypatch,
        )
    events = [event(c, i, "native") for i, c in enumerate(cases)]
    archive(root, split, list(records), events, monkeypatch)
    return list(records), events


@pytest.mark.parametrize("split", si.SPLITS)
def test_all_waves_including_empty_decisions(tmp_path, monkeypatch, split):
    root = tmp_path.resolve()
    setup(root, monkeypatch, split)
    cases, runs, decisions = si.load(root, split)
    first, second = list(cases)
    assert list(decisions) == list(cases)
    assert decisions[second] == []
    (choice,) = decisions[first]
    assert choice.reason == "initial"
    assert choice.cut == si.online.Cut(6, 20, 12, 28, 12)
    assert (choice.evidence.frame, choice.evidence.detector) == (13, "probe")
    assert list(runs) == ["cur", "h90"]
    for mode, run in runs.items():
        assert list(run.events) == [first, second]
        assert run.events[second]["clips"] == []
        assert list(run.reads) == [(first, 0)]
        assert len(run.reads[first, 0]["reads"]) == 2
        assert run.reads[first, 0]["kind"] == (5 if mode == "h90" else 1)
        assert run.link["cache_sha256"] != si.guard.CACHES[split]


def test_closed_islands_without_crossings_are_retained(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    setup(root, monkeypatch, voiced_second=True)
    cases, runs, decisions = si.load(root, "tune")
    _, silent_detector = cases
    assert all(not run.events[silent_detector]["clips"] for run in runs.values())
    assert decisions[silent_detector] == [
        si.online.Decision(si.online.Cut(6, 20, 12, 28, 12), "absent", None)
    ]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    waves, events = setup(root, monkeypatch)
    return root, waves, events


def test_only_verified_vad_changes_the_island(lab, monkeypatch):
    root, waves, events = lab
    for score in waves[0]["scores"]:
        score["vad"] = bits(0.1)
    archive(root, "tune", waves, events, monkeypatch)
    cases, runs, choices = si.load(root, "tune")
    assert list(choices.values()) == [[], []]
    assert runs["h90"].events[next(iter(cases))]["clips"]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("waves", "cache_wave"),
        ("events", "si1_wave_order"),
        ("wav", "cache_wave"),
        ("frames", "cache_frame"),
        ("pcm", "cache_pcm"),
        ("length", "si1_archive_wave"),
        ("vad", "cache_probability"),
        ("bool", "cache_bits"),
        ("primary", "cache_trace"),
        ("bank", "cache_trace"),
        ("probe", "cache_trace"),
        ("native_primary", "si1_trace"),
        ("native_secondary", "si1_trace"),
        ("native_time", "si1_trace"),
        ("old_schema", "si1_native_capture"),
        ("offset", "bad_clip"),
        ("score", "si1_clip"),
        ("extra", "si1_trace"),
    ],
)
def test_inner_parity_even_with_fresh_outer_pins(lab, monkeypatch, fault, reason):
    root, waves, events = lab
    signal = waves[0]["signal"]
    scores = waves[0]["scores"]
    trace = events[0]["trace"]
    clip = events[0]["clips"][0]
    mutate = {
        "waves": waves.reverse,
        "events": events.reverse,
        "wav": lambda: signal.update(wav=SHA),
        "frames": signal["frames"].reverse,
        "pcm": lambda: signal.update(pcm=SHA),
        "length": scores.pop,
        "vad": lambda: scores[3].update(vad=bits(float("nan"))),
        "bool": lambda: scores[3].update(vad=True),
        "primary": lambda: scores[3].update(primary=bits(0.2)),
        "bank": lambda: scores[3].update(bank=bits(0.2)),
        "probe": lambda: scores[13].update(probe=bits(0.89)),
        "native_primary": lambda: trace[1].__setitem__(0, 0.2),
        "native_secondary": lambda: trace[1].__setitem__(1, 0.2),
        "native_time": lambda: scores[3].update(native_wake_ms=bits(0.9)),
        "old_schema": lambda: clip.update(command_tail="quiet"),
        "offset": lambda: clip.update(start=1),
        "score": lambda: clip.update(score=0.91),
        "extra": lambda: scores[3].update(hidden=42),
    }
    mutate[fault]()
    archive(root, "tune", waves, events, monkeypatch)
    with pytest.raises(exp.Invalid, match=reason):
        si.load(root, "tune")


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "read"),
        ("policy", {}),
        ("recorded_wake_sum_ms", 1.5),
        ("frames", True),
        ("requested", {}),
        ("trace_wake_timing", "recorded_native_ms"),
        ("capture_sha256", SHA),
        ("cache_sha256", SHA),
        ("extra", "request"),
    ],
)
def test_inconsistent_native_metadata(lab, monkeypatch, field, value):
    root, _, _ = lab
    path = root / "rc24b-cache-tune/native.jsonl.cache.json"
    write(path, json.loads(path.read_bytes()) | {field: value})
    monkeypatch.setitem(si.NATIVE, "tune", (si.NATIVE["tune"][0], exp.digest(path)))
    with pytest.raises(exp.Invalid, match="si1_native"):
        si.load(root, "tune")


@pytest.mark.parametrize("mode", ll.MODES)
@pytest.mark.parametrize(
    "fault", ("order", "clip", "metadata", "primary", "secondary", "model")
)
def test_historical_alignment_at_both_ends(lab, monkeypatch, mode, fault):
    root, _, _ = lab
    slot = f"{mode}-tune"
    data, capture, record = (root / p for p in ll.inputs(slot))
    row = json.loads(data.read_bytes())
    link = json.loads(record.read_bytes())
    events = [json.loads(line) for line in capture.read_text().splitlines()]
    if fault == "order":
        events.reverse()
    elif fault == "clip":
        row["clip"] = False
    elif fault == "metadata":
        row["leading_speech_cut"] = True
    elif fault == "model":
        link["models"]["vad"]["sha256"] = "9" * 64
    else:
        events[0]["trace"][4][int(fault == "secondary")] = 0.2
    write(capture, *events)
    write(data, row)
    link.update(
        capture_sha256=exp.digest(capture),
        reads_sha256=exp.digest(data),
        capture_keys=measure.capture_keys({e["id"]: e for e in events}),
    )
    write(record, link)
    seal_run(root, slot, monkeypatch)
    with pytest.raises(exp.Invalid):
        si.load(root, "tune")


@pytest.mark.parametrize(
    "name",
    [
        "tune/manifest.jsonl",
        "tune/tune-0-000-0.wav",
        *(
            f"rc24b-cache-tune/{file}"
            for file in ("inference.json", "native.jsonl", "native.jsonl.cache.json")
        ),
        *(f"{ll.BATCH}/{m}-tune/input.pins" for m in ll.MODES),
        *(p for m in ll.MODES for p in ll.inputs(f"{m}-tune")),
    ],
)
def test_each_byte_pin_is_checked_before_use(lab, name, capsys):
    root, _, _ = lab
    path = root / name
    path.write_bytes(path.read_bytes() + b"HIDDEN_INPUT")
    with pytest.raises(exp.Invalid, match="invalid_pin"):
        si.load(root, "tune")
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("fault", ("symlink", "hardlink", "extra", "inside_git"))
def test_reject_aliases_and_extra_bank_files(lab, fault):
    root, _, _ = lab
    path = root / "tune/tune-0-000-0.wav"
    copy = root / "copy"
    if fault == "symlink":
        path.rename(copy)
        path.symlink_to(copy)
    elif fault == "hardlink":
        copy.hardlink_to(path)
    elif fault == "extra":
        (path.parent / "extra.wav").touch()
    else:
        (root / ".git").mkdir()
    with pytest.raises(exp.Invalid):
        si.load(root, "tune")


def test_revalidate_after_last_decision(lab, monkeypatch):
    root, _, _ = lab
    path = root / "rc24b-cache-tune/inference.json"
    segment = si.speech_islands.segment

    def changed(*args):
        result = segment(*args)
        os.utime(path, ns=(1, 1))
        return result

    monkeypatch.setattr(si.speech_islands, "segment", changed)
    with pytest.raises(exp.Invalid, match="si1_inputs_changed"):
        si.load(root, "tune")


def test_malformed_json_suppresses_raw_input_and_path(lab, monkeypatch, capsys):
    root, _, _ = lab
    slot = "cur-tune"
    path = root / ll.inputs(slot)[0]
    path.write_text('{"id": "HIDDEN_INPUT"')
    seal_run(root, slot, monkeypatch)
    with pytest.raises(exp.Invalid) as exc:
        si.load(root, "tune")
    assert str(exc.value) == "si1_input" and exc.value.__suppress_context__
    assert capsys.readouterr() == ("", "")


def test_deny_other_splits_and_relative_paths_before_open():
    for split in ("blind", "controls", "../tune", True):
        with pytest.raises(exp.Invalid, match="si1_split"):
            si.load(Path("."), split)
    with pytest.raises(exp.Invalid, match="si1_root"):
        si.load(Path("."), "tune")
