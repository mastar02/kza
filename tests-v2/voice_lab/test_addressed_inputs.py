"""BA15-I. Synthetic files with real manifests, cache seals, traces and meters."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import addressed_inputs as data
from experiment import Invalid
from hybrid_run import encode, sha
from name_cover import native_score as f32
from test_addressed_probe import _sample
from test_live_cache import archive, write
from test_live_inputs import _side
from test_rearm_proof import bits

LABELS = ("forward", "reverse")
ARMS = ("current", "observe", "veto")
N = 112


def _banks(root, rows, monkeypatch):
    records = []
    labels = tuple(c for c in data.bank.grid() if c["id"] in rows)
    monkeypatch.setattr(data.bank, "_cases", lambda: labels)
    cases = {}
    for i, label in enumerate(labels):
        k = label["id"]
        pcm = np.repeat(np.arange(1 + i, N + 1 + i, dtype="<i2"), 1280)
        wav = data.bank.io.to_wave(pcm.tobytes())
        for name in ("ba15-bank-a", "ba15-bank-b"):
            (root / name).mkdir(mode=0o700, exist_ok=True)
            write(root / name / f"{k}.wav", wav)
        cases[k] = label | dict(
            samples=pcm.size,
            onset=38400 + 320 * (label["seed"] % 4),
            end=(N - 66) * 1280,
            sha256=sha(wav),
            clipped=0,
        )
        floats = pcm.astype("<f4") / 32768
        signal = dict(
            id=k,
            wav=sha(wav),
            pcm=sha(floats.tobytes()),
            frames=[sha(frame.tobytes()) for frame in floats.reshape(-1, 1280)],
        )
        scores = [
            dict(
                vad=bits(0.11),
                primary=bits(0.15),
                bank=bits(0.25),
                probe=bits(0.98 if i == 24 else 0.02),
                native_wake_ms=bits(1.25),
            )
            for i in range(N)
        ]
        records.append(dict(signal=signal, scores=scores))
    raw = b"".join(map(encode, cases.values()))
    for name in ("ba15-bank-a", "ba15-bank-b"):
        write(root / name / "manifest.jsonl", raw)
    monkeypatch.setattr(data, "MANIFEST", sha(raw))
    monkeypatch.setattr(data, "CASES", len(cases))
    monkeypatch.setattr(data, "FRAMES", N * len(cases))
    return cases, records


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    rows, runs, meters = _sample((0, "hit"), (12, "miss"))
    cases, records = _banks(root, rows, monkeypatch)
    for i, run in enumerate(runs):
        for arm in ARMS:
            for k, event in run[arm].items():
                event.update(
                    sha256=cases[k]["sha256"],
                    frames=N,
                    trace=[[f32(0.15), 0.25, 1.25] for _ in range(N)],
                    max_wake_ms=1.25,
                    peak=f32(0.15),
                    secondary=0.25,
                )
                for clip in event["clips"]:
                    clip["shadow_ms"] += i
    key = dict(
        format=data.binder.CACHE,
        manifest=data.MANIFEST,
        adapter=list(data.cache.format_v1.NEW_ADAPTERS),
        ort=data.ORT,
        arch="x86_64",
        rate=16000,
        frame=1280,
        vad=data.VAD,
        primary=list(data.binder.PRIMARY),
        bank=True,
        probe=list(data.binder.PROBE),
    )
    asset = write(root / "assets/example", b"synthetic")
    inputs = f"{asset}  assets/example\n".encode()
    monkeypatch.setattr(data.cache, "ASSETS", sha(inputs))
    return SimpleNamespace(
        root=root,
        cases=cases,
        inputs=inputs,
        runs=runs,
        native=deepcopy(runs[0]["observe"]),
        meters=meters,
        bank=dict(key=key, waves=records),
    )


def _seal(lab, tag, files):
    folder = lab.root / tag
    commit, binary = (
        ("1" * 40, "2" * 64) if tag == data.NATIVE else ("3" * 40, "4" * 64)
    )
    files.update(
        {
            "executable.sha256": (binary + "\n").encode(),
            "commit": (commit + "\n").encode(),
            "inputs": lab.inputs,
        }
    )
    pins = [f"{write(folder/name, raw)}  {name}\n" for name, raw in files.items()]
    for name in files:
        if name.endswith(".time"):
            write(folder / name.replace(".time", ".log"), b"unconsumed")
    return tag, write(folder / "CHECKSUMS", "".join(pins).encode()), commit, binary


def _publish(lab, alter_side=None):
    raw = archive(lab.bank)

    def record(name, events, arm, meter=None, *, native=False):
        body = b"".join(map(encode, events.values()))
        side = _side(arm, native)
        key = lab.bank["key"]
        side.update(
            schema=data.binder.CACHE,
            capture_sha256=sha(body),
            cache_sha256=sha(raw),
            stored=key,
            requested=key if arm != "current" else key | dict(probe=None),
            recorded_wake_sum_ms=1.25 * data.FRAMES,
            pipeline_wall_sum_ms=1.3 * data.FRAMES,
            cases=len(lab.cases),
            frames=data.FRAMES,
            parakeet="live",
        )
        side["policy"].update(
            threshold=data.binder.THRESHOLD,
            probe_delay_ms=0,
            probe_min=None if arm == "current" else data.binder.PROBE_MIN,
        )
        if meter is not None:
            side[data.live.REPORT]["cases"] = meter
        if alter_side:
            alter_side(name, side)
        return {
            name + ".jsonl": body,
            name + ".jsonl.cache.json": encode(side),
            name + ".time": b"1050.00 25.11 3.80 4000\n",
        }

    fresh = record("native-ba15-bank-a", lab.native, "observe", native=True)
    fresh["ba15-bank-a.json"] = raw
    copies = {}
    for i, order in enumerate((ARMS, ARMS[::-1])):
        for arm in order:
            copies.update(
                record(
                    f"{LABELS[i]}-ba15-bank-a-{arm}",
                    lab.runs[i][arm],
                    arm,
                    lab.meters[i].get(arm),
                )
            )
    return lab.root, _seal(lab, data.NATIVE, fresh), _seal(lab, data.REPLAY, copies)


def test_complete_forward_and_reverse_share_one_sealed_archive(lab):
    args = _publish(lab)
    cases, run, metrics = data.load(*args)
    assert cases == lab.cases
    assert run == lab.runs[0] and run != lab.runs[1] and tuple(run) == ARMS
    assert metrics["frames"] == 2 * N
    assert metrics["native_cost"]["wall_s"] == 1050
    assert metrics["native_cost"]["replay_lookup_sum_ms"] is None
    assert "probe_screen" not in metrics["native_cost"]["policy"]
    for label in LABELS:
        assert metrics["native_observe"][label]["different_waves"] == 0
        assert tuple(metrics["replay_cost"][label]) == ARMS
        assert metrics["replay_cost"][label]["veto"]["policy"]["probe_screen"] == "veto"
    assert metrics["comparison"]["vetoes"] == ["internal_control"]
    assert metrics["comparison"]["production_authorized_by_report"] is False
    seals = metrics["seals"]
    assert (len(seals["native_files"]), len(seals["replay_files"])) == (7, 21)
    assert seals["native"] == list(args[1]) and seals["replay"] == list(args[2])
    assert (
        seals["cache"] == sha(archive(lab.bank)) and seals["manifest"] == data.MANIFEST
    )
    assert all(k.encode() not in encode(metrics) for k in cases)


def test_divergences_are_reported_without_projecting_a_success(lab):
    k = next(iter(lab.cases))
    lab.native[k]["clips"][0]["solo"] = False
    lab.runs[1]["veto"][k]["guard"] = 1
    _, _, metrics = data.load(*_publish(lab))
    for label in LABELS:
        parity = metrics["native_observe"][label]
        assert parity["different_waves"] == 1
        assert parity["differences_by_field"] == {"clip_solo": 1}
    assert "repeat_veto" in metrics["comparison"]["vetoes"]


@pytest.mark.parametrize("which", ["native", "forward", "reverse"])
def test_even_identical_second_delivery_cannot_be_hidden_by_first_clip_parity(
    lab, which
):
    events = (
        lab.native if which == "native" else lab.runs[LABELS.index(which)]["observe"]
    )
    e = next(iter(events.values()))
    e.update(selected=2, detected=2, clips=e["clips"] * 2)
    with pytest.raises(Invalid, match="ba15_multiple_deliveries"):
        data.load(*_publish(lab))


@pytest.mark.parametrize(
    "field,bad,reason",
    [
        ("vad", bits(1.01), "cache_probability"),
        ("probe", bits(float("inf")), "cache_probability"),
        ("vad", False, "cache_bits"),
        ("probe", None, "cache_bits"),
        ("native_wake_ms", bits(-1), "timing_ms"),
        ("primary", bits(-0.5), "cache_probability"),
        ("bank", bits(float("nan")), "cache_probability"),
        ("primary", bits(0.145), "trace_mismatch"),
        ("bank", bits(0.24), "trace_mismatch"),
        ("native_wake_ms", bits(1.1), "trace_mismatch"),
        ("wrong", 0, "cache_trace"),
    ],
)
def test_resealed_cache_validates_every_frame_not_just_peaks(lab, field, bad, reason):
    lab.bank["waves"][-1]["scores"][-1][field] = bad
    with pytest.raises(Invalid, match=reason):
        data.load(*_publish(lab))


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("adapter", data.cache.format_v1.OLD_ADAPTERS, "cache_mismatch"),
        ("manifest", "0" * 64, "cache_mismatch"),
        ("ort", "0" * 64, "ba15_cache"),
        ("vad", "0" * 64, "ba15_cache"),
        ("primary", data.binder.PROBE, "cache_mismatch"),
        ("probe", None, "cache_mismatch"),
        ("bank", 1, "cache_mismatch"),
    ],
)
def test_matching_sidecars_and_cache_still_need_the_pinned_recipe(
    lab, field, value, reason
):
    lab.bank["key"][field] = value
    with pytest.raises(Invalid, match=reason):
        data.load(*_publish(lab))


@pytest.mark.parametrize(
    "issue,reason",
    [
        ("pcm", "pcm_digest"),
        ("frame", "frame_digest"),
        ("wav", "cache_signal"),
        ("permutation", "trace_inventory"),
        ("duplicate", "duplicate_trace"),
        ("short", "trace_mismatch"),
        ("other_bank", "ba15_wav"),
        ("missing", "case_order"),
        ("row_order", "case_order"),
        ("meter", "screen_inventory"),
        ("drift", "trace_mismatch"),
    ],
)
def test_missing_or_unbound_evidence_is_not_a_wave_with_no_activation(
    lab, issue, reason
):
    waves = lab.bank["waves"]
    last = waves[-1]["signal"]
    arm = lab.runs[-1]["current"]
    if issue in ("pcm", "wav"):
        last[issue] = waves[0]["signal"][issue]
    elif issue == "frame":
        last["frames"].reverse()
    elif issue == "permutation":
        waves.reverse()
    elif issue == "duplicate":
        last["id"] = waves[0]["signal"]["id"]
    elif issue == "short":
        waves[-1]["scores"].pop()
    elif issue == "other_bank":
        write(lab.root / "ba15-bank-b" / (last["id"] + ".wav"), b"changed")
    elif issue == "missing":
        del arm[last["id"]]
    elif issue == "row_order":
        lab.runs[-1]["current"] = dict(reversed(arm.items()))
    elif issue == "meter":
        lab.meters[-1]["veto"].pop()
    elif issue == "drift":
        # Keep every maximum, and even the total replay clock, unchanged.
        arm[last["id"]]["trace"][-1][1] = 0.1
    with pytest.raises(Invalid, match=reason):
        data.load(*_publish(lab))


@pytest.mark.parametrize(
    "which", ["inventory", "assets", "extra", "absent", "producer", "sha", "order"]
)
def test_inventory_must_match_the_two_producers_and_both_passes(lab, which):
    root, native, replay = _publish(lab)
    run = root / data.REPLAY
    if which == "inventory":
        replay = replay[0], "f" * 64, *replay[2:]
    elif which == "producer":
        native = (*native[:2], *replay[2:])
    elif which == "assets":
        write(root / "assets/example", b"changed")
    elif which == "extra":
        write(run / "other.jsonl", b"extra")
    elif which == "absent":
        (run / "reverse-ba15-bank-a-current.time").unlink()
    elif which == "sha":
        write(run / "reverse-ba15-bank-a-veto.jsonl", b"changed")
    elif which == "order":
        path = run / "CHECKSUMS"
        lines = path.read_bytes().splitlines(keepends=True)
        lines[9], lines[12] = lines[12], lines[9]
        replay = replay[0], write(path, b"".join(lines)), *replay[2:]
    with pytest.raises(Invalid):
        data.load(root, native, replay)


@pytest.mark.parametrize(
    "name,change,reason",
    [
        (
            "native-ba15-bank-a",
            lambda s: s.update(trace_wake_timing="recorded_native_ms"),
            "native_timing",
        ),
        (
            "native-ba15-bank-a",
            lambda s: s["policy"].update(probe_screen="observe"),
            "cache_mismatch",
        ),
        (
            "forward-ba15-bank-a-observe",
            lambda s: s.update(cache_sha256="0" * 64),
            "capture_identity",
        ),
        (
            "forward-ba15-bank-a-current",
            lambda s: s.update(capture_sha256="0" * 64),
            "cache_mismatch",
        ),
        (
            "reverse-ba15-bank-a-veto",
            lambda s: s["policy"].update(probe_screen="observe"),
            "probe_header",
        ),
        (
            "reverse-ba15-bank-a-observe",
            lambda s: s.update(recorded_wake_sum_ms=0.0),
            "cache_timing",
        ),
    ],
)
def test_resealed_sidecars_are_checked_for_the_correct_producer(
    lab, name, change, reason
):
    def alter(stem, side):
        if name == stem:
            change(side)

    args = _publish(lab, alter)
    with pytest.raises(Invalid, match=reason):
        data.load(*args)


def test_saturation_is_disallowed_even_in_two_matching_verified_banks(lab, monkeypatch):
    k = next(iter(lab.cases))
    # Model one real rail consistent with the pre-quantization clip count.
    wav = (lab.root / data.BANK / (k + ".wav")).read_bytes()
    wav = wav[:-2] + b"\xff\x7f"
    lab.cases[k].update(clipped=1, sha256=sha(wav))
    raw = b"".join(map(encode, lab.cases.values()))
    monkeypatch.setattr(data, "MANIFEST", sha(raw))
    for name in ("ba15-bank-a", "ba15-bank-b"):
        write(lab.root / name / (k + ".wav"), wav)
        write(lab.root / name / "manifest.jsonl", raw)
    with pytest.raises(Invalid, match="ba15_population"):
        data._cases(lab.root)
