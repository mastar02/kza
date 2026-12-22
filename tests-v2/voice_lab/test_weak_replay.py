"""NV701. Replay synthetic WAVs through both passes, without model sessions."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
import weak_bound as replay

N = 20
KEYS = ("c", "a", "d", "b")  # Deliberately not lexicographic.
SCORES = ({12: 0.625, 18: 1.0}, {16: 0.75}, {12: 1.0}, {})
CACHED = ({12: 1.0}, {}, {12: 0.625}, {12: 1.0})


def _trace(entries):
    return [entries.get(tick, 0.0) for tick in range(1, N + 1)]


def _write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return sha(body)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    # Retain the actual pin, inode, WAV, WN4, scan and replay checks. The
    # full FT58-W cardinality and binary packing are tested separately.
    root = tmp_path.resolve()
    wake = replay.wake
    models = root / "assets/models"
    folder = models / "wakeword"
    vad = models / "vad/silero_vad.onnx"
    front = {k: _write(folder / k, k.encode()) for k in wake.FRONT}
    p12 = _write(folder / wake.REFERENCE, b"synthetic")
    monkeypatch.setattr(wake, "FRONT", front)
    monkeypatch.setattr(wake, "P12", p12)
    monkeypatch.setattr(replay.native.binder, "PROBE", [p12, *front.values()])
    monkeypatch.setattr(replay.weak.front.hf, "VAD", _write(vad, b"vad"))

    raw, cases, cached = {}, {}, {}
    for i, key in enumerate(KEYS):
        frames = np.arange(N, dtype="<i2") * 10 + (i + 1)
        raw[key] = np.repeat(frames, 1280).tobytes()
        pin = _write(root / "tune" / f"{key}.wav", to_wave(raw[key]))
        cases[key] = dict(id=key, split="tune", samples=N * 1280, sha256=pin)
        cached[key] = tuple(
            replay.native.Frame(0.0, 0.25, 0.5, p) for p in _trace(CACHED[i])
        )

    lab = SimpleNamespace(
        root=root,
        cases=cases,
        raw=raw,
        cache=cached,
        vad=vad,
        folder=folder,
        scans=[],
        loads=[],
        summaries=[],
        on_scan=lambda: None,
    )

    def stream(paths):
        assert paths == {k: folder / k for k in (*front, wake.REFERENCE)}
        lab.scans.append([])
        run = lab.scans[-1]

        def vectors(pcm):
            i = int(pcm[0] * 32768) - 1
            run.append(KEYS[i])
            lab.on_scan()
            return _trace(SCORES[i])

        return vectors

    def detector(path):
        assert path == folder / wake.REFERENCE
        lab.loads.append("p12")
        return lambda w: w[-1]

    class Vad:
        def run(self, names, feeds):
            return np.ones((1, 1), np.float32), feeds["state"]

    def engine(where):
        assert where == root
        lab.loads.append("vad")
        return Vad()

    def summarize(bank, first, pins):
        lab.summaries.append((bank, first, pins))
        return dict(continue_verifier=False)

    monkeypatch.setattr(replay.ba.journey, "_bank", lambda _: deepcopy(lab.cases))
    monkeypatch.setattr(replay, "_cache", lambda *_: lab.cache.copy())
    monkeypatch.setattr(wake, "Stream", stream)
    monkeypatch.setattr(wake, "detector", detector)
    monkeypatch.setattr(replay.weak.front, "engine", engine)
    monkeypatch.setattr(replay.weak_ideal, "summarize", summarize)
    return lab


def test_replays_from_pcm_in_both_orders_and_scores_only_once(lab):
    got = replay.evaluate(lab.root)
    assert lab.scans == [list(KEYS), list(reversed(KEYS))]
    assert sorted(lab.loads) == ["p12", "p12", "vad", "vad"]
    # Native P12 is earlier, absent, absent and spurious, respectively.
    # Include the first two distinct, left-padded clips in both schedule seals.
    expected = {}
    for i, key in enumerate(KEYS):
        pcm = lab.raw[key]
        tick = (16, 16, None, None)[i]
        first = (18, None, 12, None)[i]
        expected[key] = dict(
            pcm=sha(pcm),
            scores=sha(np.asarray(_trace(SCORES[i]), dtype="<f4").tobytes()),
            first=dict(p12=first, segmental=tick, union=tick or first),
            window=sha(bytes(3 * 2560) + pcm[: 16 * 2560]) if tick else None,
            changed_scores=(2, 1, 1, 1)[i],
            native_first=(12, None, None, 12)[i],
        )
    assert lab.summaries == [
        (
            lab.cases,
            {k: row["first"] for k, row in expected.items()},
            {k: sha(v) for k, v in lab.raw.items()},
        )
    ]
    rows = list(expected.items())
    assert got == dict(
        schema="nexa-synthetic-nv700-v1",
        plan=replay.PLAN,
        ort="1.24.3",
        cache=replay.CACHE,
        bank=sha(encode(list(lab.cases.items()))),
        schedule_sha256=[sha(encode(rows)), sha(encode(rows[::-1]))],
        passes=2,
        scores_source="wk266_pcm",
        score_differences=5,
        first_differences=3,
        windows=2,
        continue_verifier=False,
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "partial",
        "order",
        "substitute",
        "window",
        "scores",
        "pcm",
        "first",
        "native_first",
        "changed_scores",
    ],
)
def test_pass_must_be_complete_and_identical_per_key(lab, monkeypatch, reverse, fault):
    original = replay._pass

    def tamper(*args):
        rows = original(*args)
        if args[-1] is reverse:
            if fault == "partial":
                rows.popitem()
            elif fault == "order":
                rows = dict(reversed(rows.items()))
            elif fault == "substitute":
                rows["c"], rows["a"] = rows["a"], rows["c"]
            else:
                # Swap one column only. Its distribution is preserved.
                a, b = rows["c"], rows["a"]
                a[fault], b[fault] = b[fault], a[fault]
        return rows

    monkeypatch.setattr(replay, "_pass", tamper)
    reason = "schedule" if fault in ("partial", "order") else "unstable"
    with pytest.raises(Invalid, match=f"^nv700_{reason}$"):
        replay.evaluate(lab.root)
    assert not lab.summaries


@pytest.mark.parametrize("run", [1, 2])
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("wave", "sm1_replaced"),
        ("model", "nv700_drift"),
        ("bank", "nv700_drift"),
        ("error", "nv700_failed"),
    ],
)
def test_last_read_in_each_direction_is_checked(lab, run, fault, reason):
    def change():
        if len(lab.scans) == run and len(lab.scans[-1]) == len(KEYS):
            if fault == "bank":
                lab.cases = dict(reversed(lab.cases.items()))
            elif fault == "error":
                raise OSError("synthetic failure")
            else:
                path = lab.vad if fault == "model" else lab.root / "tune/c.wav"
                replacement = lab.root / "replacement"
                replacement.write_bytes(path.read_bytes())
                replacement.replace(path)  # Identical bytes, different inode.

    lab.on_scan = change
    with pytest.raises(Invalid, match=f"^{reason}$"):
        replay.evaluate(lab.root)
    assert len(lab.scans) == run
    assert not lab.summaries


def test_pass_cannot_change_the_in_memory_manifest_even_if_disk_is_unchanged(
    lab, monkeypatch
):
    original = replay._pass

    def alter(root, cases, *args):
        rows = original(root, cases, *args)
        cases["a"]["samples"] += 1280
        return rows

    monkeypatch.setattr(replay, "_pass", alter)
    with pytest.raises(Invalid, match="^nv700_drift$"):
        replay.evaluate(lab.root)
    assert not lab.summaries


def test_diagnostic_cache_is_rechecked_before_summarizing(lab):
    def change():
        if len(lab.scans) == 2:
            lab.cache["b"] = lab.cache["a"]

    lab.on_scan = change
    with pytest.raises(Invalid, match="^nv700_cache_drift$"):
        replay.evaluate(lab.root)
    assert not lab.summaries


@pytest.mark.parametrize(
    "fault", ["plan", "vad", "p12", "gate", "ort", "frame", "window", "front"]
)
def test_incompatible_sources_fail_before_reading(lab, monkeypatch, fault):
    if fault == "plan":
        monkeypatch.setattr(replay, "PLAN", "0" * 64)
    elif fault == "vad":
        lab.vad.write_bytes(b"other")
    elif fault == "p12":
        monkeypatch.setattr(
            replay.native.binder, "PROBE", ["0" * 64, *replay.native.binder.PROBE[1:]]
        )
    elif fault == "gate":
        monkeypatch.setattr(replay.native.binder, "PROBE_MIN", 0.90)
    elif fault == "ort":
        monkeypatch.setattr(replay.weak.front, "ORT", "other")
    elif fault == "frame":
        monkeypatch.setattr(replay.ba.grid, "FRAME", 640)
    elif fault == "window":
        monkeypatch.setattr(replay.wake.fit, "WINDOW", 11)
    else:
        (lab.folder / next(iter(replay.wake.FRONT))).write_bytes(b"other")
    reason = "input_changed" if fault == "front" else "nv700_contract"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        replay.evaluate(lab.root)
    assert not lab.scans and not lab.summaries


def test_only_absolute_canonical_roots_start_a_pass(lab):
    for root in (lab.root.relative_to(lab.root.parent), lab.root / "tune" / ".."):
        with pytest.raises(Invalid, match="^nv700_root$"):
            replay.evaluate(root)
    assert not lab.scans and not lab.summaries


def _inventory(monkeypatch, count=1204, frames=156963):
    # Equal-length neighbours have distinct content. Use interleaved NumPy
    # rows to bind all four f32 channels independently of the struct packer.
    n, extra = divmod(frames, count)
    data, cases, parts = {}, {}, []
    for i in range(count):
        key = f"wave-{i}"
        row = replay.native.Frame(0.0, 0.25, 0.5, i / 2048)
        data[key] = (row,) * (n + (i < extra))
        cases[key] = dict(samples=1280 * len(data[key]))
        parts.extend(
            (key.encode(), b"\0", np.asarray(row, "<f4").tobytes() * len(data[key]))
        )
    monkeypatch.setattr(replay, "CACHE", sha(b"".join(parts)))
    monkeypatch.setattr(replay.native, "load", lambda _: data)
    return cases, data


@pytest.mark.parametrize(
    ("count", "frames"), [(1204, 156963), (1203, 156963), (1204, 156962)]
)
def test_exact_grid_required_even_with_matching_seal(
    tmp_path, monkeypatch, count, frames
):
    cases, data = _inventory(monkeypatch, count, frames)
    if (count, frames) == (1204, 156963):
        assert replay._cache(tmp_path, cases) == data
    else:
        with pytest.raises(Invalid, match="^nv700_cache$"):
            replay._cache(tmp_path, cases)


@pytest.mark.parametrize(
    "fault", ["order", "length", "swap", "vad", "primary", "bank", "probe"]
)
def test_cache_is_keyed_ordered_and_bit_exact(tmp_path, monkeypatch, fault):
    cases, data = _inventory(monkeypatch)
    a, b = "wave-0", "wave-1"
    if fault == "order":
        cases = dict(reversed(cases.items()))
    elif fault == "length":
        cases[a]["samples"] += 1
    elif fault == "swap":
        data[a], data[b] = data[b], data[a]
    else:
        row = data[b][-1]
        # Even a signed zero must change the digest.
        value = -0.0 if fault == "vad" else 0.0
        data[b] = (*data[b][:-1], row._replace(**{fault: value}))
    reason = fault if fault in ("order", "length") else "cache"
    with pytest.raises(Invalid, match=f"^nv700_{reason}$"):
        replay._cache(tmp_path, cases)
