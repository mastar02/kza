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
