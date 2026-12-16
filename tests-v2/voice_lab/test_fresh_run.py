"""Offline checks of the boundary between HF2 generation and inference."""

from importlib import import_module

import pytest

from experiment import Invalid

np = pytest.importorskip("numpy")
run = import_module("fresh_run")
fw = import_module("fresh_wake")
bankio = import_module("fresh_bank")


@pytest.fixture()
def sample(tmp_path):
    case = next(fw.grid())
    row, raw = fw.render(case, lambda *_: np.tile([0.02, -0.025], 4000))
    data = bankio.to_wave(raw)
    path = tmp_path / (case.key + ".wav")
    path.write_bytes(data)
    return path, case, {"metadata": row, "sha256": run.sha(data)}, raw


def test_exact_pcm(sample):
    path, case, entry, raw = sample
    pcm = run.signal(path, case, entry)
    assert pcm.dtype == np.float32 and not pcm.flags.writeable
    assert (
        pcm.tobytes()
        == (np.frombuffer(raw, "<i2").astype(np.float32) / 32768).tobytes()
    )


@pytest.mark.parametrize("fault", ["swap", "link", "length", "identity", "rate", "pcm"])
def test_mismatch(sample, fault):
    path, case, entry, _ = sample
    data = bytearray(path.read_bytes())
    if fault == "swap":
        data[-1] ^= 1
        path.write_bytes(data)
    elif fault == "link":
        path.symlink_to(path.rename(path.with_suffix(".bin")))
    elif fault == "length":
        entry["metadata"]["samples"] += 1
    elif fault == "identity":
        case = list(fw.grid())[1]
    else:
        data[24 if fault == "rate" else -1] ^= 1
        path.write_bytes(data)
        entry["sha256"] = run.sha(data)
    with pytest.raises(Invalid):
        run.signal(path, case, entry)


def test_no_publication_on_failure(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    dest = root / "new"
    argv = [
        "--assets",
        str(root),
        "--bank",
        str(root / "bank"),
        "--weights",
        str(root / "weights"),
        "--seal",
        "x" * 64,
        "--output",
        str(dest),
    ]

    def fail(*args):
        raise Invalid("no details escape")

    monkeypatch.setattr(run, "run", fail)
    assert run.main(argv) == 1 and not dest.exists()
    out = capsys.readouterr()
    assert out.err.strip() == "hf2_run_failed" and not out.out
    monkeypatch.setattr(run, "run", lambda *_: {"synthetic": True})
    assert run.main(argv) == 0
    data = dest.read_bytes()
    assert dest.stat().st_mode & 0o777 == 0o600
    assert run.main(argv) == 1 and dest.read_bytes() == data
    with pytest.raises(FileExistsError):
        bankio.publish(dest, b"replacement")
    assert dest.read_bytes() == data and list(root.iterdir()) == [dest]


@pytest.mark.parametrize(
    "fault",
    ["seal", "reserve", "recipe", "subset", "manifest_link", "wave_link", "extra"],
)
def test_only_closed_synthetic_grid(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()
    bank = root / "bank"
    bank.mkdir()
    assets, weights = root / "assets", root / "weights"
    weights.write_bytes(b"weights")
    path = bank / "manifest.json"
    recipe = fw.recipe()
    waves = {case.key: {"sha256": run.sha(b"wave")} for case in fw.grid()}
    monkeypatch.setattr(run, "WAVES", run.sha(run.encode(waves)))
    monkeypatch.setattr(run, "PIPER", run.sha(run.encode({})))
    monkeypatch.setattr(run.runner, "LM1", run.digest(weights))
    monkeypatch.setattr(run.ref, "source", lambda: {})
    monkeypatch.setattr(
        run.ref,
        "fixed_inputs",
        lambda *_: pytest.fail("must reject before loading models"),
    )
    if fault == "recipe":
        recipe["items"][0]["text"] = "changed"
    if fault == "subset":
        waves.popitem()
    data = run.encode(
        dict(
            schema="nexa-fresh-bank-v1",
            synthetic_only=fault != "reserve",
            production_authorized_by_report=False,
            calls=880,
            recipe=recipe,
            waves=waves,
            models={},
        )
    )
    path.write_bytes(data)
    if fault == "manifest_link":
        path.symlink_to(path.rename(root / "target"))
    if fault in {"wave_link", "extra"}:
        for key in waves:
            audio = bank / (key + ".wav")
            audio.write_bytes(b"wave")
        if fault == "wave_link":
            audio.symlink_to(audio.rename(root / "old"))
        else:
            (bank / "extra").touch()
    expected = {
        "seal": "hf2_seal",
        "manifest_link": "hf2_manifest",
        "wave_link": "hf2_wave_changed",
        "extra": "hf2_files",
    }
    with pytest.raises(Invalid, match=expected.get(fault, "hf2_sealed_inputs")):
        run.inventory(assets, weights, bank, run.sha(b"" if fault == "seal" else data))
