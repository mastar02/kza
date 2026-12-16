"""Exercise the real bank and pin contracts with deterministic numerical markers."""

import json
from collections import Counter
from types import SimpleNamespace

import direct_wishes as cli
import direct_wishes_bank as bank
import experiment as exp
import measure
import numpy as np
import pytest
import recognize
import test_experiment as fake
from paired_brain_io import lines


def test_exact_grid_and_balanced_disjoint_splits():
    assert (
        bank.plan()
        == "df09affdc10bf346ac39acc9d9233e0da7d4a489b08efed916eda4fb185462e1"
    )
    seen = set()
    voices = set()
    for split in bank.SPLITS:
        schedule = list(bank.schedule(split))
        assert len(schedule) == cli.SIZES[split]
        current = {r["voice"] for _, r in schedule}
        assert not current & voices
        voices |= current
        assert len(current) == (3 if split == "tune" else 2)
        assert Counter(r["seed"] % 4 for _, r in schedule) == dict.fromkeys(
            range(4), len(schedule) // 4
        )
        phrases = list(bank.scripts(split))
        wishes = [s for s in phrases if s.role == "wish"]
        assert Counter(s.direction for s in wishes) == {"on": 6, "off": 6}
        assert Counter(s.family for s in wishes) == dict.fromkeys(bank.STEMS, 4)
        assert sum("por favor" in s.text for s in wishes) == 6
        assert sum("las luces" in s.text for s in wishes) == 6
        assert [sum(v in s.text for s in wishes) for v in (*bank.ON, "apagues")] == [
            2,
            2,
            2,
            6,
        ]
        negatives = [s for s in phrases if s.role == "negative"]
        assert len({s.family for s in negatives}) == 18
        assert all(s.expected == "none" for s in negatives)
        for _, r in schedule:
            key = r["id"]
            assert recognize.ID.fullmatch(key) and not key.startswith("blind-")
            measure.check_case(key, r | dict(onset=0, end=10, samples=10))
            assert r["seed"] not in seen
            seen.add(r["seed"])
            if r["background"]:
                assert r["background"]["voice"] in current - {r["voice"]}
                assert not r["request"]
    assert len(seen) == 540 and len(voices) == 5


def test_simultaneous_marker_has_known_delay_and_relative_level():
    first = np.full(10000, 0.1, np.float32)
    other = np.full(9000, 0.05, np.float32)
    combined = bank.combine(first, other)
    assert len(combined) == bank.OFFSET + len(other)
    np.testing.assert_allclose(combined[: bank.OFFSET], 0.1)
    np.testing.assert_allclose(combined[bank.OFFSET : 10000], 0.17)
    np.testing.assert_allclose(combined[10000:], 0.07)
    short = bank.combine(first, other[:1200])
    assert len(short) == len(first)
    np.testing.assert_allclose(short[bank.OFFSET : bank.OFFSET + 1200], 0.17)
    np.testing.assert_allclose(short[bank.OFFSET + 1200 :], 0.1)
    np.testing.assert_allclose(first, 0.1)
    with pytest.raises(exp.Invalid):
        bank.combine(first, np.zeros(400))


@pytest.fixture
def sample(tmp_path, monkeypatch):
    voices = tmp_path / "voices"
    voices.mkdir()
    for k in bank.voices.pins():
        (voices / k).write_text(k)
    stamps = {p.name: exp.digest(p) for p in voices.iterdir()}
    monkeypatch.setattr(bank.voices, "pins", lambda: stamps)
    monkeypatch.setattr(
        exp, "version", lambda cmd: fake.HEAD if "rev-parse" in cmd else ""
    )
    monkeypatch.setattr(
        bank,
        "metadata",
        lambda: dict.fromkeys(("piper-tts", "numpy", "onnxruntime", "scipy"), "test"),
    )
    monkeypatch.setattr(
        bank.voices,
        "voice",
        lambda files, spec: lambda text: np.full(4600, len(text) / 1000, np.float32),
    )

    def mix(speech, background, seed, profile, pause):
        start = 38400 + 320 * (seed % 4)
        end = start + len(speech)
        size = ((end + 1279) // 1280 + 66) * 1280
        pcm = np.zeros(size, np.float32)
        pcm[start:end] = speech
        pcm[:3] = np.array([(seed >> 8 * i) & 255 for i in range(3)]) / 32768.0
        return pcm, dict(onset=start, end=end, samples=size, pause_ms=pause, clipped=0)

    monkeypatch.setattr(bank.corpus, "mix", mix)
    schedule = bank.schedule
    monkeypatch.setattr(
        bank,
        "schedule",
        lambda s: (
            (v, r)
            for v, r in schedule(s)
            if v == 0 and int(r["id"].split("-")[2]) in (0, 12, 18, 27)
        ),
    )
    monkeypatch.setattr(cli, "SIZES", dict.fromkeys(bank.SPLITS, 8))
    return SimpleNamespace(mode="generate", root=tmp_path / "new", voices=voices)


@pytest.fixture
def signed(sample):
    report = cli.run(sample)
    return sample.root, report["run_sha256"]


def test_repeatable_generation_and_required_external_pin(sample, capsys):
    args = ["generate", str(sample.root), "--voices", str(sample.voices)]
    assert cli.main(args) == 0
    message = json.loads(capsys.readouterr().out)
    assert (
        cli.main(["verify", str(sample.root), "--sha256", message["run_sha256"]]) == 0
    )
    assert json.loads(capsys.readouterr().out) == message
    with pytest.raises(SystemExit):
        cli.main(["verify", str(sample.root)])
    assert cli.main(args) == 2
    assert sample.root.stat().st_mode & 0o777 == 0o700
    sample.root = sample.root.parent / "repeat"
    assert cli.run(sample) == message


@pytest.mark.parametrize(
    "fault",
    [
        "bank",
        "manifest",
        "wave",
        "wrong_label",
        "order",
        "extra",
        "symlink",
        "bounds",
        "source",
        "versions",
        "alias",
    ],
)
def test_reject_tampering_even_with_recomputed_hashes(signed, fault, capsys):
    root, pin = signed
    run = root / "run.json"
    data = exp.read_json(run)
    manifest = root / "tune" / "manifest.jsonl"
    rows = list(lines(manifest))
    if fault == "bank":
        pin = "0" * 64
    elif fault == "manifest":
        manifest.write_text("private marker")
    elif fault == "wave":
        next(manifest.parent.glob("*.wav")).write_text("private marker")
    elif fault == "extra":
        (manifest.parent / "unexpected.wav").write_text("private marker")
    elif fault == "symlink":
        path = next(manifest.parent.glob("*.wav"))
        other = root / "link"
        path.rename(other)
        path.symlink_to(other)
    else:
        if fault == "wrong_label":
            rows[0]["expected"] = "off"
        elif fault == "order":
            rows.reverse()
        elif fault == "bounds":
            rows[0]["onset"] += 1
        elif fault == "source":
            data["source"]["dirty"] = True
        elif fault == "alias":
            a, b = rows[:2]
            (manifest.parent / (b["id"] + ".wav")).write_bytes(
                (manifest.parent / (a["id"] + ".wav")).read_bytes()
            )
            b["sha256"] = a["sha256"]
        else:
            data["versions"] = {}
        fake.write(manifest, *rows)
        data["manifest_sha256"]["tune"] = exp.digest(manifest)
        fake.write(run, data)
        pin = exp.digest(run)
    assert cli.main(["verify", str(root), "--sha256", pin]) == 2
    out, err = capsys.readouterr()
    assert not out and str(root) not in err and "marker" not in err


def test_changed_asset_fails_before_model_or_output(sample, monkeypatch):
    next(sample.voices.iterdir()).write_text("changed")
    monkeypatch.setattr(bank, "metadata", lambda: pytest.fail("unbound model"))
    with pytest.raises(exp.Invalid):
        cli.run(sample)
    assert not sample.root.exists()
