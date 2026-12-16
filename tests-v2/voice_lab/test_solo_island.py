"""No models, household services or recordings. Artificial signed PCM only."""

import json
import struct
import wave

import pytest

import recognize
import solo_island as si
import speech_islands_stream as online

K = "tune-0-001-0"
REV = "c" * 40
VERSIONS = {"ctranslate2": "4.9.1"}
DECODER = "tests-v2/voice_lab/recognize.py"


def view(start=1, end=2, decided=3):
    return online.Decision(
        online.Cut(start, end, start, decided, 0), "prefix_short", None
    )


def fixture(tmp_path, monkeypatch):
    bank = tmp_path / "tune"
    bank.mkdir()
    path = bank / (K + ".wav")
    n = si.FRAME
    tone = [-32768, -1, 32767, 0] * (n // 4)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(b"\0\0" * n + struct.pack("<" + "h" * n, *tone) + b"\0\0" * n)
    wav = si.exp.digest(path)
    cases = {K: dict(id=K, sha256=wav, samples=3 * n)}
    cuts = list(si.segments(cases, {K: [view()]}))
    (bank / "manifest.jsonl").write_bytes(si.encoded(cases[K]))
    manifest = si.exp.digest(bank / "manifest.jsonl")
    monkeypatch.setitem(si.binder.BANKS, "tune", manifest)
    directory = tmp_path / "result"
    directory.mkdir()
    cap = directory / "segments.jsonl"
    cap.write_bytes(si.encoded(cuts[0]))
    info = dict(
        git=REV,
        runner=si.RUNNERS[DECODER],
        capture=si.exp.digest(cap),
        manifest=manifest,
        device="cuda",
        mode="frozen",
        options=si.frozen.OPTIONS.copy(),
        packages=VERSIONS.copy(),
        rows=1,
        load_ms=5,
        rss_sample_max_mib=12,
        gpu_sample_max_mib=15,
    )
    row = dict(
        schema="nexa-synthetic-v1",
        id=K,
        clip=0,
        start=n,
        end=2 * n,
        samples=n,
        sha256=wav,
        latency_ms=10,
        cpu_ms=5,
        pcm_f32le_sha256=recognize.pcm_digest(x / 32768 for x in tone),
        reads=[
            dict(
                text="",
                latency_ms=9,
                compression_ratio=1,
                avg_logprob=-0.6,
                no_speech_prob=0.2,
                model_id=si.nbest.MODEL,
            )
        ],
    )
    return directory, bank, cases, cuts, info, row


def checked(data, duplicates=1):
    directory, bank, cases, cuts, info, row = data
    (directory / "reads.jsonl").write_bytes(si.encoded(row) * duplicates)
    (directory / "reads.meta.json").write_bytes(si.encoded(info))
    return si.verified_reads(directory, bank, cases, cuts, "tune", REV, VERSIONS)


def test_keep_missing_and_not_named():
    cases = {K: dict(samples=4 * si.FRAME, sha256="e" * 64)}
    assert list(si.segments(cases, {K: []}))[0]["clips"] == []
    assert list(si.segments(cases, {K: [view()]}))[0]["clips"] == [
        {"start": si.FRAME, "end": 2 * si.FRAME}
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"other": []},
        {K: [view(), view()]},
        {K: [view(0, 3, 2)]},
        {K: [view(0, 0)]},
        {K: [view(False, 1)]},
        {K: [view(0, 1.0)]},
        {K: [view(-1, 1)]},
        {K: [view(0, 1, 4)]},
    ],
)
def test_invalid_layout(bad):
    with pytest.raises(si.Invalid):
        list(si.segments({K: dict(samples=3 * si.FRAME, sha256="e" * 64)}, bad))


def test_exact_signed_sample_and_empty_hypothesis(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    rows, info = checked(data)
    assert list(rows) == [(K, 0)]
    assert rows[K, 0]["reads"][0]["text"] == ""
    assert info == data[4]
    assert sorted(si.inventory(data[0])) == sorted(si.FILES)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("samples", 42),
        ("start", 0),
        ("end", si.FRAME),
        ("clip", True),
        ("sha256", "f" * 64),
        ("cpu_ms", -1),
        ("pcm_f32le_sha256", "a" * 64),
        ("kind", 5),
        ("reads", []),
        ("id", K + "1"),
    ],
)
def test_reject_modified_read(tmp_path, monkeypatch, field, bad):
    data = fixture(tmp_path, monkeypatch)
    data[-1][field] = bad
    with pytest.raises(si.Invalid):
        checked(data)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("git", "a" * 40),
        ("capture", "e" * 64),
        ("runner", "e" * 64),
        ("manifest", "d" * 64),
        ("device", "cpu"),
        ("mode", "native"),
        ("options", dict(si.frozen.OPTIONS, hints=True)),
        ("packages", {}),
        ("rows", True),
        ("load_ms", -1),
        ("rss_sample_max_mib", "1"),
        ("extra", 1),
    ],
)
def test_reject_modified_policy(tmp_path, monkeypatch, field, bad):
    data = fixture(tmp_path, monkeypatch)
    data[-2][field] = bad
    with pytest.raises(si.Invalid):
        checked(data)


def test_duplicate_slots_or_unknown_artifacts(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    with pytest.raises(si.Invalid):
        checked(data, 2)
    extra = data[0] / "extra"
    extra.write_bytes(b"")
    with pytest.raises(si.Invalid):
        si.inventory(data[0])
    extra.unlink()
    row = data[0] / "reads.jsonl"
    row.unlink()
    row.symlink_to(data[0] / "segments.jsonl")
    with pytest.raises(si.Invalid):
        si.inventory(data[0])


def test_denies_unpinned_directory_and_gpu(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(si.Invalid):
        si.invoke(root, root, root)
    with pytest.raises(si.Invalid):
        si.run(root, root / "blind", None)
    existing = root / "si1-used"
    existing.mkdir()
    with pytest.raises(si.Invalid):
        si.run(root, existing, None)
    assert existing.exists()


def test_report_requires_external_pin_and_checks_regenerated_body(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    dest = root / "si1-test"
    calls = []
    monkeypatch.setattr(si, "weights", lambda root: {})
    monkeypatch.setattr(si, "source", lambda: dict(git=REV))

    def mock(root, split, directory, source_id, previous):
        calls.append((split, previous is not None))
        if previous is None:
            directory.mkdir()
        return dict(meta=dict(rows=0), scores=dict(n=1))

    monkeypatch.setattr(si, "evaluate", mock)
    si.run(root, dest, None)
    path = dest / "report.json"
    sha = si.exp.digest(path)
    with pytest.raises(si.Invalid):
        si.run(root, dest, "a" * 64)
    assert len(calls) == 3
    monkeypatch.setattr(
        si, "weights", lambda root: pytest.fail("offline must not touch model")
    )
    si.run(root, dest, sha)
    assert calls[3:] == [(k, True) for k in si.nbest.SPLITS]
    raw = json.loads(path.read_bytes())
    assert raw["production_authorized_by_report"] is False
    raw["groups"]["guard"]["scores"]["n"] = 2
    path.write_bytes(si.encoded(raw))
    with pytest.raises(si.Invalid):
        si.run(root, dest, si.exp.digest(path))


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("untrusted example", "invalid_input"),
        ("si1_location", "si1_location"),
        ("si1_location\nextra", "invalid_input"),
    ],
)
def test_cli_failure_has_a_closed_vocabulary(
    tmp_path, monkeypatch, capsys, reason, expected
):
    def failed(*args):
        raise si.Invalid(reason)

    monkeypatch.setattr(si, "run", failed)
    monkeypatch.setattr(si.os, "umask", lambda _: 0o077)
    assert si.main([str(tmp_path), str(tmp_path / "si1-trial")]) == 2
    assert capsys.readouterr().err == "SI1 rechazado " + expected + "\n"


def test_failed_run_does_not_publish_or_clobber(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    dest = root / "si1-failed"
    sibling = root / "si1-prior"
    sibling.mkdir()
    monkeypatch.setattr(si, "weights", lambda root: {})
    monkeypatch.setattr(si, "source", lambda: dict(git=REV))

    def failed(*args):
        raise si.Invalid("fixture")

    monkeypatch.setattr(si, "evaluate", failed)
    with pytest.raises(si.Invalid):
        si.run(root, dest, None)
    assert list(root.iterdir()) == [sibling]
