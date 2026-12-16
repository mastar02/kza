"""PC4-C synthetic capture, alignment, clock, provenance and output failures."""

import io
import wave
from copy import deepcopy

import numpy as np
import pytest

import ambient_contrast as lab
import ambient_contrast_inputs as src
import test_probe_links as links
import test_rearm_proof as prior
from experiment import Invalid
from hybrid_run import encode, sha
from rearm_proof_inputs import FRAME as F


def clip(raw, start=0, end=1):
    data = np.frombuffer(raw, "<i2")[start * F : end * F]
    return dict(
        kind=2,
        ordinal=0,
        parent=None,
        **dict.fromkeys(src.FLAGS, False),
        start=start * F,
        end=end * F,
        samples=len(data),
        pcm_sha256=sha((data.astype("<f4") / 32768).tobytes()),
        interrupted=None,
        capped=None,
        clipped_samples=int(np.sum(np.abs(data.astype(int)) >= 32441)),
    )


def observed(frames):
    return dict(
        **dict.fromkeys(src.COUNTS, 0),
        period_us=80000,
        wall_us=frames * 80000,
        late_us=[0] * frames,
        clips=[],
    )


def events(current, batch):
    return {
        key: dict(
            schema="nexa-synthetic-ambient-v1",
            id=key,
            sha256=event["sha256"],
            frames=event["frames"],
            index=i,
            batch=batch,
            batches=src.BATCHES,
            observation=observed(event["frames"])
            if i * src.BATCHES // src.bank.TOTAL == batch
            else None,
        )
        for i, (key, event) in enumerate(current.items())
    }


def save(folder, name, raw):
    (folder / name).write_bytes(raw)
    return sha(raw)


def launch(folder, current, side, adjust=None):
    folder.mkdir()
    pins = {
        name: save(folder, name, code + b"\n")
        for name, code in (("commit", b"a" * 40), ("binary.sha256", b"b" * 64))
    }
    for i in range(src.BATCHES):
        base = f"{i:02}.jsonl"
        rows = events(current, i)
        if adjust:
            adjust(rows)
        pins[base] = save(folder, base, b"".join(map(encode, rows.values())))
        aux = base + ".cache.json"
        pins[aux] = save(folder, aux, encode(side | dict(capture_sha256=pins[base])))
    return save(
        folder, "output.pins", "".join(f"{v}  {k}\n" for k, v in pins.items()).encode()
    )


def test_twelve_batches_thirty_each_against_real_cache_validator(tmp_path, monkeypatch):
    side = prior.fixtures(monkeypatch)["sides"]["current"]
    key = side["stored"]
    current = {
        f"wave-{i}": dict(
            sha256=sha(str(i).encode()), frames=2, trace=[[0, 0, 1.25]] * 2
        )
        for i in range(360)
    }
    side.update(cases=360, frames=720, recorded_wake_sum_ms=900)
    folder = tmp_path / "batch"
    pin = launch(folder, current, side)
    producer = src.inventory(folder, pin)
    assert len(producer["pins"]) == 26
    assert list(src.acquire(folder, producer, current, key)) == list(current)
    (folder / "00.jsonl").write_bytes(b"")
    with pytest.raises(Invalid, match="digest"):
        src.acquire(folder, producer, current, key)
    (folder / "12.jsonl").touch()
    with pytest.raises(Invalid, match="batch_files"):
        src.inventory(folder, pin)
    (folder / "12.jsonl").unlink()
    (folder / "01.jsonl").unlink()
    with pytest.raises(Invalid, match="batch_files"):
        src.inventory(folder, pin)


@pytest.mark.parametrize(
    "fault",
    [
        "skip",
        "duplicate",
        "foreign",
        "swapped",
        "renumber",
        "boolean",
        "frame",
        "sha",
        "residual",
        "short",
    ],
)
def test_even_repinned_batches_require_complete_disjoint_ownership(fault):
    current = {str(i): dict(sha256="a" * 64, frames=3) for i in range(360)}
    rows = events(current, 0)
    selected = {}
    item = rows["0"]
    if fault == "skip":
        item["observation"] = None
    if fault == "duplicate":
        selected["1"] = {}
    if fault == "foreign":
        rows["30"]["observation"] = observed(3)
    if fault == "swapped":
        rows["0"] = rows.pop("0")
    if fault == "renumber":
        item["batch"] = 1
    if fault == "boolean":
        item["index"] = False
    if fault == "frame":
        item["frames"] = 4
    if fault == "sha":
        item["sha256"] = "b" * 64
    if fault == "residual":
        rows["35"]["text"] = "no"
    if fault == "short":
        del rows["359"]
    with pytest.raises(Invalid):
        src.batch(rows, 0, current, selected)


@pytest.mark.parametrize(
    "change",
    [
        dict(late_us=[1, 0]),
        dict(late_us=[80001, 0, 0]),
        dict(late_us=[0, -1, 0]),
        dict(late_us=[False, 0, 0]),
        dict(period_us=80000.0),
        dict(wall_us=239999),
        dict(guard=4),
        dict(selected=1),
        dict(dropped=False),
        dict(extra=None),
    ],
)
def test_strict_clock_and_counter_contract(change):
    src.clock(observed(3) | dict(late_us=[80000, 0, 0]), 3)
    with pytest.raises(Invalid):
        src.clock(observed(3) | change, 3)


def test_pcm_matches_are_unique_exact_and_aligned():
    data = np.zeros((2, F), dtype="<i2")
    data[1, :5] = [-32768, -32441, 32440, 32441, 32767]
    raw = data.tobytes()
    second = clip(raw, 1, 2)
    first = clip(raw)
    assert second["clipped_samples"] == 4
    pcm = src.clips(
        raw,
        [
            first | dict(kind=1),
            second | dict(kind=3, ordinal=1, has_parent=True, parent=0),
        ],
    )
    assert pcm[F] == -1 and pcm[F + 4] == np.float32(32767 / 32768)
    with pytest.raises(Invalid, match="ambiguous_clip_location"):
        src.clips(raw + raw, [second])
    for patch in (
        dict(parent=0, has_parent=True),
        dict(parent=False),
        dict(ordinal=False),
        dict(kind=True),
        dict(start=F + 1),
        dict(end=2 * F - 1, samples=F - 1),
        dict(clipped_samples=3),
        dict(samples=0),
        dict(capped=False),
        dict(interrupted=False),
        dict(leading_speech_cut=0),
        dict(pcm_sha256=first["pcm_sha256"]),
        dict(text="no"),
    ):
        with pytest.raises(Invalid):
            src.clips(raw, [second | patch])
    with pytest.raises(Invalid):
        src.clips(raw, [first | dict(after_snapshot=True), second | dict(ordinal=1)])


@pytest.mark.parametrize("data", [b'{"id":"a","id":"b"}', b'{"id":"x"}\n{"id":"x"}'])
def test_duplicate_json_values_and_identifiers(data):
    with pytest.raises(Invalid):
        src.rows(data)


def test_pc3_to_cold_replay_with_one_artificial_wave(tmp_path, monkeypatch):
    args = links.fixture(monkeypatch)
    key = prior.ID
    base = tmp_path / "rc27pairs1"
    runs = tmp_path / "rc34rapace2"
    cache = tmp_path / "rc27flow1"
    for folder in (base, runs, cache):
        folder.mkdir()
    raw = args["pcm"][key]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, len(raw) // 2, "NONE", ""))
        wav.writeframes(raw)
    wav_hash = save(base, key + ".wav", buf.getvalue())
    case = args["cases"][key]
    case["sha256"] = wav_hash
    labels = args["labels"][key]
    labels["sha256"] = wav_hash
    manifest = save(base, "manifest.jsonl", encode(case))
    save(base, "zones.jsonl", encode(labels))
    monkeypatch.setattr(src.grid, "MANIFEST", manifest)
    monkeypatch.setitem(src.history.MANIFEST, src.PAIRS, manifest)
    args["records"][0]["signal"]["wav"] = wav_hash
    for arm, side in args["sides"].items():
        args["streams"][arm][key]["sha256"] = wav_hash
        side["requested"]["manifest"] = side["stored"]["manifest"] = manifest
        side["follow_report"]["cases"][0]["sha256"] = wav_hash
    links.seal(monkeypatch, args)
    old = {}
    for arm, side in args["sides"].items():
        name = src.OLD[arm][0]
        digest = save(runs, name + ".jsonl", encode(args["streams"][arm][key]))
        side["capture_sha256"] = digest
        old[arm] = (name, digest, save(runs, name + ".jsonl.cache.json", encode(side)))
    monkeypatch.setattr(src, "OLD", old)
    side = deepcopy(args["sides"]["current"])
    ordered = {k: side["stored"][k] for k in src.history.KEY_ORDER}
    bank = dict(key=ordered, waves=args["records"])
    archive = prior.compact(dict(sha256=sha(prior.compact(bank)), bank=bank))
    assert save(cache, "scores.json", archive) == src.history.CACHE[src.PAIRS]
    del side["source_clock"], side["follow_report"]
    monkeypatch.setattr(src.bank, "TOTAL", 1)
    monkeypatch.setattr(src, "BATCHES", 1)

    def adjust(rows):
        rows[key]["observation"]["clips"] = [clip(raw, 110, 175)]

    folder = tmp_path / "native"
    pin = launch(folder, args["streams"]["current"], side, adjust)
    archive = src.load(tmp_path, folder, pin)

    def cold(samples):
        assert len(samples) == 65 * F
        probe = [0.0] * 65
        probe[30] = 0.99
        return dict(primary=[0.0] * 65, probe=probe), {}

    [result] = lab.measure(tmp_path, archive, cold)
    assert b"synthetic_text_must_not_escape" not in encode(result)
    assert result["positions"]["second"]["metrics"]["strict_new_clean"]
    assert not result["positions"]["first"]["metrics"]["eligible"]
    src.recheck(tmp_path, folder, archive)
    (base / (key + ".wav")).write_bytes(b"")
    with pytest.raises(Invalid, match="digest"):
        src.recheck(tmp_path, folder, archive)


def test_cli_verify_replays_report_and_never_overwrites(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "lots"
    folder.mkdir()
    calls = []

    def scenario(*args):
        calls.append(args)
        return dict(synthetic_only=True)

    monkeypatch.setattr(lab, "evaluate", scenario)
    args = [str(tmp_path), str(folder), "a" * 64, "pc4c-trial"]
    assert lab.main(args) == 0
    path = tmp_path / "pc4c-trial.json"
    digest = capsys.readouterr().out.strip()
    assert digest == sha(path.read_bytes())
    assert lab.main(args + ["--verify", digest]) == 0
    assert capsys.readouterr().out.strip() == digest and len(calls) == 2
    assert lab.main(args) == 2
    path.write_bytes(encode(dict(synthetic_only=False)))
    for seal in (digest, sha(path.read_bytes())):
        assert lab.main(args + ["--verify", seal]) == 2
    assert capsys.readouterr().out == "PC4-C rejected\n" * 3
