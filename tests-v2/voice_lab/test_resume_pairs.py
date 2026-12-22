"""FP192-A. Two marker signals, the five real gaps and no inference."""

import wave

import pytest

import resume_pairs as lab
import test_bridge_continuous as bridge
import test_flow_pairs as generator
from experiment import Invalid
from name_cover import native_score
from test_flow_pairs_analysis import bits, wave_record
from test_rearm_proof import compact

pair = generator.pair
F = lab.bank.FRAME


def probability(i, j):
    # Distinguish position, frame and column, including exact silence.
    return ((37 * i + j) % 101) / 100


@pytest.fixture
def sample(tmp_path, pair, monkeypatch):
    folder = tmp_path / "rc27pairs1"
    folder.mkdir()
    data = dict(cases=[], labels=[], cur=[], sub=[])
    records = []
    for i, _ in enumerate(lab.bank.GAPS):
        case, row, wav = lab.bank.pair(*pair[2:], 0, "control_last", i)
        (folder / (case["id"] + ".wav")).write_bytes(wav)
        data["cases"].append(case)
        data["labels"].append(row)
        record = wave_record(folder, case)
        for j, score in enumerate(record["scores"]):
            score.update(vad=bits(probability(i, j)), native_wake_ms=bits(1.0))
        records.append(record)
        frames = len(record["scores"])
        for name, clips in (("cur", []), ("sub", [bridge.clip(text="canary")])):
            data[name].append(
                dict(
                    **bridge.event(clips),
                    id=case["id"],
                    sha256=case["sha256"],
                    frames=frames,
                    threshold=bridge.THRESHOLD,
                    peak=0.6,
                    secondary=0.25,
                    max_wake_ms=1.0,
                    trace=[[0.6, 0.25, 1.0] for _ in range(frames)],
                )
            )

    def seal(**change):
        # Rebind the outer fixture pins even for deliberately inconsistent
        # contents, so that the targeted internal check has to reject them.
        bridge.write(tmp_path, data, monkeypatch)
        stored = lab.pcm.parse(lab.ba8._read(tmp_path, lab._CURRENT))["stored"]
        key = {k: stored[k] for k in lab.proof.KEY_ORDER} | change
        bank = dict(key=key, waves=records)
        raw = compact(dict(sha256=lab.bank.digest(compact(bank)), bank=bank))
        (tmp_path / lab._ARCHIVE).write_bytes(raw)
        monkeypatch.setitem(lab.proof.CACHE, lab.proof.PAIRS, lab.bank.digest(raw))
        bridge.write(tmp_path, data, monkeypatch)
        return tmp_path

    return data, records, seal


def test_exact_vad_in_original_order_then_unaligned_zones(sample, monkeypatch):
    _, _, seal = sample
    calls = []
    check_wave, labels = lab.proof.wave, lab.ba8.labels

    def observed(key, events, *args):
        for event in events.values():
            assert event.keys() == {"id", "sha256", "frames", "trace", "clips"}
            assert all(c.keys() == {"start", "end"} for c in event["clips"])
        calls.append(key)
        return check_wave(key, events, *args)

    def annotated(root, cases):
        assert calls == list(cases)
        return labels(root, cases)

    monkeypatch.setattr(lab.proof, "wave", observed)
    monkeypatch.setattr(lab.ba8, "labels", annotated)
    rows = lab.inventory(seal())
    assert type(rows) is tuple and len(rows) == 5
    for i, (row, gap) in enumerate(zip(rows, (4, 8, 24, 40, 96), strict=True)):
        assert row == (
            f"tune-90-000-{i}",
            tuple(native_score(probability(i, j)) for j in range(106 + gap)),
            gap,
            (
                (30 * F + 320, 34 * F + 320, True),
                ((35 + gap) * F + 320, (39 + gap) * F + 320, False),
            ),
        )


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("missing", "cache_size"),
        ("short_grid", "manifest"),
        ("all_reversed", "pair_order"),
        ("order", "cache_signal"),
        ("key", "cache_key"),
        ("trace", "cache_trace"),
        ("frame", "frame_digest"),
        ("pcm", "pcm_digest"),
        ("vad", "cache_probability"),
        ("boolean", "cache_bits"),
        ("events", "case_order"),
        ("zones", "zone_order"),
        ("gap", "wrong_gap"),
        ("request", "zone"),
        ("body", "zone_pcm"),
    ],
)
def test_resealed_inconsistent_inputs_are_not_repaired(sample, fault, reason):
    data, records, seal = sample
    score = records[0]["scores"][0]
    signal = records[0]["signal"]
    if fault == "missing":
        records.pop()
    elif fault == "short_grid":
        for rows in data.values():
            rows.pop()
        records.pop()
    elif fault == "all_reversed":
        for rows in data.values():
            rows.reverse()
        records.reverse()
    elif fault == "order":
        records.reverse()
    elif fault == "trace":
        score["native_wake_ms"] = bits(1.5)
    elif fault == "frame":
        signal["frames"].reverse()
    elif fault == "pcm":
        signal["pcm"] = "0" * 64
    elif fault == "vad":
        score["vad"] = bits(float("nan"))
    elif fault == "boolean":
        score["vad"] = False
    elif fault == "events":
        data["cur"].reverse()
    elif fault == "zones":
        data["labels"].reverse()
    elif fault == "gap":
        data["labels"][0]["separation_samples"] += 1
    elif fault == "request":
        data["labels"][0]["zones"][0]["request"] = 1
    elif fault == "body":
        # Keep lengths, gaps, references and frame boundaries consistent.
        for row in data["labels"]:
            for z in row["zones"]:
                z["onset"] += 1
                z["end"] += 1
    root = seal(vad="e" * 64) if fault == "key" else seal()
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.inventory(root)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        (lab.ba8.MANIFEST, "identity"),
        (lab.ba8.ZONES, "identity"),
        ("rc27flow1/sub.jsonl", "identity"),
        (lab._CURRENT, "identity"),
        (lab._ARCHIVE, "digest"),
        ("rc27pairs1/tune-90-000-0.wav", "digest"),
    ],
)
def test_changes_after_scoring_are_rejected(sample, monkeypatch, name, reason):
    root = sample[2]()
    labels = lab.ba8.labels

    def changed(root, cases):
        rows = labels(root, cases)
        with (root / name).open("ab") as file:
            file.write(b" ")
        return rows

    monkeypatch.setattr(lab.ba8, "labels", changed)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.inventory(root)


def test_repeated_aligned_clip_in_authenticated_wave(sample, tmp_path):
    data, records, seal = sample
    folder = tmp_path / "rc27pairs1"
    case = data["cases"][0]
    path = folder / (case["id"] + ".wav")
    with wave.open(str(path), "rb") as src:
        params = src.getparams()
        raw = bytearray(src.readframes(src.getnframes()))
    block = lab.bank.BLOCK
    raw[5 * block : 7 * block] = raw[block : 3 * block]
    with wave.open(str(path), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(raw)
    digest = lab.bank.digest(path.read_bytes())
    for rows in data.values():
        rows[0]["sha256"] = digest
    records[0]["signal"] = wave_record(folder, case)["signal"]
    root = seal()
    with pytest.raises(Invalid, match="^ambiguous_clip_location$"):
        lab.inventory(root)


def test_same_recording_under_different_ids_is_not_another_gap(sample, tmp_path):
    data, records, seal = sample
    first, other = (case["id"] for case in data["cases"][:2])
    folder = tmp_path / "rc27pairs1"
    (folder / (other + ".wav")).write_bytes((folder / (first + ".wav")).read_bytes())
    for rows in data.values():
        rows[1] = rows[0] | {"id": other}
    records[1] = records[0] | {"signal": records[0]["signal"] | {"id": other}}
    root = seal()
    with pytest.raises(Invalid, match="^duplicate_pair_pcm$"):
        lab.inventory(root)
