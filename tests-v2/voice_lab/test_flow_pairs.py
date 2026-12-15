"""Synthetic S16 marker fixtures for the two-source native reader."""

import io
import struct
import wave
from collections import Counter

import corpus
import experiment as exp
import flow_pairs as lab
import flow_pairs_bank as bank
import pytest
import rebind_reads as binder
import recognize
import test_experiment as fake

F = bank.FRAME
B = bank.BLOCK


def test_72_fixed_pairs_use_every_request_and_control_wording_without_repeating_waveforms():
    cases = {
        f"{s}-{v}-{n:03}-{p}": dict(request=label != "none")
        for s in ("tune", "guard")
        for v in range(3)
        for n, (_, label) in enumerate(corpus.phrases(s))
        for p in range(3)
    }
    pairs = bank.plan(cases)
    assert pairs == bank.plan(dict(reversed(list(cases.items()))))
    assert Counter(k for k, _, _ in pairs) == dict(
        requests=24, control_first=24, control_last=24
    )
    keys = [key for _, a, b in pairs for key in (a, b)]
    assert len(set(keys)) == 144 and len(pairs) * len(bank.GAPS) == bank.TOTAL == 360
    for split, n in (("tune", 17), ("guard", 48)):
        chosen = [key.split("-") for key in keys if key.startswith(split)]
        assert {int(k[2]) for k in chosen} == set(range(n))
        assert len(set(Counter(k[1] for k in chosen).values())) == 1
        assert len(set(Counter(k[3] for k in chosen).values())) == 1
        if split == "guard":
            assert all(k[3] == "2" for k in chosen if int(k[2]) in (15, 16))
    assert not any("-90-" in key for key in keys)


def source(tmp, split, monkeypatch):
    root = fake.bank(tmp / split, split)
    path = next(root.glob("*.wav"))
    start = 1 if split == "tune" else 400
    blocks = [
        struct.pack("<h", n + start) * F if n not in (1, 47) else bank.EMPTY
        for n in range(101)
    ]
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(b"".join(blocks))
    manifest = root / "manifest.jsonl"
    case = exp.read_json(manifest) | dict(
        pause_ms=0,
        onset=30 * F + 320,
        end=34 * F + 320,
        samples=len(blocks) * F,
        sha256=exp.digest(path),
    )
    fake.write(manifest, case)
    monkeypatch.setitem(binder.BANKS, split, exp.digest(manifest))
    return root, case


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(
        exp, "version", lambda cmd: fake.HEAD if "rev-parse" in cmd else ""
    )
    monkeypatch.setattr(exp, "expected_grid", lambda split, *_: {f"{split}-0-000-0"})
    tune, a = source(tmp_path, "tune", monkeypatch)
    guard, b = source(tmp_path, "guard", monkeypatch)
    monkeypatch.setattr(
        bank, "plan", lambda cases: [("control_last", a["id"], b["id"])]
    )
    monkeypatch.setattr(bank, "PAIRS", 1)
    monkeypatch.setattr(bank, "TOTAL", 5)
    return tune, guard, bank.read(tune, a), bank.read(guard, b)


def test_reader_headers_exact_gap_bodies_noise_and_whole_long_reference(pair):
    _, _, x, y = pair
    for z in (x, y):
        assert z.replaced == (1, 47)
        samples = struct.unpack(f"<{F}h", z.data[B : 2 * B])
        assert sum(samples) == 0 and set(samples) == {-12, 12}
    for n, gap in enumerate(bank.GAPS):
        args = (x, y, 0, "control_last", n)
        case, row, data = bank.pair(*args)
        assert bank.pair(*args) == (case, row, data)
        assert recognize.ID.fullmatch(case["id"]) and case["sha256"] == bank.digest(
            data
        )
        with wave.open(io.BytesIO(data), "rb") as wav:
            assert wav.getparams()[:4] == (1, 2, 16000, case["samples"])
            pcm = wav.readframes(case["samples"])
        assert len(pcm) % B == 0
        a, b = row["zones"]
        assert b["onset"] // F - (a["end"] + F - 1) // F == gap
        assert (
            a["onset"] == x.case["onset"]
            and len(pcm) // 2 - b["end"] == y.case["samples"] - y.case["end"]
        )
        for zone, item in zip(row["zones"], (x, y), strict=True):
            assert (
                pcm[zone["onset"] * 2 : zone["end"] * 2]
                == item.data[item.case["onset"] * 2 : item.case["end"] * 2]
            )
        if gap == 96:
            assert pcm == x.data + y.data


def test_no_modification_of_digital_blank_inside_a_body(pair):
    tune, _, x, _ = pair
    path = tune / (x.case["id"] + ".wav")
    data = path.read_bytes()
    i = 44 + 31 * B
    path.write_bytes(data[:i] + bank.EMPTY + data[i + B :])
    with pytest.raises(exp.Invalid, match="changed_wave"):
        bank.read(tune, x.case)
    changed = bank.read(tune, x.case | dict(sha256=exp.digest(path)))
    assert changed.data[31 * B : 32 * B] == bank.EMPTY and changed.replaced == (1, 47)


def generate(tmp, pair):
    tune, guard, _, _ = pair
    root = tmp / "pairs"
    args = ["generate", str(root), "--tune", str(tune), "--guard", str(guard)]
    status = lab.main(args)
    run = exp.read_json(root / "run.json")
    assert status == 0 and run["state"] == "complete", run
    return root, run, args


def test_generate_refuses_overwrite_and_revalidates_bank_and_zone_manifest(
    pair, tmp_path
):
    root, run, args = generate(tmp_path, pair)
    assert len(recognize.indexed(root / "manifest.jsonl")) == 5
    assert len(recognize.indexed(root / "zones.jsonl")) == 5
    assert run["protocol"]["cases"] == 5
    assert run["protocol"]["manifest_sha256"] == exp.digest(root / "manifest.jsonl")
    assert run["protocol"]["zones_sha256"] == exp.digest(root / "zones.jsonl")
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in root.iterdir())
    assert lab.main(args) == 2
    assert (
        bank.build(*pair[:2], root, compare=True)["protocol_sha256"]
        == run["protocol_sha256"]
    )
    with (root / "zones.jsonl").open("ab") as f:
        f.write(b" ")
    with pytest.raises(exp.Invalid, match="manifest_mismatch"):
        bank.build(*pair[:2], root, compare=True)


def test_reject_unknown_or_replaced_banks_and_duplicate_bodies(pair, tmp_path):
    tune, guard, x, _ = pair
    with pytest.raises(exp.Invalid, match="identical_bodies"):
        bank.pair(x, x, 0, "requests", 0)
    with pytest.raises(exp.Invalid, match="wrong_bank"):
        bank.sources(tmp_path / "other", guard)
    with (guard / "manifest.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(exp.Invalid, match="unregistered_bank"):
        bank.sources(tune, guard)
