"""Tiny paired Rust-format archives and signed integer test ramps only."""

from copy import deepcopy
import io
from struct import pack, unpack
from types import SimpleNamespace
import wave

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_live_cache import archive, seal, write
import transfer_acoustics as t


def _bits(x):
    return unpack("<I", pack("<f", x))[0]


def _fixture(root, split, i, level):
    key = f"{split}-0-{i:03}-0"
    steps = (level, -level)
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes(b"".join(pack("<h", x) * 1280 for x in steps))
    pin = write(root / split / (key + ".wav"), data.getvalue())
    case = dict(id=key, split=split, sha256=pin, samples=2560, onset=1, end=2500)
    blocks = [pack("<f", x / 32768) * 1280 for x in steps]
    signal = dict(
        id=key, wav=pin, pcm=sha(b"".join(blocks)), frames=list(map(sha, blocks))
    )
    scores = [
        dict(
            vad=_bits(v),
            primary=_bits(0.4),
            bank=_bits(0.55),
            probe=_bits(1 - level / 16),
            native_wake_ms=_bits(1.25),
        )
        for v in (0.5, 0.125)
    ]
    return case, dict(signal=signal, scores=scores)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    # Exercise real CHECKSUMS, both archive envelopes, asset checks and PCM
    # decoding. Only the inventory and its pins are reduced to four waves.
    root = tmp_path.resolve()
    folder = root / t.cache.NATIVE
    sizes = {"tune": 2, "guard": 1, "holdout": 1}
    monkeypatch.setattr(t.cache, "BANKS", sizes)
    monkeypatch.setattr(t, "_FRAMES", 8)
    for name in t.cache.native_files():
        write(folder / name, b"synthetic")
    asset = write(root / "assets/model", b"fixture")
    inputs = write(folder / "inputs", (asset + "  assets/model\n").encode())
    monkeypatch.setattr(t.cache, "ASSETS", inputs)
    write(folder / "commit", (t.cache.SOURCE + "\n").encode())
    write(folder / "executable.sha256", (t.cache.BINARY + "\n").encode())

    cases, pairs = {}, {}
    for split in ("tune", "holdout", "guard"):
        ordered = []
        records = []
        for i in range(sizes[split]):
            case, row = _fixture(root, split, i, len(cases) + 1)
            cases[case["id"]] = case
            ordered.append(case)
            records.append(row)
        manifest = write(
            root / split / "manifest.jsonl", b"".join(map(encode, ordered))
        )
        monkeypatch.setitem(t.binder.BANKS, split, manifest)
        key = dict(
            format=t.binder.CACHE,
            manifest=manifest,
            adapter=t.cache.format_v1.OLD_ADAPTERS.copy(),
            ort=t.ORT,
            arch="x86_64",
            rate=16000,
            frame=1280,
            vad=t.VAD,
            primary=t.binder.PRIMARY.copy(),
            bank=True,
            probe=t.binder.PROBE.copy(),
        )
        old = dict(key=key, waves=records)
        new = deepcopy(old)
        new["key"]["adapter"] = t.cache.format_v1.NEW_ADAPTERS.copy()
        for record in new["waves"]:
            for tick in record["scores"]:
                tick["native_wake_ms"] = _bits(2.5)
        pairs[split] = old, new

    monkeypatch.setattr(
        t.fj, "load", lambda _: (cases, {"matrix_sha256": t.journey.MATRIX})
    )

    def publish():
        parity = {}
        for split, (old, new) in pairs.items():
            previous = write(root / f"rc24b-cache-{split}/inference.json", archive(old))
            monkeypatch.setitem(t.cache.original.CACHES, split, previous)
            current = write(folder / f"{split}.json", archive(new))
            n = 2 * sizes[split]
            parity[split] = dict(
                previous=previous,
                current=current,
                waves=sizes[split],
                frames=n,
                scores_identical=True,
                changed_adapters=[0, 1, 2],
                changed_native_times=n,
                native_time_ms=[1.25 * n, 2.5 * n],
            )
        native = seal(folder)
        proof = write(
            root / "rc51ba14proof1.json",
            encode(dict(inputs=native, cache_parity=parity)),
        )
        monkeypatch.setattr(t.live, "NATIVE_SEAL", native)
        monkeypatch.setattr(t.live, "PROOF", proof)

    publish()
    return SimpleNamespace(root=root, cases=cases, pairs=pairs, publish=publish)


def test_fj1_order_preserves_raw_f32_channels_and_never_feeds_latency(lab):
    actual = t.load(lab.root)
    assert list(actual) == list(lab.cases)
    assert t.PRIMARY_MIN == 0.4000000059604645
    assert t.BANK_MIN == 0.550000011920929
    for i, ticks in enumerate(actual.values(), 1):
        assert type(ticks) is tuple and len(ticks) == 2
        for tick, vad in zip(ticks, (0.5, 0.125), strict=True):
            assert type(tick) is t.Frame
            assert tick._asdict() == dict(
                vad=vad, primary=t.PRIMARY_MIN, bank=t.BANK_MIN, probe=1 - i / 16
            )


@pytest.mark.parametrize(
    "problem", ["id", "wav", "pcm", "frames", "order", "count", "metadata"]
)
def test_two_matching_resigned_archives_still_require_ordered_originals(lab, problem):
    for side in lab.pairs["tune"]:
        row = side["waves"][0]
        if problem == "order":
            side["waves"].reverse()
        elif problem == "count":
            row["scores"].pop()
        elif problem == "frames":
            row["signal"]["frames"].reverse()
        elif problem == "metadata":
            side["key"]["bank"] = 1
        else:
            row["signal"][problem] = "0" * 64
    lab.publish()
    reason = {"metadata": "ft58w_archive", "count": "wave_identity"}.get(
        problem, "ft58w_alignment"
    )
    with pytest.raises(Invalid, match=reason):
        t.load(lab.root)


@pytest.mark.parametrize("field", ["vad", "primary", "bank", "probe"])
def test_one_bit_in_one_acquisition_is_not_averaged(lab, field):
    lab.pairs["guard"][0]["waves"][0]["scores"][1][field] ^= 1
    lab.publish()
    with pytest.raises(Invalid, match="different_score"):
        t.load(lab.root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("vad", _bits(float("nan"))),
        ("bank", _bits(float("inf"))),
        ("primary", _bits(1.01)),
        ("probe", True),
        ("native_wake_ms", _bits(float("-inf"))),
    ],
)
def test_no_invalid_bits_even_if_both_records_agree(lab, field, value):
    for side in lab.pairs["holdout"]:
        side["waves"][0]["scores"][0][field] = value
    lab.publish()
    with pytest.raises(Invalid):
        t.load(lab.root)


@pytest.mark.parametrize(
    "path",
    [
        "assets/model",
        "rc51ba14proof1.json",
        "rc51ba14n2/CHECKSUMS",
        "rc51ba14n2/guard.json",
        "rc24b-cache-tune/inference.json",
        "holdout/holdout-0-000-0.wav",
    ],
)
def test_requires_both_seals_assets_and_whole_waves(lab, path):
    p = lab.root / path
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(Invalid):
        t.load(lab.root)


def test_asset_replacement_during_pcm_verification_invalidates_the_result(
    lab, monkeypatch
):
    read = t.transfer._wave

    def drift(root, case):
        data = read(root, case)
        (root / "assets/model").write_bytes(b"other")
        return data

    monkeypatch.setattr(t.transfer, "_wave", drift)
    with pytest.raises(Invalid, match="asset_identity"):
        t.load(lab.root)
