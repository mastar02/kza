"""HP1038. Bind the synthetic source before interpreting any ASR output."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import paired_verifier_bank as bank
import paired_verifier_source as src
from fresh_bank import to_wave
import signal_views


def _row(i):
    pcm = np.zeros(3 * 1280, dtype="<i2")
    pcm[1301] = 800 + i
    raw = to_wave(pcm.tobytes())
    clip = pcm[1280:2560].astype("<f4") / np.float32(32768)
    hashes = {"native": sha(clip)}
    for mode in ("peak", "hp100"):
        hashes["review_" + mode] = sha(signal_views.transform(clip, mode)[0])
    views = {key: {"text": "synthetic"} for key in src.VIEWS}
    passes = {name: deepcopy(views) for name in src.ORDERS}
    entry = dict(begin=1280, end=2560, key=sha(clip), kind=5)
    case = dict(
        id=f"guard-0-{i:03d}-0", sha256=sha(raw), split="guard", samples=pcm.size
    )
    item = dict(
        kind=5, samples=1280, shadow="synthetic", reads=[{}], command_tail="unknown"
    )
    return raw, dict(
        position=i,
        case=case,
        item=item,
        entry=entry,
        baseline={},
        primary=passes,
        fingerprints=hashes,
    )


@pytest.fixture
def data(tmp_path, monkeypatch):
    (tmp_path / "guard").mkdir()
    rows = []
    for n in (3, 7, 8, 22):
        raw, row = _row(n)
        path = tmp_path / "guard" / (row["case"]["id"] + ".wav")
        path.write_bytes(raw)
        rows.append(row)
    return rows


def test_frozen_source_binds_both_arms_and_orders(data):
    row = data[0]
    key = row["case"]["id"]
    passes = {k: {key: v} for k, v in row["primary"].items()}
    views = {name: b"synthetic" for name in src.VIEWS}
    row["entry"]["key"] = sha(b"synthetic")
    assert (
        src._row(3, row["case"], row["entry"], {}, row["item"], views, passes)[
            "primary"
        ]
        == row["primary"]
    )
    row["item"]["shadow"] = " "
    with pytest.raises(Invalid, match="hp1037_clip"):
        src._row(3, row["case"], row["entry"], {}, row["item"], views, passes)


def test_rotation_is_delivery_order_and_global_position(data, tmp_path):
    forward = bank._jobs(tmp_path, data, False)
    reverse = bank._jobs(tmp_path, data, True)
    assert [key for key, _ in forward] == [
        f"guard-hp{i:04d}-{x}"
        for i, arms in ((3, "012"), (7, "120"), (8, "201"), (22, "012"))
        for x in arms
    ]
    assert [k for k, _ in reverse] == [k for k, _ in reversed(forward)]
    for (key, a), (other, b) in zip(forward, reversed(reverse), strict=True):
        assert other == key and a.tobytes() == b.tobytes()
        assert a.shape == (1280,) and a.dtype == np.float32 and not a.flags.writeable
        row = next(r for r in data if r["position"] == int(key[8:12]))
        assert sha(a) == row["fingerprints"][src.VIEWS[int(key[-1])]]


@pytest.mark.parametrize(
    "change",
    [
        "wav",
        "link",
        "hash",
        "begin",
        "stop",
        "half",
        "native",
        "hp",
        "float",
        "split",
        "id",
        "dupe",
        "position",
        "order",
        "bool",
    ],
)
def test_substitution_or_damage_cannot_start_a_job(change, data, tmp_path):
    row = data[1]
    path = tmp_path / "guard" / (row["case"]["id"] + ".wav")
    if change == "wav":
        path.write_bytes(path.read_bytes()[:-1] + b"x")
    elif change == "link":
        old = path.rename(path.with_suffix(".tmp"))
        path.symlink_to(old)
    elif change == "hash":
        row["case"]["sha256"] = "0" * 64
    elif change == "begin":
        row["entry"]["begin"] = 0
    elif change == "stop":
        row["entry"]["end"] = 3840
    elif change == "half":
        row["entry"]["end"] = 1920
    elif change == "native":
        row["fingerprints"]["native"] = "1" * 64
    elif change == "hp":
        row["fingerprints"]["review_hp100"] = "2" * 64
    elif change == "float":
        row["entry"]["end"] = 2560.0
    elif change == "split":
        row["case"]["split"] = "tune"
    elif change == "id":
        row["case"]["id"] = "../escape"
    elif change == "dupe":
        other = deepcopy(row)
        other["position"] = 8
        data[2] = other
    elif change == "position":
        row["position"] = 0
    elif change == "order":
        data.reverse()
    else:
        row["position"] = True
    with pytest.raises(Invalid, match="hp1038|ep_wav"):
        bank._jobs(tmp_path, data, False)


@pytest.mark.parametrize(
    "changed", ["wrong_seal", "json", "version", "inventory", "manifest", "count"]
)
def test_derived_inventory_rejects_partial_or_substituted_data(
    changed, data, monkeypatch
):
    item = dict(
        schema="nexa-synthetic-paired-verifier-v1",
        source=src.SOURCE,
        protocol=src.PROTOCOL,
        readings=src.READINGS,
        effects=src.EFFECTS,
        passes=src.PASSES,
        inventory=list(src.INVENTORY),
        rows=data,
    )
    if changed == "version":
        item["source"] = "0" * 40
    elif changed == "inventory":
        item["inventory"].reverse()
    elif changed == "manifest":
        item["protocol"] = None
    raw = encode(item)
    if changed == "json":
        raw = b"[]"
    if changed != "wrong_seal":
        monkeypatch.setattr(bank, "PIN", sha(raw))
    with pytest.raises(Invalid, match="hp1038_"):
        bank._decode(raw)
