"""WT102-T. Synthetic CT2 v6 images with independent Q/K/V and HF layouts.

Only adapter acquisition and the large numerical merge are doubled. Walk the
real binary parser, HF manifest, streaming writer, installer and verifier.
"""

from hashlib import sha256
from io import BytesIO
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

import ct2_export as lab
from experiment import Invalid
from hybrid_run import encode


D = 4
SIZE = D * D * 2
HEADER = 68696
SHIFTS = {"base": 0, "wla1": 512, "wla2": 1024}
RAW = {"wla1": b"first", "wla2": b"second"}
NAMES = tuple(
    f"model.decoder.layers.{layer}.{proj}.weight"
    for layer in range(4)
    for proj in (
        "self_attn.q_proj",
        "self_attn.v_proj",
        "encoder_attn.q_proj",
        "encoder_attn.out_proj",
    )
)


def _sha(raw):
    return sha256(raw).hexdigest()


def _name(text):
    return struct.pack("<H", len(text) + 1) + text.encode("ascii") + b"\0"


def _image(arm):
    records = {"decoder/embeddings/weight": [None, None]}
    for i in range(4):
        q, v, cross, output = NAMES[4 * i : 4 * i + 4]
        prefix = f"decoder/layer_{i}/"
        records[prefix + "self_attention/linear_0/weight"] = [q, None, v]
        records[prefix + "self_attention/linear_1/weight"] = [None]
        records[prefix + "attention/linear_0/weight"] = [cross]
        records[prefix + "attention/linear_1/weight"] = [None, None]
        records[prefix + "attention/linear_2/weight"] = [output]
    for i in range(486 - len(records)):
        records[f"encoder/variable_{i:03d}"] = [None]
    binary = bytearray(
        struct.pack("<I", 6)
        + _name("WhisperSpec")
        + struct.pack("<II", 3, len(records))
    )
    expected, offsets = {}, {}
    for i, (name, blocks) in enumerate(sorted(records.items())):
        binary += _name(name) + struct.pack(
            "<BIIBI", 2, D * len(blocks), D, 4, SIZE * len(blocks)
        )
        for j, slot in enumerate(blocks):
            if slot is None:
                # Distinct untouched keys and separators, including the middle K.
                binary += np.full((D, D), -(3 * i + j + 1), dtype="<f2").tobytes()
            else:
                offsets[slot] = len(binary)
                values = (
                    np.arange(D * D).reshape(D, D)
                    + 32 * NAMES.index(slot)
                    + SHIFTS[arm]
                )
                expected[slot] = values.astype("<f2").tobytes()
                binary += expected[slot]
    binary += (
        struct.pack("<I", 1)
        + _name("decoder/projection/weight")
        + _name("decoder/embeddings/weight")
    )
    return bytes(binary), expected, offsets


def _hf(spec, body):
    header = encode(spec).rstrip(b"\n")
    assert len(header) < HEADER
    return struct.pack("<Q", HEADER) + header.ljust(HEADER, b" ") + body


def _write(path, raw):
    path.write_bytes(raw)
    path.chmod(0o600)


def _merge(values, arm, raw):
    assert tuple(values) == NAMES and raw == RAW.get(arm, b"")
    out = {
        key: (value.astype("<f4") + SHIFTS[arm]).astype("<f2")
        for key, value in values.items()
    }
    changed = D * D if arm != "base" else 0
    return out, dict(
        adapter_sha256=_sha(raw),
        changed=16 * changed,
        matrices={k: dict(changed=changed) for k in NAMES},
    )


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    source = root / "assets" / "models" / "whisper-v3-turbo"
    hf = root / "assets" / "wla52"
    for folder in (root / "assets", source.parent, source, hf):
        folder.mkdir(mode=0o700)
    stock, values, offsets = _image("base")
    pins = {}
    for name in lab.STOCK:
        raw = stock if name == "model.bin" else encode({"file": name})
        _write(source / name, raw)
        pins[name] = _sha(raw)
    for name, value in dict(
        WIDTH=D, BLOCK=SIZE, LENGTH=len(stock), CHUNK=113, RESERVE=0, STOCK=pins
    ).items():
        monkeypatch.setattr(lab, name, value)
    header, payload = {}, b""
    for key in reversed(NAMES):
        header[key] = dict(
            dtype="F16", shape=[D, D], data_offsets=[len(payload), len(payload) + SIZE]
        )
        payload += values[key]
    model = hf / "model.safetensors"
    _write(model, _hf(header, payload))
    for i in range(10):
        _write(hf / f"fixture_{i}", bytes([i]))
    manifest = "".join(
        f"{_sha(p.read_bytes())}  {p.name}\n" for p in sorted(hf.iterdir())
    ).encode()
    _write(root / "wla52-fetch52.sha256", manifest)
    monkeypatch.setattr(lab.model, "HF_WEIGHTS", _sha(model.read_bytes()))
    monkeypatch.setattr(lab.model, "HF_MANIFEST", _sha(manifest))
    receipts = {name: dict(sha256=_sha(raw)) for name, raw in RAW.items()}
    monkeypatch.setattr(lab.training, "_adapters", lambda _: (receipts, RAW.copy()))
    monkeypatch.setattr(lab.training, "RECEIPTS", _sha(encode(receipts)))
    monkeypatch.setattr(lab.merge, "apply", _merge)
    return SimpleNamespace(
        root=root,
        out=root / lab.OUT,
        source=source,
        model=model,
        stock=stock,
        offsets=offsets,
        values=values,
        header=header,
        payload=payload,
        receipts=receipts,
    )


def test_qkv_separation_hf_order_and_whole_binary_rebuild(trial):
    t = trial
    offsets, values = lab._weights(t.source / "model.bin", t.model)
    assert tuple(offsets) == NAMES and tuple(t.offsets) != NAMES
    assert offsets == t.offsets
    assert all(
        not x.flags.writeable and x.tobytes() == t.values[k] for k, x in values.items()
    )
    for i in range(4):
        q, v, cross, output = NAMES[4 * i : 4 * i + 4]
        assert offsets[v] - offsets[q] == 2 * SIZE
        assert offsets[output] - offsets[cross] > 3 * SIZE

    before = (lab.bank._snapshot(t.source), lab.bank._snapshot(t.model.parent))
    pin = lab.run(t.root)
    body = (t.out / lab.INDEX).read_bytes()
    index = json.loads(body)
    assert _sha(body) == pin and body == encode(index)
    assert index["offsets"] == offsets and index["training"] == t.receipts
    assert index["synthetic_only"] is True and not index["bf16_equivalence_claimed"]
    assert (
        not index["physical_actions_measured"]
        and not index["production_authorized_by_report"]
    )
    assert not (t.out / "base").exists()
    for arm in ("wla1", "wla2"):
        folder = t.out / arm
        raw = (folder / "model.bin").read_bytes()
        assert raw == _image(arm)[0]
        assert _sha(raw) == index["binaries"][arm]
        cursor = 0
        for begin in sorted(t.offsets.values()):
            assert raw[cursor:begin] == t.stock[cursor:begin]
            assert raw[begin : begin + SIZE] != t.stock[begin : begin + SIZE]
            cursor = begin + SIZE
        assert raw[cursor:] == t.stock[cursor:]
        for name in lab.STOCK.keys() - {"model.bin"}:
            assert (folder / name).read_bytes() == (t.source / name).read_bytes()
            assert not (folder / name).samefile(t.source / name)
    saved = {p: p.stat().st_mtime_ns for p in t.out.rglob("*")}
    assert lab.run(t.root, pin) == pin
    with pytest.raises(Invalid, match="^ac7_new$"):
        lab.run(t.root)
    assert saved == {p: p.stat().st_mtime_ns for p in t.out.rglob("*")}
    assert before == (lab.bank._snapshot(t.source), lab.bank._snapshot(t.model.parent))
    assert (t.source / "model.bin").read_bytes() == t.stock


@pytest.mark.parametrize("fault", ["extra", "permissions"])
def test_recheck_output_directory_after_rebuild(trial, monkeypatch, fault):
    pin = lab.run(trial.root)
    original = lab._prepare

    def changed(root, target):
        assert target is None
        result = original(root, target)
        if fault == "extra":
            _write(trial.out / "unlisted", b"x")
        else:
            trial.out.chmod(0o755)
        return result

    monkeypatch.setattr(lab, "_prepare", changed)
    with pytest.raises(Invalid):
        lab.run(trial.root, pin)


@pytest.mark.parametrize(
    "fault",
    [
        "version",
        "spec",
        "revision",
        "count",
        "name",
        "duplicate",
        "shape",
        "dtype",
        "size",
        "alias",
        "short",
        "extra",
    ],
)
def test_binary_layout_is_closed(trial, fault):
    raw = bytearray(trial.stock)
    q = trial.offsets[NAMES[0]]
    revision = 4 + len(_name("WhisperSpec"))
    if fault == "version":
        raw[0] = 5
    elif fault == "spec":
        raw[6] = ord("X")
    elif fault == "revision":
        raw[revision] = 4
    elif fault == "count":
        raw[revision + 4] -= 1
    elif fault == "name":
        raw[revision - 1] = 1
    elif fault == "duplicate":
        raw = raw.replace(b"encoder/variable_001", b"encoder/variable_000")
    elif fault == "shape":
        struct.pack_into("<I", raw, q - 13, 2 * D)
    elif fault == "dtype":
        raw[q - 5] = 1
    elif fault == "size":
        struct.pack_into("<I", raw, q - 4, len(raw))
    elif fault == "alias":
        raw[-2] ^= 1
    elif fault == "short":
        raw.pop()
    elif fault == "extra":
        raw.append(0)
    with pytest.raises(Invalid):
        lab._layout(BytesIO(raw))


@pytest.mark.parametrize(
    "fault",
    [
        "header",
        "shape",
        "dtype",
        "offset_type",
        "offsets",
        "swapped",
        "content",
        "short",
    ],
)
def test_hf_compares_each_named_tensor_even_after_a_size_match(trial, fault):
    spec = trial.header[NAMES[-1]]
    payload = trial.payload
    if fault == "shape":
        spec["shape"] = [D * 2, D // 2]
    elif fault == "dtype":
        spec["dtype"] = "BF16"
    elif fault == "offset_type":
        spec["data_offsets"][0] = False
    elif fault == "offsets":
        spec["data_offsets"][1] -= 1
    elif fault == "swapped":
        trial.header[NAMES[-1]], trial.header[NAMES[0]] = trial.header[NAMES[0]], spec
    elif fault == "content":
        payload = bytes([payload[0] ^ 1]) + payload[1:]
    elif fault == "short":
        payload = payload[:-1]
    raw = _hf(trial.header, payload)
    if fault == "header":
        raw = struct.pack("<Q", HEADER - 1) + raw[8:]
    _write(trial.model, raw)
    with pytest.raises(Invalid):
        lab._weights(trial.source / "model.bin", trial.model)


@pytest.mark.parametrize(
    "fault",
    [
        "short",
        "extra",
        "source",
        "base",
        "slice",
        "same",
        "overlap",
        "arms",
        "write",
    ],
)
def test_stream_rejects_corruption_or_partial_write(trial, fault):
    offsets, values = lab._weights(trial.source / "model.bin", trial.model)
    outputs = {k: _merge(values, k, RAW.get(k, b""))[0] for k in SHIFTS}
    writers = dict(wla1=BytesIO(), wla2=BytesIO())
    raw = trial.stock
    if fault == "short":
        raw = raw[:-1]
    elif fault == "extra":
        raw += b"x"
    elif fault == "source":
        # Only K changes after the CT2 and HF slices have been matched.
        middle = offsets[NAMES[0]] + SIZE
        raw = raw[:middle] + bytes([raw[middle] ^ 1]) + raw[middle + 1 :]
    elif fault == "base":
        outputs["base"][NAMES[3]][0, 0] += 1
    elif fault == "slice":
        outputs["wla2"][NAMES[5]] = np.zeros(1, dtype="<f2")
    elif fault == "same":
        outputs["wla1"] = outputs["wla2"]
    elif fault == "overlap":
        offsets[NAMES[1]] = offsets[NAMES[0]] + 1
    elif fault == "arms":
        del writers["wla2"]
    elif fault == "write":
        writers["wla1"] = SimpleNamespace(write=lambda b: len(b) - 1)
    with pytest.raises(Invalid):
        lab._stream(BytesIO(raw), offsets, values, outputs, writers)


@pytest.mark.parametrize(
    "fault", ["seal", "swapped", "missing", "proof", "unchanged", "late"]
)
def test_unbound_adapter_or_missing_update_never_published(trial, monkeypatch, fault):
    calls = 0

    def train(root):
        nonlocal calls
        calls += 1
        adapters = RAW.copy()
        if fault == "swapped" or (fault == "late" and calls == 2):
            adapters["wla1"] = RAW["wla2"]
        elif fault == "missing":
            del adapters["wla1"]
        return trial.receipts, adapters

    def wrong_proof(values, arm, raw):
        tensors, proof = _merge(values, arm, raw)
        if arm == "wla2":
            if fault == "proof":
                proof["adapter_sha256"] = _sha(RAW["wla1"])
            elif fault == "unchanged":
                proof["matrices"][NAMES[-1]]["changed"] = 0
        return tensors, proof

    if fault == "seal":
        trial.receipts["wla1"]["unexpected"] = True
    monkeypatch.setattr(lab.training, "_adapters", train)
    monkeypatch.setattr(lab.merge, "apply", wrong_proof)
    with pytest.raises(Invalid, match="^wt102e_(adapter|change)$"):
        lab.run(trial.root)
    assert not trial.out.exists() and not list(trial.root.glob(".ac7-*"))
    assert calls == (2 if fault == "late" else 1)


@pytest.mark.parametrize(
    "fault",
    [
        "directory",
        "private_file",
        "binary",
        "auxiliary",
        "index",
        "extra",
        "source",
        "hf",
        "pin",
    ],
)
def test_verify_reopens_only_the_private_complete_tree(trial, fault):
    pin = lab.run(trial.root)
    folder = trial.out / "wla2"
    if fault == "directory":
        folder.chmod(0o755)
    elif fault == "private_file":
        (folder / "model.bin").chmod(0o644)
    elif fault == "binary":
        _write(folder / "model.bin", trial.stock)
    elif fault == "auxiliary":
        _write(folder / "tokenizer.json", b"edited")
    elif fault == "index":
        _write(trial.out / lab.INDEX, b"{}")
    elif fault == "extra":
        _write(folder / "extra", b"x")
    elif fault == "source":
        _write(trial.source / "vocabulary.json", b"x")
    elif fault == "hf":
        _write(trial.model.parent / "fixture_0", b"x")
    elif fault == "pin":
        pin = "0" * 64
    with pytest.raises(Invalid):
        lab.run(trial.root, pin)


def test_external_pin_over_an_edited_binary_cannot_replace_the_rebuild(trial):
    lab.run(trial.root)
    index = trial.out / lab.INDEX
    data = json.loads(index.read_bytes())
    binary = trial.out / "wla1" / "model.bin"
    raw = binary.read_bytes()
    offset = trial.offsets[NAMES[2]]
    edited = raw[:offset] + bytes([raw[offset] ^ 1]) + raw[offset + 1 :]
    _write(binary, edited)
    data["binaries"]["wla1"] = _sha(edited)
    _write(index, encode(data))
    pin = _sha(index.read_bytes())
    with pytest.raises(Invalid, match="^wt102e_rebuild$"):
        lab.run(trial.root, pin)
    assert binary.read_bytes() == edited


def test_source_change_during_write_cancels_publication(trial, monkeypatch):
    original = lab._stream

    def edited(*args):
        hashes = original(*args)
        _write(trial.source / "config.json", b"late")
        return hashes

    monkeypatch.setattr(lab, "_stream", edited)
    with pytest.raises(Invalid, match="^wt102e_changed$"):
        lab.run(trial.root)
    assert not trial.out.exists() and not list(trial.root.glob(".ac7-*"))


def test_cli_emits_only_a_digest_and_never_replaces_an_existing_export(trial, capsys):
    args = [str(trial.root)]
    assert lab.main(args) == 0
    pin = _sha((trial.out / lab.INDEX).read_bytes())
    assert capsys.readouterr() == (pin + "\n", "")
    assert lab.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert lab.main(args) == 1
    assert capsys.readouterr() == ("", "wt102e_invalid\n")
    assert _sha((trial.out / lab.INDEX).read_bytes()) == pin
