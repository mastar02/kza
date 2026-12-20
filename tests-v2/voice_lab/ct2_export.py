"""WT102-E. Stage two frozen Whisper adapters for a local CT2 comparison.

The stock Faster Whisper checkpoint stays read-only. Its sixteen FP16
decoder projections match the named HF tensors byte for byte. Emit the
original serialisation with only these ranges replaced. Verify the complete
stream and all auxiliary files by content, including on reopening.
"""

from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
import shutil
import struct
import sys

import numpy as np

import ct2_merge as merge
import experiment as exp
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
import profile_stage as store
import voice_design_bank as bank
import whisper_edges_run as training
import whisper_lowrank as model

OUT = "wt102-ct2"
INDEX = "index.json"
ARMS = ("base", "wla1", "wla2")
STOCK = {
    "model.bin": "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
    "config.json": "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e",
    "preprocessor_config.json": "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    "tokenizer.json": "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
    "vocabulary.json": "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
}
LENGTH = 1_617_884_929
CHUNK = 2 << 20
WIDTH = 1280
BLOCK = WIDTH * WIDTH * 2
RESERVE = 24 << 30
# CTranslate2 4.9.1 WhisperLoader/BartLoader.set_attention. Self attention
# bundles Q, K and V in that order. Cross attention stores Q, KV and output.
PARTS = (
    ("self_attn.q_proj", "self_attention/linear_0", 3, 0),
    ("self_attn.v_proj", "self_attention/linear_0", 3, 2),
    ("encoder_attn.q_proj", "attention/linear_0", 1, 0),
    ("encoder_attn.out_proj", "attention/linear_2", 1, 0),
)


def _read(f, n):
    raw = f.read(n)
    require(len(raw) == n, "wt102e_short")
    return raw


def _layout(f):
    """Decode the pinned WhisperSpec v3 table, never arbitrary checkpoints."""

    def number(fmt):
        code = struct.Struct("<" + fmt)
        return code.unpack(_read(f, code.size))[0]

    def name():
        n = number("H")
        require(2 <= n <= 192, "wt102e_name")
        raw = _read(f, n)
        require(raw[-1:] == b"\x00" and b"\x00" not in raw[:-1], "wt102e_name")
        return raw[:-1].decode("ascii")

    require(
        number("I") == 6
        and name() == "WhisperSpec"
        and number("I") == 3
        and number("I") == 486,
        "wt102e_format",
    )
    grid = {}
    for _ in range(486):
        key = name()
        shape = tuple(number("I") for _ in range(number("B")))
        dtype, size = number("B"), number("I")
        require(key not in grid and 0 < size <= LENGTH - f.tell(), "wt102e_shape")
        grid[key] = (f.tell(), shape, dtype, size)
        f.seek(size, 1)
    require(
        number("I") == 1
        and name() == "decoder/projection/weight"
        and name() == "decoder/embeddings/weight"
        and f.tell() == LENGTH
        and not f.read(1),
        "wt102e_alias",
    )
    regions = {}
    for i in range(4):
        for hf, sub, rows, which in PARTS:
            off, shape, dtype, size = grid[f"decoder/layer_{i}/{sub}/weight"]
            require(
                (shape, dtype, size) == ((WIDTH * rows, WIDTH), 4, BLOCK * rows),
                "wt102e_shape",
            )
            regions[f"model.decoder.layers.{i}.{hf}.weight"] = off + which * BLOCK
    offsets = sorted(regions.values())
    require(
        tuple(regions) == merge.NAMES
        and len(regions) == 16
        and all(b - a >= BLOCK for a, b in zip(offsets, offsets[1:])),
        "wt102e_offsets",
    )
    return regions


def _weights(stock, hf):
    values = {}
    with stock.open("rb") as f, hf.open("rb") as h:
        offsets = _layout(f)
        length = struct.unpack("<Q", _read(h, 8))[0]
        require(length == 68696, "wt102e_hf")
        header = store.record(_read(h, length), "wt102e_header")
        for k, offset in offsets.items():
            spec = header[k]
            left, right = spec["data_offsets"]
            require(
                type(left) is type(right) is int
                and 0 <= left < right
                and right - left == BLOCK
                and spec["shape"] == [WIDTH, WIDTH]
                and spec["dtype"] == "F16",
                "wt102e_tensor",
            )
            h.seek(length + 8 + left)
            f.seek(offset)
            raw = _read(f, BLOCK)
            require(raw == _read(h, BLOCK), "wt102e_mismatch")
            values[k] = np.frombuffer(raw, "<f2").reshape(WIDTH, WIDTH)
    return offsets, values


def _authenticated(root):
    receipts, adapters = training._adapters(root)
    require(
        sha(encode(receipts)) == training.RECEIPTS
        and receipts.keys() == adapters.keys() == set(ARMS[1:])
        and all(sha(adapters[a]) == receipts[a]["sha256"] for a in ARMS[1:]),
        "wt102e_adapter",
    )
    return receipts, adapters


def _inputs(root):
    store.private(root, folder=True)
    source = root / "assets" / "models" / "whisper-v3-turbo"
    before = bank._snapshot(source)
    require(
        before[1].keys() == STOCK.keys()
        and (source / "model.bin").stat().st_size == LENGTH,
        "wt102e_inventory",
    )
    for name, pin in STOCK.items():
        if name != "model.bin":
            store.locked(source / name, pin)
    hf = root / "assets" / "wla52"
    stamp = bank._snapshot(hf)
    require(model.weights(root) == hf, "wt102e_hf")
    receipts, adapters = _authenticated(root)
    return source, hf, receipts, adapters, (before, stamp)


def _write(stream, block):
    require(stream.write(block) == len(block), "wt102e_write")


def _stream(f, offsets, values, adapted, writers):
    """Hash the complete input and each complete derived image in one walk."""
    require(
        tuple(adapted) == ARMS and (not writers or writers.keys() == set(ARMS[1:])),
        "wt102e_arms",
    )
    sums = {k: sha256() for k in ARMS}

    def add(arm, b):
        sums[arm].update(b)
        if arm in writers:
            _write(writers[arm], b)

    def copy(end):
        require(f.tell() <= end <= LENGTH, "wt102e_order")
        while f.tell() < end:
            block = _read(f, min(CHUNK, end - f.tell()))
            for a in ARMS:
                add(a, block)

    require(f.tell() == 0, "wt102e_order")
    for k, start in sorted(offsets.items(), key=lambda item: item[1]):
        copy(start)
        raw = _read(f, BLOCK)
        require(
            raw == values[k].tobytes() == adapted["base"][k].tobytes(), "wt102e_base"
        )
        for a in ARMS:
            tensor = adapted[a][k]
            require(
                type(tensor) is np.ndarray
                and tensor.dtype.str == "<f2"
                and tensor.shape == (WIDTH, WIDTH)
                and np.isfinite(tensor).all(),
                "wt102e_matrix",
            )
            part = tensor.tobytes()
            require(len(part) == BLOCK, "wt102e_length")
            add(a, part)
    copy(LENGTH)
    hashes = {k: v.hexdigest() for k, v in sums.items()}
    require(
        not f.read(1)
        and hashes["base"] == STOCK["model.bin"]
        and len(set(hashes.values())) == len(ARMS),
        "wt102e_stream",
    )
    return hashes


def _prepare(root, target):
    source, hf, receipts, adapters, snap = _inputs(root)
    offsets, values = _weights(source / "model.bin", hf / "model.safetensors")
    pairs = {k: merge.apply(values, k, adapters.get(k, b"")) for k in ARMS}
    proof = {arm: p for arm, (_, p) in pairs.items()}
    require(
        proof["base"]["changed"] == 0
        and all(
            proof[arm]["adapter_sha256"] == receipts[arm]["sha256"]
            and all(proof[arm]["matrices"][key]["changed"] > 0 for key in merge.NAMES)
            for arm in ARMS[1:]
        ),
        "wt102e_change",
    )
    with ExitStack() as stack:
        writers = {}
        if target is not None:
            for arm in ARMS[1:]:
                folder = target / arm
                folder.mkdir(mode=0o700)
                for name, pin in STOCK.items():
                    if name != "model.bin":
                        publish(folder / name, store.locked(source / name, pin))
                fd = os.open(
                    folder / "model.bin", os.O_EXCL | os.O_WRONLY | os.O_CREAT, 0o600
                )
                writers[arm] = stack.enter_context(os.fdopen(fd, "wb"))
        with (source / "model.bin").open("rb") as f:
            hashes = _stream(
                f, offsets, values, {k: w for k, (w, _) in pairs.items()}, writers
            )
        for writer in writers.values():
            writer.flush()
            os.fsync(writer.fileno())
    require(
        snap == (bank._snapshot(source), bank._snapshot(hf))
        and (receipts, adapters) == _authenticated(root),
        "wt102e_changed",
    )
    return dict(
        schema="nexa-synthetic-wt102-ct2-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        bf16_equivalence_claimed=False,
        source={
            name: exp.digest(exp.LAB / (name + ".py"))
            for name in (
                "ct2_export",
                "ct2_merge",
                "whisper_lowrank",
                "whisper_edges_run",
                "profile_stage",
                "experiment",
                "fresh_bank",
                "hybrid_run",
                "voice_design_bank",
            )
        },
        numpy=np.__version__,
        hf=model.HF_WEIGHTS,
        stock=STOCK,
        offsets=offsets,
        training=receipts,
        merge=proof,
        binaries=hashes,
    )


def _top(folder):
    node = store.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {INDEX, *ARMS[1:]}, "wt102e_files")
    index = store.private(folder / INDEX)
    return (
        node.st_dev,
        node.st_ino,
        index.st_dev,
        index.st_ino,
        index.st_mtime_ns,
        index.st_ctime_ns,
    )


def _check(folder, pin):
    top = _top(folder)
    body = store.locked(folder / INDEX, pin)
    index = store.record(body, "wt102e_index")
    require(
        index.get("schema") == "nexa-synthetic-wt102-ct2-v1"
        and index.get("stock") == STOCK
        and type(index.get("binaries")) is dict
        and index["binaries"].keys() == set(ARMS)
        and index["binaries"]["base"] == STOCK["model.bin"]
        and index.get("synthetic_only") is True
        and index.get("production_authorized_by_report") is False
        and index.get("independent_validation") is False
        and index.get("physical_actions_measured") is False
        and index.get("bf16_equivalence_claimed") is False,
        "wt102e_index",
    )
    stamps = {}
    for arm in ARMS[1:]:
        d = folder / arm
        stamps[arm] = bank._snapshot(d)
        expected = STOCK | {"model.bin": index["binaries"][arm]}
        require(
            stamps[arm][1].keys() == expected.keys()
            and all(exp.digest(d / name) == value for name, value in expected.items())
            and stamps[arm] == bank._snapshot(d),
            "wt102e_output",
        )
    require(
        top == _top(folder)
        and all(bank._snapshot(folder / a) == stamps[a] for a in ARMS[1:])
        and store.locked(folder / INDEX, pin) == body,
        "wt102e_changed",
    )
    return body, stamps


def run(root: Path, verify=None):
    store.private(root, folder=True)
    folder = root / OUT
    if verify is not None:
        digest = bank._pin(verify)
        top = _top(folder)
        before, stamps = _check(folder, digest)
        require(before == encode(_prepare(root, None)), "wt102e_rebuild")
        require(
            _top(folder) == top
            and all(bank._snapshot(folder / k) == v for k, v in stamps.items())
            and store.locked(folder / INDEX, digest) == before,
            "wt102e_changed",
        )
        return digest
    require(shutil.disk_usage(root).free > RESERVE + 2 * LENGTH, "wt102e_space")
    with store.pending(root, folder) as scratch:
        body = encode(_prepare(root, scratch))
        digest = sha(body)
        publish(scratch / INDEX, body)
        top = _top(scratch)
        saved, stamps = _check(scratch, digest)
        require(saved == body, "wt102e_saved")
    require(
        _top(folder) == top
        and all(bank._snapshot(folder / k) == v for k, v in stamps.items())
        and store.locked(folder / INDEX, digest) == body,
        "wt102e_publish",
    )
    return digest


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [check] = args.verify or [None]
        print(run(args.root, check))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("wt102e_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
