"""HF331-P. Physical AM1 and HF287 inputs, without Git or digest overrides."""

from itertools import product

import pytest

from experiment import Invalid
from hybrid_run import sha
import peer_phase as study
import test_peer_phase as history

receipt_tree = history.scoped_tree


@pytest.fixture
def lab_tree(receipt_tree, tmp_path):
    expected = receipt_tree.copy()
    for name in history.BEFORE_AF517:
        key = history._key(name)
        path = tmp_path / key
        previous = history._before_receipt(name, path.read_bytes())
        path.write_bytes(previous)
        expected[key] = sha(previous)
    assert study._source()["hf6"] == expected
    assert history._full_signature(expected) == history.GIT_INVENTORIES[history.HF466]
    return expected


@pytest.fixture
def scoped_tree(tmp_path, lab_tree):
    # Keep the current HF6 reader. Rebuild the complete AM1 producer on disk,
    # including its historical soft-pair branch outside the 92 report keys.
    expected = lab_tree.copy()
    for name in history.LAB_ONLY:
        del expected[history._key(name)]
    for name in history.LAB_ADDED:
        (tmp_path / history._key(name)).unlink()
    for name in (*history.BEFORE_HF466, history.SOFT_PARENT):
        key = history._key(name)
        path = tmp_path / key
        previous = history._before_lab(name, path.read_bytes())
        path.write_bytes(previous)
        if key in expected:
            expected[key] = sha(previous)
    assert study._source()["hf6"] == expected
    assert history._full_signature(expected) == history.GIT_INVENTORIES[history.AM1]
    return expected


# Reverse the changed hunks only, from the bottom of each pinned source.
# No fixture supplies an entire source or substitutes a digest for its bytes.
_HUNKS = {
    history.TURN_WIRE[0]: ((138, 28, b""),),
    history.COVERAGE: (
        (408, 1, b""),
        (
            368,
            7,
            b"        let interval = meter.measure(self.generation, self.position, pair, step, low, observation);\n",
        ),
        (303, 5, b""),
        (293, 1, b""),
        (276, 1, b""),
        (258, 1, b""),
        (244, 1, b""),
        (231, 1, b""),
        (208, 11, b""),
        (199, 1, b""),
        (127, 1, b""),
        (10, 1, b""),
        (7, 1, b"use crate::runtime::{PrimaryStep, reset::LiveWindow};\n"),
    ),
    "grpc.rs": (
        (1754, 1, b""),
        (
            1670,
            4,
            b"        if !valid_hf16_block(&counts) || !valid_mixed_voice(counts.channel_floor.as_ref()?) {\n",
        ),
        (1626, 11, b""),
        (1461, 42, b""),
        (1451, 1, b"    (750..270_000).contains(&frames)\n"),
        (
            1438,
            3,
            b"// HF16 must also pass the reader's closed-block and crossing checks.\n"
            b"// Widen all arithmetic before combining counters, even on malformed input.\n"
            b"fn valid_hf16_block(c: &PrivateWakeCoverage) -> bool {\n",
        ),
        (
            1029,
            2,
            b'            mode @ ("pc1" | "pc2" | "hf4" | "hf5" | "hf6" | "hf9" | "hf10" | "hf12" | "hf16"\n'
            b'            | "hf18" | "hf20"),\n',
        ),
    ),
}


def previous(name, raw):
    if name == "runtime.rs":
        return history._before_ambient_runtime(raw)
    lines = raw.splitlines(keepends=True)
    for first, count, original in _HUNKS[name]:
        lines[first - 1 : first - 1 + count] = [original]
    restored = b"".join(lines)
    assert sha(restored) == history.BEFORE_AM1[name]
    return restored


_CHANGED = (*history.BEFORE_AM1, *history.AMBIENT)


@pytest.mark.parametrize(
    "bits", ["".join(b) for b in product("01", repeat=len(_CHANGED))]
)
def test_am1_requires_the_entire_matching_producer(tmp_path, scoped_tree, bits):
    assert history._full_signature(scoped_tree) == history.GIT_INVENTORIES[history.AM1]
    expected = scoped_tree.copy()
    for name, bit in zip(_CHANGED, bits, strict=True):
        if bit == "1":
            continue
        key = history._key(name)
        path = tmp_path / key
        if name in history.AMBIENT:
            del expected[key]
            path.unlink()
            if name == history.AMBIENT[1]:
                path.parent.rmdir()
        else:
            restored = previous(name, path.read_bytes())
            path.write_bytes(restored)
            expected[key] = sha(restored)
    if bits in ("000000", "111111"):
        ref = history.HF287 if bits == "000000" else history.AM1
        assert history._full_signature(expected) == history.GIT_INVENTORIES[ref]
        assert study._source()["hf6"] == expected
        if ref == history.HF287:
            (tmp_path / history._key(history.AMBIENT_DIR)).mkdir()
            with pytest.raises(Invalid, match="^hf6_raw$"):
                study._source()
    else:
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()


@pytest.mark.parametrize("name", _CHANGED)
def test_am1_rejects_substituted_files(tmp_path, scoped_tree, name):
    path = tmp_path / history._key(name)
    original = path.read_bytes()
    saved = path.rename(tmp_path / "saved")
    reason = "hf6_hf5" if name == history.COVERAGE else "hf6_raw"
    for target in (saved, tmp_path / "missing"):
        path.symlink_to(target)
        with pytest.raises(Invalid, match=f"^{reason}$"):
            study._source()
        path.unlink()
    path.write_bytes(original + b"\n")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study._source()
    saved.replace(path)
    assert study._source()["hf6"] == scoped_tree


def test_closed_ambient_branch_and_ancestors(tmp_path, scoped_tree, monkeypatch):
    folder = tmp_path / history._key(history.AMBIENT_DIR)
    extra = folder / "extra.rs"
    extra.touch()
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    extra.unlink()

    digest = study.exp.digest
    reads = []

    def observed(path):
        reads.append(path)
        return digest(path)

    monkeypatch.setattr(study.exp, "digest", observed)
    wire = tmp_path / history.TURN_WIRE[0]
    for path in (*folder.parents[:3], folder, *wire.parents[:4]):
        saved = path.rename(tmp_path / "saved")
        for target in (saved, tmp_path / "absent"):
            path.symlink_to(target, target_is_directory=True)
            reads.clear()
            with pytest.raises(Invalid, match="^hf6_raw$"):
                study._source()
            assert not any(p.is_relative_to(path) for p in reads)
            path.unlink()
        saved.rename(path)
    assert study._source()["hf6"] == scoped_tree
