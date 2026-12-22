"""HF466. Cross the six changed files on disk using the current HF6 reader."""

from itertools import product
from os.path import abspath
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import sha
import peer_phase as study
import test_peer_phase as history
import test_peer_phase_ambient as ambient

receipt_tree = ambient.receipt_tree
lab_tree = ambient.lab_tree
am1_tree = ambient.scoped_tree

_CHANGED = (*history.BEFORE_HF466, history.SOFT_PARENT, *history.LAB_ADDED)


@pytest.mark.parametrize(
    "bits", ["".join(b) for b in product("01", repeat=len(_CHANGED))]
)
def test_only_complete_lab_and_am1_trees_are_accepted(tmp_path, lab_tree, bits):
    assert history._full_signature(lab_tree) == history.GIT_INVENTORIES[history.HF466]
    expected = lab_tree.copy()
    for name, bit in zip(_CHANGED, bits, strict=True):
        if bit == "1":
            continue
        key = history._key(name)
        path = tmp_path / key
        if name in history.LAB_ADDED:
            path.unlink()
        else:
            original = history._before_lab(name, path.read_bytes())
            path.write_bytes(original)
            expected[key] = sha(original)
    if bits == "000000":
        for name in history.LAB_ONLY:
            del expected[history._key(name)]
        assert history._full_signature(expected) == history.GIT_INVENTORIES[history.AM1]
    elif bits != "111111":
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        return
    assert study._source()["hf6"] == expected


@pytest.mark.parametrize("name", (*history.BEFORE_HF466, *history.LAB_ONLY))
def test_lab_rejects_missing_modified_or_linked_files(tmp_path, lab_tree, name):
    path = tmp_path / history._key(name)
    saved = path.rename(tmp_path / "saved")
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    for target in (saved, tmp_path / "absent"):
        path.symlink_to(target)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        path.unlink()
    path.write_bytes(saved.read_bytes() + b"\n")
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    saved.replace(path)
    assert study._source()["hf6"] == lab_tree


def _aliases(path):
    # Keep both the link spelling and its target, even for a missing leaf or
    # a temporary directory reached through macOS's /var -> /private/var.
    return {Path(abspath(path)), path.resolve(strict=False)}


@pytest.mark.parametrize("fixture", ("receipt_tree", "lab_tree", "am1_tree"))
def test_soft_pairs_redirects_fail_before_path_open_or_iterdir(
    tmp_path, request, monkeypatch, fixture
):
    expected = request.getfixturevalue(fixture)
    folder = tmp_path / history._key(history.SOFT_PAIRS_DIR)
    extra = folder / "extra.rs"
    extra.touch()
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    extra.unlink()
    children = {folder / "mixed.rs", folder / "timing.rs"}
    if fixture != "am1_tree":
        children.add(folder / "attack.rs")
    assert set(folder.iterdir()) == children

    original_open, original_iterdir = Path.open, Path.iterdir
    opened, listed = set(), set()

    def observe_open(path, *args, **kwargs):
        opened.update(_aliases(path))
        return original_open(path, *args, **kwargs)

    def observe_iterdir(path):
        listed.update(_aliases(path))
        return original_iterdir(path)

    monkeypatch.setattr(Path, "open", observe_open)
    monkeypatch.setattr(Path, "iterdir", observe_iterdir)
    for path in (folder, folder.parent):
        saved = path.rename(tmp_path / "saved")
        for target in (saved, tmp_path / "absent"):
            path.symlink_to(target, target_is_directory=True)
            forbidden = _aliases(path) | _aliases(saved) | _aliases(target)
            opened.clear()
            listed.clear()
            with pytest.raises(Invalid, match="^hf6_raw$"):
                study._source()
            assert not any(
                p.is_relative_to(root) for p in opened | listed for root in forbidden
            )
            path.unlink()
        saved.rename(path)
    opened.clear()
    listed.clear()
    assert study._source()["hf6"] == expected
    assert folder in listed
    assert children | {folder.with_suffix(".rs")} <= opened


def test_am1_rejects_orphans_or_partial_soft_pairs(tmp_path, am1_tree):
    for name in history.LAB_ADDED:
        path = tmp_path / history._key(name)
        path.symlink_to(tmp_path / "absent")
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        path.unlink()
    for name in history.LAB_ONLY:
        if name in history.LAB_ADDED:
            continue
        path = tmp_path / history._key(name)
        saved = path.rename(tmp_path / "saved")
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        path.symlink_to(saved)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        path.unlink()
        path.write_bytes(saved.read_bytes() + b"\n")
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        saved.replace(path)
    # Historical scoped copies contain just the 92 pins plus their readers.
    (tmp_path / history._key(history.SOFT_PARENT)).unlink()
    (tmp_path / history._key(history.SOFT_PAIRS_DIR)).rename(tmp_path / "removed")
    assert study._source()["hf6"] == am1_tree


@pytest.mark.parametrize("ref", ("e6d39ecb", "21c7601c", "c6656dab", "812fd75d"))
def test_before_mixed_only_matching_soft_parent_preserves_inventory(monkeypatch, ref):
    # These three older producers have a parent but no soft_pairs directory.
    parents = {
        "21c7601c": "fb1f74ec53d77597fc7237a0829c0eb01084876ffca88415f68394a4bd4a2f71",
        "c6656dab": "0c4fbc6de8280cfba0aa0b2f9cf8f2cc3541b7b87f4a75f374ba4939c49d36f2",
        "812fd75d": "70a747c3669d7757ac743cc32981ffb83ec3a890bacf95ef9673751781122ebb",
    }
    monkeypatch.setattr(study.hf, "_source", dict)
    overlay = next(o for r, o, _ in history._references() if r == ref)
    pins, absent = history._view(monkeypatch, overlay)
    expected = study._source()["hf6"]
    module = study.exp.ROOT / history._key(history.SOFT_PARENT)
    absent.remove(module)
    # The physical HF466 parent also fails if detached from its children.
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    for revision, digest in parents.items():
        pins[module] = digest
        if revision == ref:
            assert study._source()["hf6"] == expected
        else:
            with pytest.raises(Invalid, match="^hf6_raw$"):
                study._source()


@pytest.mark.parametrize(
    "name,ref",
    (
        ("paired/incomplete/coverage/tests", history.AM1),
        ("arbiter/tests", history.HF160),
        (history.CLOSING, history.HF160),
        (history.TRIGGER, history.HF160),
        ("arbiter", "d4f916d7"),
        ("runtime", "d4f916d7"),
        ("runtime", "1553dd2a"),
    ),
)
def test_optional_test_ancestors_must_be_directories(
    tmp_path, am1_tree, monkeypatch, name, ref
):
    # Restore a revision where this ancestor can be absent. In particular,
    # neither early runtime has a mandatory child that would mask the error.
    if ref != history.AM1:
        overlay = next(o for r, o, _ in history._references() if r == ref)
        history._view(monkeypatch, overlay)
    expected = study._source()["hf6"]
    if ref in history.GIT_INVENTORIES:
        assert history._full_signature(expected) == history.GIT_INVENTORIES[ref]
    path = tmp_path / history._key(name)
    saved = path.rename(tmp_path / "saved")
    assert study._source()["hf6"] == expected
    path.mkdir()
    (path / "unrelated.rs").touch()
    assert study._source()["hf6"] == expected
    unrelated = path.rename(tmp_path / "unrelated")
    regular = tmp_path / "regular"
    regular.touch()
    for target in (saved, unrelated, tmp_path / "absent", regular):
        path.symlink_to(target, target_is_directory=target != regular)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        path.unlink()
    path.write_bytes(b"not a directory")
    assert path.is_file()
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
