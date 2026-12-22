"""AF517. Check the four coupled audio-service changes in physical trees."""

from itertools import combinations, product

import pytest

from experiment import Invalid
from hybrid_run import sha
import peer_phase as study
import test_peer_phase as history
import test_peer_phase_ambient as ambient

receipt_tree = history.scoped_tree
lab_tree = ambient.lab_tree
_CHANGED = tuple(history.BEFORE_AF517)
_COUPLED = (*_CHANGED, *history.LAB_ONLY, *history.AMBIENT)


@pytest.mark.parametrize("bits", tuple(product((False, True), repeat=len(_CHANGED))))
def test_only_original_or_complete_receipt_trees_are_accepted(
    receipt_tree, tmp_path, bits
):
    # There are no new producer paths. A partial upgrade, including a wire
    # update alone, must fail the HF6 inventory even with a complete lab.
    assert (
        history._full_signature(receipt_tree) == history.GIT_INVENTORIES[history.AF517]
    )
    expected = receipt_tree.copy()
    for name, updated in zip(_CHANGED, bits, strict=True):
        key = history._key(name)
        path = tmp_path / key
        if not updated:
            old = history._before_receipt(name, path.read_bytes())
            path.write_bytes(old)
            expected[key] = sha(old)
    if any(bits) and not all(bits):
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        return
    ref = history.AF517 if all(bits) else history.HF466
    assert study._source()["hf6"] == expected
    assert history._full_signature(expected) == history.GIT_INVENTORIES[ref]


@pytest.mark.parametrize("name", _COUPLED)
def test_each_receipt_source_requires_the_original_regular_bytes(
    receipt_tree, tmp_path, name
):
    path = tmp_path / history._key(name)
    moved = tmp_path / "held"
    path.rename(moved)
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    for target in (moved, tmp_path / "absent"):
        path.symlink_to(target)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        path.unlink()
    path.write_bytes(moved.read_bytes() + b"\n")
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    moved.replace(path)
    assert study._source()["hf6"] == receipt_tree


@pytest.mark.parametrize("fixture", ("lab_tree", "receipt_tree"))
@pytest.mark.parametrize("left,right", tuple(combinations(_COUPLED, 2)))
def test_receipt_pins_bind_each_digest_to_its_path(
    tmp_path, request, fixture, left, right
):
    # Preserve the multiset of actual source bytes in each complete revision.
    expected = request.getfixturevalue(fixture)
    a, b = (tmp_path / history._key(name) for name in (left, right))
    first, second = a.read_bytes(), b.read_bytes()
    assert first != second
    a.write_bytes(second)
    b.write_bytes(first)
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    a.write_bytes(first)
    b.write_bytes(second)
    assert study._source()["hf6"] == expected
