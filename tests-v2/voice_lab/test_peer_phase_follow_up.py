"""Bind the follow-up prefix to its producer, including historical layouts."""

from itertools import product

import pytest

from experiment import Invalid
from hybrid_run import sha
import peer_phase as study

NATIVE = "crates/nexa-audiod/src/"
MODULE = "runtime/follow_up_prefix.rs"
BEFORE = {
    "runtime.rs": "c7a529a2f02659a63f62c473a7b9d130af0a4ec26ba3a4b9bc725b4c1c2bc96c"
}
AFTER = {
    "runtime.rs": "9bb77d786d87f00091328ad064aa84b72b42fdb006c4450a572408d620c396de",
    MODULE: "1ff59c4cce962bb2e77b7d8fd5e3a3e77c09066f74e83728eb7786f8e4789da3",
}

# Restore the preceding producer offline. All slices are zero-based,
# half-open in f9a64162 and applied from bottom to top. Verify both files
# in full so that a changed fixture cannot invent an older revision.
_RESTORE = (
    (3791, 3798, b""),
    (3789, 3790, b""),
    (3746, 3771, b""),
    (
        3675,
        3687,
        b"        if non_wake.as_ref().map(|segment| segment.recording.kind) != kind {\n            non_wake = None;\n",
    ),
    (3611, 3624, b""),
    (3197, 3200, b""),
    (3129, 3145, b""),
    (3060, 3069, b""),
    (2740, 2750, b""),
    (2696, 2697, b"                drop((current, standby, non_wake, provisional));\n"),
    (2532, 2534, b""),
    (2431, 2435, b""),
    (2404, 2406, b""),
    (
        2181,
        2182,
        b"            || self.recording.samples.len() >= cap * FRAME_SAMPLES\n",
    ),
    (2177, 2180, b""),
    (
        1569,
        1570,
        b"        let count = if self.stopped_at.is_some() && self.audio_since_stop < Self::LIFETIME {\n",
    ),
    (1564, 1568, b""),
    (36, 37, b""),
)


def previous(raw):
    assert sha(raw) == AFTER["runtime.rs"]
    lines = raw.splitlines(keepends=True)
    for start, end, old in _RESTORE:
        lines[start:end] = [old]
    restored = b"".join(lines)
    assert sha(restored) == BEFORE["runtime.rs"]
    return restored


def copy_tree(monkeypatch, root):
    monkeypatch.setattr(study.hf, "_source", dict)
    current = study._source()["hf6"]
    for key in current:
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((study.exp.ROOT / key).read_bytes())
    monkeypatch.setattr(study.exp, "ROOT", root)
    monkeypatch.setattr(study.exp, "LAB", root / "tests-v2/voice_lab")
    assert study._source()["hf6"] == current
    return current


def restore(root, source):
    module = root / NATIVE / MODULE
    assert sha(module.read_bytes()) == source[NATIVE + MODULE] == AFTER[MODULE]
    module.unlink()
    del source[NATIVE + MODULE]
    path = root / NATIVE / "runtime.rs"
    data = previous(path.read_bytes())
    path.write_bytes(data)
    source[NATIVE + "runtime.rs"] = sha(data)
    assert study._source()["hf6"] == source


@pytest.mark.parametrize("new,linked", list(product((False, True), repeat=2)))
def test_runtime_and_module_are_atomic(monkeypatch, tmp_path, new, linked):
    current = copy_tree(monkeypatch, tmp_path)
    module = tmp_path / NATIVE / MODULE
    path = tmp_path / NATIVE / "runtime.rs"
    runtime = path.read_bytes()
    content = module.read_bytes()
    assert sha(content) == AFTER[MODULE]
    expected = dict(current)
    if not new:
        path.write_bytes(previous(runtime))
        expected[NATIVE + "runtime.rs"] = BEFORE["runtime.rs"]
    if not linked:
        module.unlink()
        del expected[NATIVE + MODULE]
    if new == linked:
        assert study._source()["hf6"] == expected
    else:
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
    path.write_bytes(runtime)
    module.write_bytes(content)
    assert study._source()["hf6"] == current


@pytest.mark.parametrize("old", [False, True])
def test_module_rejects_aliases_edited_bytes_and_stray_directories(
    monkeypatch, tmp_path, old
):
    current = copy_tree(monkeypatch, tmp_path)
    module = tmp_path / NATIVE / MODULE
    path = tmp_path / NATIVE / "runtime.rs"
    content = module.read_bytes()
    runtime = path.read_bytes()
    if old:
        restore(tmp_path, current)
    else:
        module.unlink()
    saved = tmp_path / "saved"
    saved.write_bytes(content)

    def rejected():
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()

    for target in (saved, tmp_path / "missing"):
        module.symlink_to(target)
        rejected()
        module.unlink()
    module.write_bytes(content + b"\n")
    rejected()
    module.unlink()
    module.mkdir()
    rejected()
    module.rmdir()
    if not old:
        module.write_bytes(runtime)
        path.write_bytes(content)
        rejected()
        path.write_bytes(runtime)
        module.write_bytes(content)
    assert study._source()["hf6"] == current
    folder = module.with_suffix("")
    folder.mkdir()
    rejected()
    (folder / "extra.rs").write_bytes(b"")
    rejected()
    (folder / "extra.rs").unlink()
    folder.rmdir()
    for target in (tmp_path / "missing", saved):
        folder.symlink_to(target)
        rejected()
        folder.unlink()
    assert study._source()["hf6"] == current


def test_redirected_module_directory_is_never_read(monkeypatch, tmp_path):
    current = copy_tree(monkeypatch, tmp_path)
    directory = tmp_path / NATIVE / "runtime"
    real = directory.rename(tmp_path / "saved")
    directory.symlink_to(real, target_is_directory=True)
    digest = study.exp.digest

    def guarded(p):
        assert not p.is_relative_to(directory)
        return digest(p)

    with monkeypatch.context() as check:
        check.setattr(study.exp, "digest", guarded)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
    directory.unlink()
    real.replace(directory)
    assert study._source()["hf6"] == current


# Incomplete producer pairs recorded during development. A module may
# be unchanged between commits. None of those trees was registered.
_INTERMEDIATE = (
    (
        "def80c7152bdbc720eac495edeab88f5d69da1752ea1e855f89a2fb6b9daa25b",
        "dab1cb119d4b918adbc253ec7508880e5dad920cbdf702c5cd350a662afb566e",
    ),  # 60a90070f
    (
        "85115d773ab36134457f7b5ee246b0b82b31264f9937e3856b1a4d90f4d592f9",
        "e16fe9f8689ea1a75689d272326ef5894d436359229e7a6bc4dd7d25fb01ae54",
    ),  # fbd9036b9
    (
        "fe9de846fcb4e7f283db845fded88f0638a677e062bc5afe0f1ec32b3526006c",
        "e16fe9f8689ea1a75689d272326ef5894d436359229e7a6bc4dd7d25fb01ae54",
    ),  # 1e340879d
    (
        "4a6a10c1b4b9bb4a0b69b7136974d6df7d1db3a807c7aad48842c287349b6a53",
        "2cc7cde74f2aeacdd97389ace8593dbc7fe5c36b636db7bdf4e2727044dffc50",
    ),  # 909ac58ef
    (
        "16d820012cd90de3785f38472114ba91d26749f1f011a4449243b7985b512aff",
        "8841318f747391c2de0b5b6a4e6294d2a3f4255596a4f68d9605418164d389f4",
    ),  # 5f47752e6
    (
        "1f3581b5cd15414fa7ba533f2035ad3f89eb48e97e86c070cf027fd9db67071a",
        "bec01060c5f52b1a0fe94895e91030a9f25cd15af456fe4c3df44ceb4263d8e4",
    ),  # 95671271e
    (
        "df28b854865e3437557bbc3b3938346f38ee7f5e2446890909140e414d0de8b3",
        "f3b0b1b4171b603ceb63128390be7f184ab72dd597cb8c885b7eec70caa9d264",
    ),  # 04d9d6cd2
)


def test_intermediate_files_cannot_be_used_together_or_separately(monkeypatch):
    monkeypatch.setattr(study.hf, "_source", dict)
    current = study._source()["hf6"]
    base = study.exp.ROOT / NATIVE
    runtime = base / "runtime.rs"
    module = base / MODULE
    original = study.exp.digest
    for old, child in _INTERMEDIATE:
        for replacement in (
            {runtime: old},
            {module: child},
            {runtime: old, module: child},
        ):

            def replace(p, data=replacement):
                return data[p] if p in data else original(p)

            with monkeypatch.context() as change:
                change.setattr(study.exp, "digest", replace)
                with pytest.raises(Invalid, match="^hf6_raw$"):
                    study._source()
            assert study._source()["hf6"] == current
