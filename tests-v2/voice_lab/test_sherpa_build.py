from types import SimpleNamespace as Bag

import pytest

import sherpa_build as b
from experiment import Invalid


@pytest.fixture
def builds(tmp_path):
    root = tmp_path / "sherpa_onnx"
    (root / "lib").mkdir(parents=True)
    package = Bag(
        __file__=root / "__init__.py",
        __version__="2.0.4",
        version="2.0.4",
        git_sha1="a6201488",
        onnxruntime_version="1.28.2",
    )
    lib = Bag(__file__=root / "lib" / "_sherpa_onnx.fixture.so")
    wrapper = Bag(__file__=root / "offline_recognizer.py")
    lib.__file__.write_bytes(b"synthetic-module")
    wrapper.__file__.write_bytes(b"synthetic-wrapper")
    return package, lib, wrapper


def test_version_does_not_identify_a_build(builds):
    package, lib, wrapper = builds
    first = b.fingerprint("nano", *builds)
    lib.__file__.write_bytes(b"changed")
    second = b.fingerprint("nano", *builds)
    assert first["module_sha256"] != second["module_sha256"]
    wrapper.__file__.write_bytes(b"changed")
    third = b.fingerprint("nano", *builds)
    assert third["wrapper_sha256"] != second["wrapper_sha256"]
    assert str(package.__file__.parent) not in str(first)


@pytest.mark.parametrize("suffix", ["", "a" * 32])
def test_known_stock_adapter_is_ineligible_for_v2_only(builds, suffix):
    builds[0].git_sha1 = "b8291d8e" + suffix
    with pytest.raises(Invalid, match="^sm1_unsupported_cache$"):
        b.fingerprint("nano", *builds)
    assert b.fingerprint("cohere", *builds)["ort"] == "1.28.2"


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("git_sha1", None),
        ("git_sha1", "unvalidated"),
        ("git_sha1", ""),
        ("git_sha1", "../12345678"),
        ("onnxruntime_version", "private-text"),
        ("version", "0.0.0"),
    ],
)
def test_reject_unknown_metadata(builds, attribute, value):
    setattr(builds[0], attribute, value)
    with pytest.raises(Invalid, match="^sm1_unidentified_backend$"):
        b.fingerprint("nano", *builds)


@pytest.mark.parametrize("which", [1, 2])
def test_mixed_origins_are_not_compared(builds, which, tmp_path):
    p = builds[which].__file__
    builds[which].__file__ = p.rename(tmp_path / p.name)
    with pytest.raises(Invalid, match="^sm1_mixed_build$"):
        b.fingerprint("nano", *builds)
