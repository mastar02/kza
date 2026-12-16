"""Identify the CPU implementation separately from its Python version."""

import re
from pathlib import Path

from corpus import digest
from experiment import require

# The stock release predates GQA support in the Cohere v2 decoder.
# Other builds may share the same embedded tag. This is a known-bad
# exclusion, never proof that a particular source revision was used.
V1_ONLY = "b8291d8e"


def fingerprint(name, package, extension, wrapper):
    tag = package.git_sha1
    ort = package.onnxruntime_version
    require(
        type(tag) is str
        and re.fullmatch(r"[0-9a-f]{8,40}", tag)
        and type(ort) is str
        and re.fullmatch(r"[0-9]+(?:\.[0-9]+){2}", ort)
        and package.version == package.__version__,
        "sm1_unidentified_backend",
    )
    require(name != "nano" or not tag.startswith(V1_ONLY), "sm1_unsupported_cache")
    root = Path(package.__file__).resolve().parent
    module = Path(extension.__file__).resolve()
    adapter = Path(wrapper.__file__).resolve()
    require(
        module.parent == root / "lib"
        and module.name.startswith("_sherpa_onnx.")
        and module.suffix == ".so"
        and adapter == root / "offline_recognizer.py"
        and module.is_file()
        and adapter.is_file(),
        "sm1_mixed_build",
    )
    return dict(
        embedded_tag=tag,
        ort=ort,
        module_sha256=digest(module),
        wrapper_sha256=digest(adapter),
    )


def identify(name, package):
    from sherpa_onnx import offline_recognizer
    from sherpa_onnx.lib import _sherpa_onnx

    return fingerprint(name, package, _sherpa_onnx, offline_recognizer)
