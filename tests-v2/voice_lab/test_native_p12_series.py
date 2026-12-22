"""WK497. Four sealed reference batches, all fabricated from PJ87 test ramps.

The two arms intentionally publish identical commands. This tests the wire,
order and crop comparison without running a recognizer or a native process.
"""

from copy import deepcopy
from shutil import copyfile
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import native_p12 as wk
import native_p12_crops as crops
import prompt_reference
from test_adapted_pair import _bracket
import test_prompt_pair as demo

series = demo.series
RUNS = (
    ("ordinary", "forward"),
    ("probe", "forward"),
    ("probe", "reverse"),
    ("ordinary", "reverse"),
)


def _assets(root, wt, patch):
    binary = wt / "target/release/deps" / ("voice_lab-" + "0" * 16)
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"inert libtest")
    binary.chmod(0o700)
    head = root / "assets/models/wakeword/probe-12.onnx"
    head.parent.mkdir(parents=True)
    head.write_bytes(b"inert probe")
    head.chmod(0o600)
    patch.setattr(wk, "BINARY", sha(binary.read_bytes()))
    patch.setattr(wk, "HEAD", sha(head.read_bytes()))
    patch.setattr(wk, "HEAD_SIZE", head.stat().st_size)

    def git(tree, *args):
        assert tree == wt
        return {
            ("rev-parse", "HEAD"): wk.REVISION,
            ("status", "--porcelain", "--untracked-files=all"): "",
            ("rev-parse", "--show-toplevel"): str(wt),
        }[args]

    def attest(folder, arm):
        assert folder == root and arm == "wla1"
        identity = demo.registry()["identity"]
        identity["weights"]["model.bin"] = sha(encode(arm))
        return dict(identity, arm=arm, export=wk.driver.EXPORT), ()

    patch.setattr(wk.src, "git", git)
    patch.setattr(wk.src, "native_assets", lambda _: wk.src.ASSETS)
    patch.setattr(wk.driver.command, "attest", attest)
    return binary


@pytest.fixture
def series_native(series, tmp_path, monkeypatch):
    """Use fresh evidence per test, keeping the source ramps and PJ68 files intact."""
    source, source_cases, originals = series
    cases = deepcopy(source_cases)
    wt = tmp_path.resolve() / "tree"
    root = tmp_path.resolve() / "bank"
    root.mkdir(mode=0o700)
    for key, case in cases.items():
        if case["cohort"] == "reference":
            path = root / case["split"] / (key + ".wav")
            path.parent.mkdir(mode=0o700, exist_ok=True)
            copyfile(source / case["split"] / path.name, path)

    def bank(folder):
        assert folder == root
        return cases

    monkeypatch.setattr(wk.src, "bank", bank)
    binary = _assets(root, wt, monkeypatch)
    specs = []
    for policy, order in RUNS:
        name = "pj68" if order == "forward" else "pj68-reverse"
        ((path, pin),) = demo.p._inputs(source, originals[name])
        _, rows, calls, old = wk.run.verified(source, path, pin, cases)
        _bracket(rows, calls, old)
        options = wk._options(policy, "reference", order, 0)
        _, schedule, fixed, _ = wk._freeze(root, wt, binary, policy, options)
        assert [row["case"] for row in rows] == schedule
        calls["identity"] = fixed["service"]
        label = f"reference-{policy}-{order}"
        perf = dict(old["native"], stdout_sha256=sha(encode(label)))
        raw, reads = b"".join(map(encode, rows)), encode(calls)
        body = wk.driver._index(fixed, perf, raw, reads)
        wk.storage.store_new(
            root,
            root / ("wk475-" + label),
            {wk.RECEIPTS: raw, wk.ASR: reads, wk.INDEX: body},
        )
        specs.append(label + "=" + sha(body))
    return SimpleNamespace(root=root, wt=wt, binary=binary, cases=cases, specs=specs)


def _read(s, spec, policy, order):
    label, pin = spec.split("=")
    return wk.verified(
        s.root,
        s.root / ("wk475-" + label),
        pin,
        s.wt,
        s.binary,
        policy,
        "reference",
        order,
        0,
    )


def test_reference_series_replays_both_tests_and_both_orders(series_native):
    s = series_native
    keys = [key for key, c in s.cases.items() if c["cohort"] == "reference"]
    assert len(keys) == 80
    assert [spec.split("=")[0] for spec in s.specs] == [
        "reference-ordinary-forward",
        "reference-probe-forward",
        "reference-probe-reverse",
        "reference-ordinary-reverse",
    ]
    assert len({spec.split("=")[1] for spec in s.specs}) == 4
    columns = {"ordinary": {}, "probe": {}}
    for (policy, order), spec in zip(RUNS, s.specs, strict=True):
        cases, rows, calls, index = _read(s, spec, policy, order)
        assert cases == s.cases
        assert index["policy"] == policy
        assert index["journey"]["options"]["order"] == order
        assert (
            index["journey"]["binary"]["test"]
            == {
                "ordinary": "journey::live_synthetic_house",
                "probe": "journey::live_synthetic_p12",
            }[policy]
        )
        items = prompt_reference.analyze(s.root, cases, rows, calls)
        assert [x["case"]["id"] for x in items] == (
            keys if order == "forward" else keys[::-1]
        )
        assert all(x["bits"]["coverage"] and x["bits"]["asr_ok"] for x in items)
        columns[policy][order] = rows
    result = crops.report(s.root, s.cases, "reference", columns)
    assert result["n"] == 80 and result["veto"] == {}
    assert result["orders"].keys() == {"forward", "reverse"}
    assert result["repetitions"].keys() == {"ordinary", "probe"}
    for panel in (*result["orders"].values(), *result["repetitions"].values()):
        assert panel["groups"]["all"]["paired"]["same_crop"] == 80

    # Prove the scorer reopens exactly the ramp behind the publication.
    path = s.root / s.cases[keys[0]]["split"] / (keys[0] + ".wav")
    altered = bytearray(path.read_bytes())
    altered[-1] ^= 1
    path.write_bytes(altered)
    with pytest.raises(Invalid, match="^sm1_changed$"):
        crops.report(s.root, s.cases, "reference", columns)


def test_crossed_arm_or_order_is_not_a_new_acquisition(series_native):
    s = series_native
    for policy, order in (("probe", "forward"), ("ordinary", "reverse")):
        with pytest.raises(Invalid, match="^wt136_origin$"):
            _read(s, s.specs[0], policy, order)
    label, _ = s.specs[0].split("=")
    _, other = s.specs[1].split("=")
    with pytest.raises(Invalid, match="^ac7_seal$"):
        _read(s, label + "=" + other, "ordinary", "forward")
