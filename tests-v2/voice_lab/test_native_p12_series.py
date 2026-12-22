"""WK497. Sealed reference and variant batches built from PJ87 test ramps.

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
STDOUT = b"test result: ok. 1 passed; 0 failed;\n"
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


def _workspace(cases, tmp_path, monkeypatch):
    wt = tmp_path.resolve() / "tree"
    root = tmp_path.resolve() / "bank"
    root.mkdir(mode=0o700)

    def bank(folder):
        assert folder == root
        return cases

    monkeypatch.setattr(wk.src, "bank", bank)
    return SimpleNamespace(
        root=root, wt=wt, binary=_assets(root, wt, monkeypatch), cases=cases
    )


@pytest.fixture
def series_native(series, tmp_path, monkeypatch):
    """Use fresh evidence per test, keeping the source ramps and PJ68 files intact."""
    s = _workspace(deepcopy(series[1]), tmp_path, monkeypatch)
    s.specs = _acquisitions(series, s, "reference", "pj68")
    return s


def add_variants(series, series_native):
    """Build the eight variant specs alongside the four untouched reference specs."""
    return _acquisitions(series, series_native, "variant", "variant134")


def _acquisitions(series, s, cohort, build):
    source, _, originals = series
    for key, case in s.cases.items():
        if case["cohort"] == cohort:
            path = s.root / case["split"] / (key + ".wav")
            path.parent.mkdir(mode=0o700, exist_ok=True)
            copyfile(source / case["split"] / path.name, path)

    specs = []
    for policy, order in RUNS:
        name = build if order == "forward" else build + "-reverse"
        pages = demo.p._inputs(source, originals[name])
        assert len(pages) == wk.driver.BATCHES[cohort]
        for batch, (path, pin) in enumerate(pages):
            _, rows, calls, old = wk.run.verified(source, path, pin, s.cases)
            options = wk._options(policy, cohort, order, batch)
            assert old["options"] == options
            _bracket(rows, calls, old)
            specs.append(_store(s, policy, rows, calls, old))
    return specs


def _store(s, policy, rows, calls, old):
    options = old["options"]
    _, schedule, fixed, _ = wk._freeze(s.root, s.wt, s.binary, policy, options)
    assert [row["case"] for row in rows] == schedule
    calls["identity"] = fixed["service"]
    cohort, order = options["arm"], options["order"]
    label = f"{cohort}-{policy}-{order}"
    if wk.driver.BATCHES[cohort] > 1:
        label += f"-{options['batch']}"
    # Identical inert libtest output. Only the acquisition binds arm and schedule.
    perf = dict(old["native"], stdout_sha256=sha(STDOUT))
    raw, reads = b"".join(map(encode, rows)), encode(calls)
    body = wk.driver._index(fixed, perf, raw, reads)
    wk.storage.store_new(
        s.root,
        s.root / ("wk475-" + label),
        {wk.RECEIPTS: raw, wk.ASR: reads, wk.INDEX: body},
    )
    return label + "=" + sha(body)


def _read(s, spec, policy, order, cohort="reference", batch=0):
    label, pin = spec.split("=")
    return wk.verified(
        s.root,
        s.root / ("wk475-" + label),
        pin,
        s.wt,
        s.binary,
        policy,
        cohort,
        order,
        batch,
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
        assert index["native"]["stdout_sha256"] == sha(STDOUT)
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


def test_variant_pages_keep_their_order_alongside_references(series, series_native):
    s = series_native
    references = s.specs.copy()
    specs = add_variants(series, s)
    assert s.specs == references
    assert len(specs) == len({spec.split("=")[1] for spec in specs}) == 8
    keys = [key for key, c in s.cases.items() if c["cohort"] == "variant"]
    assert len(keys) == 142
    for n, (policy, order) in enumerate(RUNS):
        ids = []
        for batch, size in enumerate((80, 62)):
            spec = specs[2 * n + batch]
            cases, rows, _, index = _read(s, spec, policy, order, "variant", batch)
            assert cases == s.cases and len(rows) == size
            assert index["native"]["stdout_sha256"] == sha(STDOUT)
            assert index["journey"]["options"]["batch"] == batch
            ids.extend(row["case"]["id"] for row in rows)
        assert ids == (keys if order == "forward" else keys[::-1])
    with pytest.raises(Invalid, match="^wt136_origin$"):
        _read(s, specs[1], "ordinary", "forward", "variant", 0)
    _read(s, references[0], "ordinary", "forward")
