"""FT89-R. Blind two-pass decoding of paired, authenticated FT85 prefixes.

No audio acquisition, network, Home Assistant, intent, live ASR or retries.
The same decoder sees each distinct f32 stream once in each direction.
"""

from pathlib import Path
import subprocess
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import prefix_measure as bank
import prefix_words as words
import profile_stage as store
from voice_design_capture import BAD
from voice_design_cross import CONTEXT
import voice_design_pass as vd


def _source():
    extra = (
        "prefix_measure",
        "prefix_geometry",
        "prefix_words",
        "prefix_readers",
        "measure",
        "addressed_words",
        "causal_pair",
        "causal_safety",
        "voice_design_cross",
    )
    return dict(
        reader=vd._code(),
        modules={k: exp.digest(exp.LAB / (k + ".py")) for k in extra},
    )


def _inventory(root, suite, pin):
    folder = root / ("ft85r-" + suite)
    store.private(folder, folder=True)
    raw = store.locked(folder / "summary.json", pin)
    doc = store.record(raw, "ft89r_source")
    hashes = doc["streams"]
    paths = bank._paths(suite)
    require(type(hashes) is dict and hashes.keys() == set(paths), "ft89r_inventory")
    slots, runs, rebuilt = bank._read(root, suite, [hashes[k] for k in paths])
    require(
        encode(rebuilt) == raw
        and store.locked(folder / "summary.json", pin) == raw
        and set(bank.adapter.bank._snapshot(folder)[1]) == {"summary.json"},
        "ft89r_rebuild",
    )
    pcm = words.matrix(slots, runs)
    require(bool(pcm), "ft89r_empty")
    return slots, runs, pcm


def _outputs(source, suite, pin, name, engine, inputs, observed):
    slots, runs, pcm = inputs
    first, cost = vd._check_inference(name, observed, pcm)
    last, _ = vd._review(name, observed["passes"][1], pcm, reversed(pcm))
    require(
        all(not x.flags.writeable and sha(x) == k for k, x in pcm.items()),
        "ft89r_signal",
    )
    order = sha(encode(list(pcm)))
    files = {"passes.json": encode(observed)}
    for view, texts in (("forward", first), ("reverse", last)):
        report = words.report(slots, runs, texts)
        require(
            report["order_sha256"] == order and report["distinct_pcm"] == len(pcm),
            "ft89r_order",
        )
        files[view + ".json"] = encode(report)
    require(
        cost["divergent"] or files["forward.json"] == files["reverse.json"],
        "ft89r_repeat",
    )
    files["index.json"] = encode(
        dict(
            schema="nexa-synthetic-ft89r-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            functional_success_measured=False,
            bank=suite,
            geometry=pin,
            source=source,
            name=name,
            engine=engine,
            slots=len(slots),
            count=len(pcm),
            order_sha256=order,
            summary=cost,
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(body) <= store.LIMIT for body in files.values()), "ft89r_size")
    return files


def _run(root, suite, pin, name, verify):
    require(
        type(suite) is str
        and suite in bank.FOLDERS
        and type(name) is str
        and name in CONTEXT
        and name in vd.MODELS,
        "ft89r_args",
    )
    bank.adapter.bank._pin(pin)
    store.private(root, folder=True)
    out = root / ("ft89r-" + suite + "-" + name)
    source = _source()
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft89r_exists")
        engine = vd._runtime(root, name)
    else:
        bank.adapter.bank._pin(verify)
        store.private(out, folder=True)
        idx = store.record(store.locked(out / "index.json", verify), "ft89r_index")
        require(
            idx["bank"] == suite
            and idx["geometry"] == pin
            and idx["name"] == name
            and encode(idx["source"]) == encode(source),
            "ft89r_identity",
        )
        engine = idx["engine"]
        reads = bank.adapter.bank._pin(idx["files"]["passes.json"])
        observed = store.record(
            store.locked(out / "passes.json", reads), "ft89r_passes"
        )
    require(sha(encode(engine)) == CONTEXT[name], "ft89r_engine")
    inputs = _inventory(root, suite, pin)
    before = list(inputs[-1])
    if verify is None:
        observed = vd._infer(root, name, inputs[-1])
        require(sha(encode(vd._runtime(root, name))) == CONTEXT[name], "ft89r_engine")
    files = _outputs(source, suite, pin, name, engine, inputs, observed)
    del inputs
    # Replay the sources after potentially long inference. Do not rely on
    # decoder time, transcript equality, or coincidentally equal group counts.
    require(
        list(_inventory(root, suite, pin)[-1]) == before and _source() == source,
        "ft89r_drift",
    )
    if verify is None:
        store.store_new(root, out, files)
        verify = sha(files["index.json"])
    vd._verify(out, verify, files)
    return verify


def run(root: Path, suite: str, pin: str, name: str, verify=None):
    try:
        return _run(root, suite, pin, name, verify)
    except BAD:
        raise Invalid("ft89r_input") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("suite", choices=tuple(bank.FOLDERS))
    p.add_argument("--geometry", required=True)
    p.add_argument("--name", choices=tuple(CONTEXT), required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.suite, a.geometry, a.name, a.verify))
    except (Invalid, OSError, subprocess.SubprocessError):
        print("FT89-R invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
