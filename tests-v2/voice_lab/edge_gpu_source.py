"""LP236. Bind the frozen FT58, FT97, LP206 and WT102 inputs without decoding."""

import os
from pathlib import Path
import subprocess
import sys

import ct2_rescue_run as fixture
import edge_compare as compare
import experiment as exp
from experiment import require
from hybrid_run import encode, sha

margin = compare.acquisition
lp = margin.lp
reader = lp.reader
replay = compare.replay
PLAN = "7e0a6feca84bd4e5fb8188e25828dd21b9d99fd85a12a7c00ed056ec57e44170"
# SHA-256 of encode({filename: sha256(bytes)}) for the 22 inherited
# files at 2368e9356d7c01cc69b079d611be5e5d0a23bc52. Only resume_cpu.py
# changed since 9410f8ea (CP225 added an explicit, default-one thread count).
# Reproduce older acquisition seals at their exact producer revision.
HISTORY = "45995453dad1a785680bb6c7f84c532a4eb9bc8044883803babe185aba91a154"


def _proof(root, binary):
    # CS166 checks both import roots, the synthetic fixture and its real Git
    # revision. It neither invokes the binary nor initializes a reader.
    return sha(encode(fixture._source(root, binary)))


def _origin(root, binary, source, acquiring):
    state = reader.store.private(root, folder=True)
    stamp = fixture.prior.link.route.router._stamp(binary)
    target = (state.st_dev, state.st_ino, (fixture.READER, stamp))
    identity = dict(
        runner=source["driver"],
        reader=fixture.READER,
        plan=fixture.PLAN,
        binary=fixture.BINARY,
    )
    expected = sha(encode((target, identity)))
    if acquiring:
        # Never change the device mask of the CT2 process. Only the metadata
        # helper is launched with CUDA hidden, before/after both acquisitions.
        result = subprocess.run(
            [sys.executable, "-BsuP", "-m", "edge_gpu_source", str(root), str(binary)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=180,
            check=True,
        )
        require(result.stdout == (expected + "\n").encode(), "lp236_origin")
    else:
        require(_proof(root, binary) == expected, "lp236_origin")
    return target, identity


def _bindings():
    require(
        fixture is lp.fixture
        and replay is lp.bank.replay
        and replay.PINS == fixture.BASELINES
        and replay.ft97 is fixture.ft97 is reader.ft97
        and reader is fixture.reader is lp.cpu.ct is fixture.prior.read
        and reader.reads is lp.bank.ct2_reads is compare.repeat.cost.ct2_reads
        and fixture.prior.observer is lp.cpu.catalog.outcome
        and fixture.prior.observer.measure is lp.measure
        and fixture.prior.observer.catalog.ft97 is replay.ft97
        and fixture.prior.link.outcome.FIELDS == lp.scoring.counts.FIELDS
        and compare.ladder.scoring is lp.scoring
        and compare.repeat.cost is lp.cpu.cost
        and margin.crop.bank is lp.bank is compare.repeat.bank
        and margin.crop.selector is lp.bank.selector
        and margin.crop.FRAME == compare.repeat.FRAME == 1280
        and margin.FRAMES == dict(current=1, candidate=2)
        and reader.ORDERS == ("forward", "reverse")
        and reader.ARMS == ("base", "wla1", "wla2")
        and reader.SCHEDULE
        == lp.cpu.SCHEDULE
        == (
            ("forward", "base"),
            ("forward", "wla1"),
            ("forward", "wla2"),
            ("reverse", "wla2"),
            ("reverse", "wla1"),
            ("reverse", "base"),
        )
        and reader.ENGINE
        == dict(
            device="cuda",
            device_index=0,
            compute_type="float16",
            cpu_threads=2,
            num_workers=1,
            local_files_only=True,
        )
        and reader.BLOCK == 32
        and lp.FLAGS["synthetic_only"] is lp.FLAGS["changed_native_starts_only"] is True
        and all(
            lp.FLAGS[k] is False
            for k in (
                "independent_validation",
                "physical_actions_measured",
                "functional_success_measured",
                "production_authorized_by_report",
                "room_scored",
                "eos_observed",
                "native_closure_observed",
            )
        ),
        "lp236_binding",
    )


def _files(driver, source):
    here = replay.LAB
    frozen = (
        lp,
        lp.bank,
        lp.bank.selector,
        lp.scoring,
        lp.scoring.counts,
        lp.cpu,
        lp.cpu.cost,
        lp.cpu.cpu,
        margin,
        margin.crop,
        compare,
        compare.ladder,
        compare.repeat,
        fixture,
        fixture.scoring,
        replay,
        replay.wire,
        replay.effects,
        replay.frames,
    )
    docs = ("EDGE_READS.md", "EDGE_MARGIN.md", "CT2_RESCUE.md")
    files = {m.__name__ + ".py": Path(m.__file__) for m in frozen}
    files.update({k: here / k for k in docs})
    inherited = tuple(files)
    require(len(inherited) == len(frozen) + len(docs), "lp236_history")
    files.update(
        {
            "edge_gpu.py": driver,
            "edge_gpu_source.py": Path(__file__),
            "EDGE_GPU.md": here / "EDGE_GPU.md",
        }
    )
    require(
        all(p == p.resolve(strict=True) == here / k for k, p in files.items()),
        "lp236_paths",
    )
    stamps = exp.stamps(files)
    digests = {k: exp.digest(p) for k, p in files.items()}
    require(sha(encode({k: digests[k] for k in inherited})) == HISTORY, "lp236_history")
    require(
        digests["EDGE_READS.md"] == lp.PLAN
        and digests["EDGE_MARGIN.md"] == margin.PLAN
        and digests["CT2_RESCUE.md"] == fixture.PLAN
        and digests["EDGE_GPU.md"] == PLAN
        and all(digests[k] == pin for k, pin in source["files"].items())
        and exp.stamps(files) == stamps,
        "lp236_files",
    )
    return stamps, digests


def scope(root, binary, driver, acquiring):
    _bindings()
    origin = replay._sources()
    require(origin["archive"] == fixture.READER, "lp236_reader")
    stamps, digests = _files(driver, origin)
    target, identity = _origin(root, binary, origin, acquiring)
    captures = lp.bank.snapshot(root)
    weights, reference = reader._scope(
        root, "vd54", fixture.BASELINES["vd54"], fixture.EXPORTED
    )
    stock = reference["source"]
    require(
        reference["suite"] == "vd54"
        and reference["baseline"] == fixture.BASELINES["vd54"]
        and reference["exported"] == fixture.EXPORTED
        and stock["checkout"] == fixture.READER
        and stock["options"] == reader.reads._WORKER
        and encode(stock["engine"]) == encode(reader.ENGINE)
        and reference["binaries"].keys() == set(reader.ARMS),
        "lp236_model",
    )
    metadata = dict(
        **identity,
        protocol=PLAN,
        modules=digests,
        origin=origin,
        ft97=replay.PINS,
        capture_producer=lp.bank.DRIVER,
        targets=lp.bank.TARGETS,
        contrasts=lp.bank.BANKS,
        weights=reference,
    )
    return (target, stamps, captures, weights), metadata


if __name__ == "__main__":
    try:
        root, binary = map(Path, sys.argv[1:])
        print(_proof(root, binary))
    except Exception:
        raise SystemExit(2) from None
