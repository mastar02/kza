"""HX967. Close HX904 with offline readers and the FT63 synthetic house.

The source checkout owns the inventory. Only a child pinned to WT102
can revalidate a WLA receipt. It returns two hashes, never predictions.
A sealed report is reproducible without calling either model or simulator.
"""

import os
from pathlib import Path
import re
import subprocess
import sys

from experiment import Invalid, require
from hybrid_run import encode, sha
import temporal_reads_bank as source
import temporal_reads_feeds as feeds
import temporal_reads_house as house
import temporal_reads_jobs as jobs
import temporal_reads_nano as nano
import temporal_reads_score as score
from temporal_reads_simulator import echo
import temporal_reads_stability as stability

_READER = "d11eea34dd5334bccfee16bcf56c516b2b338f49"
_DRIVER = Path(__file__).absolute().parent
_COLUMNS = {"forward", "reverse"}
_NAME = re.compile(r"(forward|reverse)-(nano|parakeet)-batch-[0-9]{4}\.jsonl")


def _child(root, tag, index, job, seal, binary, anchor):
    """Verify offline on the original import path, not by trusting a row digest."""
    require(
        isinstance(anchor, Path)
        and anchor.is_absolute()
        and anchor == anchor.resolve(strict=True)
        and jobs.revision(anchor) == _READER
        and isinstance(binary, Path)
        and binary.is_relative_to(anchor)
        and binary.resolve(strict=True) == binary
        and os.pathsep not in str(anchor)
        and os.pathsep not in str(_DRIVER),
        "hx967_reader",
    )
    env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "LC_ALL", "LANG", "VIRTUAL_ENV")
        if k in os.environ
    }
    env.update(
        PYTHONPATH=os.pathsep.join(
            map(
                str,
                (
                    anchor / "workers/nexa-ml/src",
                    anchor / "tests-v2/voice_lab",
                    _DRIVER,
                ),
            )
        ),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        TRANSFORMERS_VERBOSITY="error",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="",
    )
    command = [
        sys.executable,
        "-BsuP",
        "-m",
        "temporal_reads_jobs",
        str(root),
        tag,
        index,
        job,
        "--binary",
        str(binary),
        "--verify",
        seal,
    ]
    try:
        result = subprocess.run(
            command,
            env=env,
            cwd=_DRIVER.parents[1],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=480,
            umask=0o077,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise Invalid("hx967_child") from None
    require(result.returncode == 0, "hx967_child")
    return result.stdout


def _wla(root, tag, index, job, seal, reader, anchor):
    proof = _child(root, tag, index, job, seal, reader, anchor)
    doc = jobs.receipt(root, tag, job, seal)
    body = doc["payload"]
    rows = body["rows"]
    require(
        doc["binding"] == index
        and "wla-" + doc["order"] == job
        and proof == f"{seal} {sha(encode(rows))}\n".encode(),
        "hx967_proof",
    )
    column = {r["key"]: r for r in rows}
    require(len(column) == len(rows), "hx967_repeated")
    return column, dict(
        load_ns=body["load_ns"],
        rss_kib=body["rss_kib"],
        first=doc["first"],
        rest=doc["rest"],
        all=doc["all"],
    )


def _inputs(root, tag, bank, index, seals, reader, anchor):
    doc = jobs.bound(root, tag, bank, index)
    require(
        type(seals) is dict
        and set(doc["jobs"]) == seals.keys()
        and all(type(k) is str and jobs._pin(v) for k, v in seals.items())
        and len(set(seals.values())) == len(seals),
        "hx967_seals",
    )
    pcm = jobs._load(root, doc)
    wla, load, batches = {}, {}, []
    for job in doc["jobs"]:
        pin = seals[job]
        if job.startswith("wla-"):
            d = job[4:]
            wla[d], load[d] = _wla(root, tag, index, job, pin, reader, anchor)
        else:
            evidence = jobs.receipt(root, tag, job, pin)
            batches.append(nano.verify(root, pcm, index, len(batches), evidence))
    require(wla.keys() == _COLUMNS, "hx967_orders")
    columns, cost = feeds.feeds(bank, wla, batches)
    return columns, dict(reads=cost, wla_process=load)


def _folder(root, tag):
    path = jobs._base(root, tag)
    return path.with_name(path.name + "-house")


def _open(folder, pin):
    require(jobs._pin(pin), "hx967_pin")
    jobs.stage.private(folder, folder=True)
    raw = jobs.stage.locked(folder / "report.json", pin)
    doc = jobs.stage.record(raw, "hx967_report")
    require(
        type(doc) is dict
        and type(doc.get("outputs")) is dict
        and raw == encode(doc)
        and {p.name for p in folder.iterdir()} == {*doc["outputs"], "report.json"},
        "hx967_report",
    )
    saved = {}
    for name, digest in doc["outputs"].items():
        require(_NAME.fullmatch(name) and jobs._pin(digest), "hx967_name")
        saved[name] = jobs.stage.locked(folder / name, digest)
    return saved


def _simulate(bank, columns, execute, stored):
    files, proof, results = house.run(bank, columns, execute, stored=stored)
    require(all(_NAME.fullmatch(k) for k in files), "hx967_output")
    check = {order: score.report(bank, *result) for order, result in results.items()}
    paired = stability.report(bank, results)
    return files, dict(proof=proof, orders=check, stability=paired)


def evaluate(
    root,
    tag,
    campaigns,
    pins,
    index,
    seals,
    reader,
    anchor,
    binary,
    pin,
    *,
    verify=None,
    progress=None,
):
    """Use only external pins. Return the report hash and aggregate document."""
    folder = _folder(root, tag)
    if verify is None:
        require(not os.path.lexists(folder), "hx967_existing")
        stored = None
    else:
        stored = _open(folder, verify)
    target = echo._target(binary, pin)
    identity, stamp = target
    require(type(seals) is dict, "hx967_seals")
    frozen = seals.copy()
    bank = source.prepare(root, campaigns, pins, progress=progress)
    columns, cost = _inputs(root, tag, bank, index, frozen, reader, anchor)

    def execute(body):
        return echo.execute(root, binary, stamp, body)

    files, result = _simulate(
        bank, columns, execute if stored is None else None, stored
    )
    report = dict(
        schema="nexa-synthetic-hx967-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        index=index,
        tag=tag,
        binding=bank.binding(),
        seals=frozen,
        simulator=identity,
        cost=cost,
        outputs={k: sha(v) for k, v in files.items()},
        **result,
    )
    raw = encode(report)
    digest = sha(raw)
    require(verify is None or digest == verify, "hx967_replay")
    jobs.bound(root, tag, bank, index)
    reopened = source.prepare(root, campaigns, pins, progress=progress)
    jobs.bound(root, tag, reopened, index)
    for job, seal in frozen.items():
        jobs.receipt(root, tag, job, seal)
    require(
        frozen == seals
        and target == echo._target(binary, pin)
        and raw == encode(report),
        "hx967_changed",
    )
    if verify is None:
        jobs.stage.store_new(root, folder, {**files, "report.json": raw})
    require(_open(folder, digest) == files, "hx967_changed")
    return digest, report
