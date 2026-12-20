"""SS132-W. Two local Turbo sweeps of additional VD86 publications only."""

import os
from pathlib import Path
import sys

import numpy as np

import delivery_signal_runs as runs
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import separation_rescue_inputs as src
import separation_measure as measurement
import voice_design_bank as bank
import voice_design_outcomes as policy

PLAN = "be284b000b927a075763391a38a68e8e0570491e1022bed7b2be642e805e2ae0"
BASE = "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253"
ORDERS = ("forward", "reverse")
ARMS = ("noisy", "clean", "enhance")
MAX_CALLS = 312  # FT64-V's one-view limit
WIDTH = MAX_CALLS  # per service, independent of the FT63 wire batch
INDEX = runs.INDEX
# Fixed upstream captures, published and checked before the ASR comparison.
# SS132 has no empty/oversize reading or multi-batch FT63 receipts. A new
# detector run is a new experiment and must register its own denominators.
REFERENCES = {
    "noisy": ("bfcd5337b72cc55b35dc65936fbdce3c749dd0e93aece53c60aaaf3602eeb309", 245),
    "clean": ("2f0790f9ed10b7890ea4bd4fc79d1b1272df08591e3449e80449cab83d9e7a6c", 211),
    "enhance": ("89f4665aa39e95bc569af8c0d03bca5e954f433c506dc219faf49e172e3027ec", 56),
}


def source(modules):
    identity, files = runs._source()

    def include(name, pin):
        require(files.setdefault(name, pin) == pin, "ss132_dependency_change")

    for name, pin in measurement._sources().items():
        include(name + ".py", pin)
    for name in (
        "sherpa_score",
        "fresh_mix",
        "fresh_matrix",
        "voice_design_mix",
        "delivery_signal_words",
        "separation_rescue_echo",
        "separation_rescue_score",
        "separation_rescue_run",
        "separation_rescue_inputs",
        "separation_rescue_words",
    ):
        path = exp.LAB / (name + ".py")
        require(path.is_file() and path.resolve(strict=True) == path, "ss132_source")
        include(path.name, exp.digest(path))
    for module in modules:
        file = Path(module.__file__)
        require(
            file.is_file()
            and file == file.resolve(strict=True)
            and file.parent == exp.LAB,
            "ss132_location",
        )
        include(file.name, exp.digest(file))
    require(exp.digest(exp.LAB / "SEPARATION_RESCUE.md") == PLAN, "ss132_protocol")
    return dict(checkout=identity, files=files, plan=PLAN)


def context(root, arm, anchor):
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and root.resolve(strict=True) == root,
        "ss132_root",
    )
    require(
        type(arm) is str
        and arm in ARMS
        and runs.provenance.digest(anchor)
        and anchor == REFERENCES[arm][0],
        "ss132_arm",
    )
    node = store.private(root, folder=True)
    folder = root / ("ss98-vd86-" + arm + "-measure")
    stamp = bank._snapshot(folder)
    store.locked(folder / "summary.json", anchor)
    code = source(
        (
            src,
            measurement,
            measurement.cross,
            policy,
            bank,
            store,
            sys.modules[__name__],
        )
    )
    identity, weights = runs._identity(root, code["checkout"])
    return (node.st_dev, node.st_ino, stamp, weights), code, identity


def plan(jobs, keys, arm, waves):
    require(
        type(jobs) is list
        and 0 < len(jobs) == len(keys)
        and arm in ARMS
        and len(keys) == len(set(keys)),
        "ss132_jobs",
    )
    schedule = []
    for key, job in zip(keys, jobs, strict=True):
        require(type(job) is tuple and len(job) == 3, "ss132_job")
        name, view, wave = job
        require(
            type(key) is type(name) is type(view) is str
            and name == key
            and view == arm
            and type(wave) is np.ndarray
            and wave.dtype == np.dtype("<f4")
            and wave.dtype.metadata is None
            and wave.ndim == 1
            and wave.flags.c_contiguous
            and not wave.flags.writeable
            and type(wave.base) is bytes
            and len(wave.base) == wave.nbytes
            and 0 < wave.size <= 112000
            and np.isfinite(wave).all()
            and np.abs(wave).max() <= 1.0
            and sha(wave.base) == waves[name],
            "ss132_signal",
        )
        schedule.append((name, view, wave.base))
    return schedule


def header(arm, anchor, data, code, identity):
    cases, clips, jobs, inventory = data
    keys = list(clips)
    require(
        type(arm) is str
        and arm in ARMS
        and runs.provenance.digest(anchor)
        and (anchor, len(keys)) == REFERENCES[arm]
        and 0 < len(keys) <= MAX_CALLS
        and type(WIDTH) is int
        and 0 < WIDTH <= MAX_CALLS,
        "ss132_population",
    )
    require(
        len(cases) == 1528
        and inventory["suite"] == "vd86"
        and inventory["arm"] == arm
        and inventory["anchor"] == anchor
        and inventory["baseline"] == BASE
        and inventory["synthetic_only"] is True
        and inventory["production_authorized_by_report"] is False
        and inventory["independent_validation"] is False
        and keys == inventory["additional"] == [k for k in cases if k in clips]
        and len(keys) == inventory["counts"]["additional"]
        and all(inventory["baseline_flags"][k]["publications"] == 0 for k in keys)
        and inventory["cases_sha256"] == sha(encode(list(cases.items())))
        and inventory["first_clips_sha256"] == sha(encode(list(clips.items())))
        and set(inventory["wave_sha256"]) == set(keys),
        "ss132_grid",
    )
    frozen = plan(jobs, keys, arm, inventory["wave_sha256"])
    require(
        all(
            len(pcm) == (clips[k]["end"] - clips[k]["start"]) * 4
            for k, _, pcm in frozen
        )
        and sha(encode([(k, view, sha(pcm), len(pcm) // 4) for k, view, pcm in frozen]))
        == inventory["schedule_sha256"],
        "ss132_schedule",
    )
    return dict(
        schema="nexa-ss132-asr-v1",
        pilot=False,
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        physical_actions_measured=False,
        diagnostic_only=True,
        arm=arm,
        reference=anchor,
        source=code,
        identity=identity,
        inventory=sha(encode(inventory)),
        width=WIDTH,
        calls_per_order=len(keys),
        orders=list(ORDERS),
    )


def _jobs_for(arm, jobs, keys, waves):
    # No input can change after the acquisition manifest has been sealed.
    wanted = plan(jobs, keys, arm, waves)

    def validate(rows):
        require(plan(rows, keys, arm, waves) == wanted, "ss132_job_change")
        return wanted.copy()

    return validate


def _blocks(keys):
    for order in ORDERS:
        seq = keys if order == "forward" else keys[::-1]
        for i in range(0, len(seq), WIDTH):
            yield f"{order}-{i // WIDTH}.json", order, seq[i : i + WIDTH]


async def _series(root, data, manifest, cache):
    _, clips, jobs, inventory = data
    arm = manifest["arm"]
    keys = list(clips)
    pool = {job[0]: job for job in jobs}
    files, metrics = {}, {}
    passes = {order: {} for order in ORDERS}
    for name, order, expected in _blocks(keys):
        batch = [pool[k] for k in expected]
        validate = _jobs_for(arm, batch, expected, inventory["wave_sha256"])
        if cache is None:
            raw = encode(await runs.probe._capture_jobs(root, batch, validate))
        else:
            raw = cache[name]
        validate(batch)
        require(0 < len(raw) <= store.LIMIT, "ss132_volume")
        reads, metrics[name] = runs.judge._verify(
            batch, runs._load_pass(raw), manifest["identity"], (arm,)
        )
        require(
            list(reads) == expected
            and all(list(r) == [arm] for r in reads.values())
            and not passes[order].keys() & reads.keys(),
            "ss132_rpc",
        )
        passes[order].update({k: row[arm] for k, row in reads.items()})
        files[name] = raw
    for order in ORDERS:
        require(
            list(passes[order]) == (keys if order == "forward" else keys[::-1]),
            "ss132_order",
        )
        passes[order] = {k: passes[order][k] for k in keys}
    files["metrics.json"] = encode(metrics)
    return files, passes


def seal(root, folder, manifest, files, cached, verify):
    require(
        INDEX not in files and "outputs" not in manifest and manifest["pilot"] is False,
        "ss132_outputs",
    )
    names = tuple(files)
    files[INDEX] = encode(dict(manifest, outputs={k: sha(v) for k, v in files.items()}))
    require(
        all(type(v) is bytes and 0 < len(v) <= store.LIMIT for v in files.values()),
        "ss132_volume",
    )
    digest = sha(files[INDEX])
    if cached is None:
        require(verify is None, "ss132_verify")
        store.store_new(root, folder, files)
    else:
        require(digest == verify and cached == files, "ss132_replay")
    require(runs._stored(folder, digest, False, names=names) == files, "ss132_seal")
    return digest


async def process(root, arm, anchor, *, acquire=None, verify=None):
    require(
        (acquire is None or runs.provenance.digest(acquire))
        and (verify is None or (acquire is None and runs.provenance.digest(verify))),
        "ss132_mode",
    )
    before = context(root, arm, anchor)
    folder = root / ("ss132-" + arm + "-asr")
    if acquire is not None:
        require(not os.path.lexists(folder), "ss132_new")
    data = src.load(root, arm, anchor)
    require(before == context(root, arm, anchor), "ss132_change")
    manifest = header(arm, anchor, data, *before[1:])
    initial = encode(manifest)
    if verify is acquire is None:
        return sha(initial), None
    cache = None
    if verify is None:
        require(acquire == sha(initial), "ss132_preflight")
    else:
        names = [k for k, _, _ in _blocks(list(data[1]))] + ["metrics.json"]
        cache = runs._stored(folder, verify, False, names=names)
        prior = runs._load_pass(cache[INDEX])
        prior.pop("outputs")
        require(encode(prior) == initial, "ss132_prior")
    files, passes = await _series(root, data, manifest, cache)
    require(
        before == context(root, arm, anchor)
        and encode(manifest)
        == initial
        == encode(header(arm, anchor, data, *before[1:])),
        "ss132_change",
    )
    pin = seal(root, folder, manifest, files, cache, verify)
    return pin, (data[0], data[1], passes, data[3])
