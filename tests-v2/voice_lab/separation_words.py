"""SS120-W. Two local Turbo sweeps of SS114's first synthetic deliveries.

The preflight digest binds the complete schedule before any worker loads.
Every shard starts its own unshared service. Verification rebuilds both
the input crops and RPC joins, without decoding or writing anything.
"""

import asyncio
import logging
import os
from pathlib import Path
import sys

import numpy as np

import delivery_signal_runs as runs
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import separation_inputs as src

GRID = "7d8cd8c4438f98a3e6433aa8a2ce50093dd55b19c4f0c02642c84c4ddf423bfd"
ARMS = src.ARMS
ORDERS = ("forward", "reverse")
WIDTH = 703
SHARDS = (0, 1)
INDEX = runs.INDEX
FILES = (*(f"{d}-{i}.json" for d in ORDERS for i in SHARDS), "metrics.json")


def _jobs(jobs, n):
    """Arms can publish at different offsets or lengths, including no clip."""
    require(type(jobs) is list and len(jobs) == n, "ss120w_jobs")
    frozen, seen = [], set()
    for job in jobs:
        require(type(job) is tuple and len(job) == 3, "ss120w_job")
        key, arm, pcm = job
        require(
            type(key) is str
            and runs.probe._ID.fullmatch(key)
            and type(arm) is str
            and arm in ARMS
            and (key, arm) not in seen,
            "ss120w_position",
        )
        seen.add((key, arm))
        require(
            type(pcm) is np.ndarray
            and pcm.ndim == 1
            and pcm.dtype == np.dtype("<f4")
            and pcm.dtype.metadata is None
            and pcm.flags.c_contiguous
            and not pcm.flags.writeable
            and type(pcm.base) is bytes
            and len(pcm.base) == pcm.nbytes
            and 0 < pcm.size <= 112000
            and pcm.size % 1280 == 0
            and np.isfinite(pcm).all()
            and np.abs(pcm).max() <= 1,
            "ss120w_wave",
        )
        frozen.append((key, arm, pcm.base))
    return frozen


def _inventory(data):
    before, cases, clips, extra, jobs, inventory = data
    schedule = _jobs(jobs, WIDTH * len(SHARDS))
    require(
        tuple(clips) == tuple(extra) == ARMS
        and len(cases) == 1204
        and tuple(len(clips[a]) for a in ARMS) == src.SIZES
        and [(k, a) for k, a, _ in schedule]
        == [(k, a) for k in cases for a in ARMS if k in clips[a]]
        and all(list(clips[a]) == [k for k in cases if k in clips[a]] for a in ARMS)
        and sha(encode(inventory)) == GRID
        and encode(inventory) == encode(src._inventory(cases, clips, extra, jobs)),
        "ss120w_grid",
    )
    return before, inventory


def _header(root, data):
    snapshot, inventory = _inventory(data)
    node = stage.private(root, folder=True)
    source, code = runs._source()
    identity, weights = runs._identity(root, source)
    for mod in (src, src.repeat, src.s, src.s.cross, sys.modules[__name__]):
        path = Path(mod.__file__).resolve()
        require(path.parent == exp.LAB and path.is_file(), "ss120w_location")
        code[path.name] = exp.digest(path)
    require(snapshot == src._stamps(root), "ss120w_changed")
    header = dict(
        schema="nexa-ss120-asr-v1",
        synthetic_only=True,
        diagnostic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        initial_trial_eligible=False,
        pilot=False,
        source=source,
        code=code,
        identity=identity,
        inventory=inventory,
        input_pin=GRID,
        orders=list(ORDERS),
        calls_per_service=WIDTH,
        services_per_order=len(SHARDS),
    )
    return node, weights, encode(header)


def _stored(folder, pin):
    return runs._stored(folder, pin, False, names=FILES)


async def _series(root, header, data, cached):
    identity = stage.record(header, "ss120w_manifest")["identity"]
    clips, jobs = data[2], data[4]
    output, passes, metrics = {}, {}, {}
    for order in ORDERS:
        schedule = jobs.copy() if order == "forward" else jobs[::-1]
        found = {}
        for i in SHARDS:
            name = f"{order}-{i}.json"
            chunk = schedule[i * WIDTH : (i + 1) * WIDTH]
            want = _jobs(chunk, WIDTH)
            if cached is None:
                # The caller cannot substitute a changed view after the plan.
                def plan(rows, expected=want):
                    actual = _jobs(rows, WIDTH)
                    require(actual == expected, "ss120w_plan")
                    return actual

                raw = encode(await runs.probe._capture_jobs(root, chunk, plan))
            else:
                raw = cached[name]
            require(0 < len(raw) <= stage.LIMIT, "ss120w_size")
            require(_jobs(chunk, WIDTH) == want, "ss120w_changed")
            reads, measured = runs.judge._verify(
                chunk, runs._load_pass(raw), identity, ARMS
            )
            for key, group in reads.items():
                for arm, reading in group.items():
                    require((key, arm) not in found, "ss120w_repeat")
                    found[key, arm] = reading
            output[name] = raw
            metrics[name] = measured
        require(found.keys() == {(k, a) for k, a, _ in jobs}, "ss120w_reads")
        passes[order] = {a: {k: found[k, a] for k in clips[a]} for a in ARMS}
    output["metrics.json"] = encode(metrics)
    require(set(output) == set(FILES), "ss120w_outputs")
    manifest = stage.record(header, "ss120w_manifest")
    manifest["outputs"] = {name: sha(raw) for name, raw in output.items()}
    output[INDEX] = encode(manifest)
    require(all(0 < len(raw) <= stage.LIMIT for raw in output.values()), "ss120w_size")
    return output, passes


async def _process(root, *, verify=None, acquire=None):
    require(isinstance(root, Path) and root.is_absolute(), "ss120w_root")
    require(
        verify is None or (acquire is None and runs.provenance.digest(verify)),
        "ss120w_mode",
    )
    require(acquire is None or runs.provenance.digest(acquire), "ss120w_mode")
    node = stage.private(root, folder=True)
    folder = root / src.OUT
    cached = _stored(folder, verify) if verify is not None else None
    if acquire is not None:
        require(not os.path.lexists(folder), "ss120w_new")
    data = src.load(root)
    first, weights, header = _header(root, data)
    require(os.path.samestat(node, first), "ss120w_changed")
    if cached is not None:
        manifest = runs._load_pass(cached[INDEX])
        manifest.pop("outputs")
        require(encode(manifest) == header, "ss120w_manifest")
    if acquire is not None:
        require(acquire == sha(header), "ss120w_preflight")
    if cached is None and acquire is None:
        return sha(header), None
    output, passes = await _series(root, header, data, cached)
    last, current, check = _header(root, data)
    require(
        os.path.samestat(node, last) and weights == current and header == check,
        "ss120w_changed",
    )
    seal = sha(output[INDEX])
    if cached is None:
        stage.store_new(root, folder, output)
    else:
        require(seal == verify and output == cached, "ss120w_replay")
    require(_stored(folder, seal) == output, "ss120w_storage")
    return seal, (data[1], data[2], passes)


def run(root, *, verify=None, acquire=None):
    """Without a mode, return the plan seal. Decoding needs that exact seal."""
    return asyncio.run(_process(root, verify=verify, acquire=acquire))[0]


def load(root, seal):
    require(runs.provenance.digest(seal), "ss120w_pin")
    return asyncio.run(_process(root, verify=seal))[1]


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--acquire")
    group.add_argument("--verify")
    args = parser.parse_args(argv)
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        print(run(args.root, acquire=args.acquire, verify=args.verify))
        return 0
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except Exception:
        print("ss120w_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())
