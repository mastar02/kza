"""Acquire WK475 only from the sealed synthetic FJ1 bank. No house connections."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import signal
import sys

import adapted_journey as driver
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as origin
import journey_inputs as src
import journey_run as run
import profile_stage as storage

PLAN = "784e36128692d19f88dd53a17b3cdf6ac2c563d8520ccac5d185e93c1d5e7bb5"
REVISION = "e54bebc9e0cbcf7af9b78f980686c53ea36e9b9a"
BINARY = "20110aaa87749aa6430e8af3e94aa7fae2599998208e16a179253198dea8c10b"
HEAD = "9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184"
HEAD_SIZE = 4837
ENGINE = "wla1"
POLICIES = ("ordinary", "probe")
SCHEMA = "nexa-synthetic-wk475-acquisition-v1"
RECEIPTS, ASR, INDEX = run.OUTPUTS


def _location(root, folder):
    require(
        isinstance(root, Path)
        and isinstance(folder, Path)
        and folder.parent == root
        and re.fullmatch(r"wk475-[a-z0-9-]{1,55}", folder.name)
        and not folder.name.startswith("wk475-score-"),
        "wk475_folder",
    )
    storage.private(root, folder=True)


def _options(policy, arm, order, batch):
    require(
        type(policy) is str
        and policy in POLICIES
        and (arm != "control" or order == "forward"),
        "wk475_policy",
    )
    return driver._options(ENGINE, arm, order, batch)


def _assets(root, binary):
    # Both arms bind the same ONNX bytes, even when the ordinary test
    # deliberately never opens that head. WT307 defines the shared clock.
    files = dict(
        plan=run.ROOT / "NATIVE_P12.md",
        clock=run.ROOT / "ADAPTED_CLOCK.md",
        parser=run.ROOT / "adapted_bracket.py",
        code=run.ROOT / "native_p12.py",
        probe=root / "assets/models/wakeword/probe-12.onnx",
        binary=binary,
    )
    require(
        isinstance(binary, Path)
        and Path(__file__) == files["code"]
        and all(path.is_file() and path.resolve() == path for path in files.values()),
        "wk475_files",
    )
    return files


def _freeze(root, wt, binary, policy, options):
    files = _assets(root, binary)
    before = exp.stamps(files)
    require(
        exp.digest(files["plan"]) == PLAN
        and exp.digest(files["clock"]) == driver.PJ81_PLAN
        and storage.private(files["probe"]).st_size == HEAD_SIZE
        and sha(storage.locked(files["probe"])) == HEAD,
        "wk475_assets",
    )
    code = driver._code()
    code[files["code"].name] = exp.digest(files["code"])
    source = run.source()
    cases = src.bank(root)
    schedule = src.schedule(cases, options)
    require(src.native_assets(root) == src.ASSETS, "wk475_manifest")
    target = src.target(wt, binary, REVISION, BINARY)
    # FJ1 checks the path, revision, contents and r1 format of this binary.
    # Only the WK475 index selects an alternative test, with the same wire.
    journey = src.identity(source, target, options, schedule)
    require(
        target["test"] == src.TEST
        and target["git"] == REVISION
        and target["sha256"] == BINARY
        and run.SUBORDINATE_TEST == "journey::live_synthetic_p12"
        and src.TEST == "journey::live_synthetic_house",
        "wk475_target",
    )
    if policy == "probe":
        journey = dict(journey, binary=dict(target, test=run.SUBORDINATE_TEST))
    service, stamps = driver.command.attest(root, ENGINE)
    require(
        service["arm"] == ENGINE and service["export"] == driver.EXPORT,
        "wk475_service",
    )
    fixed = dict(
        schema=SCHEMA,
        journey=journey,
        policy=policy,
        engine=ENGINE,
        service=service,
        code=code,
        plan=PLAN,
        clock=driver.PJ81_PLAN,
        probe=HEAD,
    )
    require(exp.stamps(files) == before, "wk475_drift")
    return cases, schedule, fixed, (before, stamps)


def _decode(fixed, schedule, body, rows, reads):
    result = driver._decode(fixed, schedule, body, rows, reads)
    # New plan, same mandatory WT307 final bracket for every row.
    for row in result[0]:
        driver.adapted_bracket.check(row)
    return result


def _replay(root, folder, pin, wt, binary, policy, options):
    before = run._stamp(root, folder)
    body = storage.locked(folder / INDEX, pin)
    cases, schedule, fixed, _ = _freeze(root, wt, binary, policy, options)
    result = _decode(
        fixed,
        schedule,
        body,
        storage.locked(folder / RECEIPTS),
        storage.locked(folder / ASR),
    )
    require(run._stamp(root, folder) == before, "wk475_drift")
    return cases, *result


def verified(root, folder, pin, wt, binary, policy, arm, order, batch):
    """Require an index digest authenticated by the caller outside the folder.

    A preflight pin names the plan. Hashing an untrusted index in place cannot
    establish provenance, and this reader cannot verify where a pin came from.
    """
    with run._evidence():
        _location(root, folder)
        require(origin.digest(pin), "wk475_pin")
        return _replay(
            root, folder, pin, wt, binary, policy, _options(policy, arm, order, batch)
        )


async def acquire(root, folder, wt, binary, policy, arm, order, batch, *, pin=None):
    """A missing preflight pin computes only the plan. Replay never launches a model."""
    with run._evidence():
        _location(root, folder)
        require(not os.path.lexists(folder), "wk475_new")
        options = _options(policy, arm, order, batch)
        args = wt, binary, policy, options
        _, schedule, fixed, before = _freeze(root, *args)
        original, waves = encode(fixed), encode(schedule)
        await asyncio.sleep(0)
        if pin is None:
            return sha(original)
        require(origin.digest(pin) and sha(original) == pin, "wk475_plan")
        perf, raw, reads = await driver._measure(
            root,
            binary,
            schedule,
            ENGINE,
            subordinate=policy == "probe",
        )
        _, after, repeated, stamps = _freeze(root, *args)
        require(
            original == encode(fixed) == encode(repeated)
            and before == stamps
            and waves == encode(schedule) == encode(after),
            "wk475_drift",
        )
        body = driver._index(fixed, perf, raw, reads)
        _decode(fixed, schedule, body, raw, reads)
        with storage.pending(root, folder) as staged:
            for name, data in ((RECEIPTS, raw), (ASR, reads), (INDEX, body)):
                storage.publish(staged / name, data)
            _replay(root, staged, sha(body), *args)
            await asyncio.sleep(0)
        return sha(body)


class _Stop(driver._Stop):
    async def run(self, *args, pin):
        self.owner = asyncio.current_task()
        try:
            require(not self.requested, "wk475_stopped")
            return await acquire(*args, pin=pin)
        finally:
            self.owner = None


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    for key, kind, choices in (
        ("wt", Path, None),
        ("binary", Path, None),
        ("policy", str, POLICIES),
        ("arm", str, tuple(driver.BATCHES)),
        ("order", str, src.ORDERS),
        ("batch", int, None),
    ):
        parser.add_argument(
            "--" + key, type=kind, choices=choices, action="append", required=True
        )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="count")
    mode.add_argument("--acquire", action="append")
    mode.add_argument("--verify", action="append")
    mask = os.umask(0o077)
    stop = _Stop()
    previous = None
    try:
        require(signal.getsignal(signal.SIGTERM) is not None, "wk475_signal")
        previous = signal.signal(signal.SIGTERM, stop.signal)
        a = parser.parse_args(argv)
        require(
            a.preflight in (None, 1) and re.fullmatch("[a-z0-9-]{1,55}", a.label),
            "wk475_cli",
        )
        selected = (a.wt, a.binary, a.policy, a.arm, a.order, a.batch)
        require(all(len(v) == 1 for v in selected), "wk475_cli")
        args = tuple(v[0] for v in selected)
        folder = a.root / ("wk475-" + a.label)
        require(not stop.requested, "wk475_stopped")
        if a.verify:
            [pin] = a.verify
            verified(a.root, folder, pin, *args)
        else:
            [plan] = a.acquire or [None]
            pin = asyncio.run(stop.run(a.root, folder, *args, pin=plan))
        # As in WT136/307, a stop after rename can leave a complete folder.
        # Without a separately authenticated index pin it remains unverified.
        require(not stop.requested, "wk475_stopped")
        print(pin, flush=True)
    except (Exception, KeyboardInterrupt, asyncio.CancelledError):
        print("wk475_failure", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    # A stop during the write can leave a visible pin. Consumers must
    # require a zero exit status as well as the expected digest.
    if stop.requested:
        print("wk475_failure", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
