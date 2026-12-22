"""IN614-R. One sealed block of the synthetic switch challenge in the FJ1 house.

Blocks 0..15 partition bank A. Block 16 repeats four requests for wiring only.
Acquisition pins the independent native checkout and the Python producer.
Reopening needs the external index pin, never a running worker or binary.
"""

import asyncio
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import journey_child as child
import journey_identity as provenance
import journey_inputs as src
import journey_join as transport
import journey_run as fj
import profile_stage as storage
import switch_challenge_bank as bank
import voice_design_house as house

TEST = child.SWITCH
SCHEMA = "nexa-synthetic-in614-run-v1"
WIRE = "nexa-synthetic-journey-in614-r1"
PLAN = "621c0c89d5fab6176543c36dbb35be51f9343762622539d5dfbb2f5574bece27"
BANK = "ce45ff9773f57c193234758669294678ff516c171ebc23951759b062c20b9d75"
FOLDER = "in614-bank-a"
OUTPUTS = fj.OUTPUTS
DRIVER = (
    "switch_journey.py",
    "switch_challenge_bank.py",
    "addressed_bank.py",
    "voice_design_house.py",
    "experiment.py",
    "profile_stage.py",
    "hybrid_run.py",
)


def calendar(slots, block):
    """Bind a cached manifest in its original order, including all unused slots."""
    require(type(block) is int and 0 <= block <= 16, "in614r_block")
    grid = list(bank.grid())
    require(
        type(slots) is dict
        and len(slots) == len(grid) == 384
        and list(slots) == [c["id"] for c in grid]
        and sha(b"".join(map(encode, slots.values()))) == BANK,
        "in614r_bank",
    )
    selected = grid[0:16:4] if block == 16 else grid[24 * block : 24 * (block + 1)]
    return [
        dict(
            id=c["id"],
            scene="solo",
            fault="none",
            model="silent",
            initial="off_off" if c["item"] % 4 == 2 else "on_off",
        )
        for c in selected
    ]


def _target(wt, binary, revision, pin):
    # src.target checks the release path, digest and clean, separate checkout.
    identity = src.target(wt, binary, revision, pin)
    try:
        result = subprocess.run(
            [str(binary), "--ignored", "--exact", TEST, "--list", "--format", "terse"],
            cwd=wt,
            env=dict(PATH="/usr/bin:/bin", LC_ALL="C", CUDA_VISIBLE_DEVICES=""),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        raise Invalid("in614r_list") from None
    require(
        result.stdout == f"{TEST}: test\n".encode("ascii")
        and not result.stderr
        and src.target(wt, binary, revision, pin) == identity,
        "in614r_list",
    )
    return dict(identity, test=TEST)


def _basis(source, driver, target, block, order):
    provenance.source(source)
    provenance.binary(target, TEST)
    require(
        type(driver) is dict
        and driver.keys() == set(DRIVER)
        and all(map(provenance.digest, driver.values()))
        and "journey_child.py" in source["journey"],
        "in614r_source",
    )
    return dict(
        schema=SCHEMA,
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        source=source,
        driver=driver,
        binary=target,
        block=block,
        schedule=sha(encode(order)),
        cases=len(order),
        plan=PLAN,
        assets=src.ASSETS,
        bank=BANK,
    )


def _rows(raw, order):
    require(raw.endswith(b"\n") and raw.count(b"\n") == len(order), "in614r_alignment")
    rows = [storage.record(line, "in614r_receipt") for line in raw[:-1].split(b"\n")]
    # Check our exact wire tag first. Only typed, temporary views are adapted.
    require(
        all(
            type(row) is dict
            and row.get("schema") == WIRE
            and house._receipt(dict(row, schema=house.SCHEMA), case)
            for row, case in zip(rows, order, strict=True)
        ),
        "in614r_alignment",
    )
    return rows


def _read(slots, data, receipts, raw):
    require(
        all(
            type(b) is bytes and 0 < len(b) <= storage.LIMIT
            for b in (data, receipts, raw)
        ),
        "in614r_size",
    )
    idx = storage.record(data, "in614r_index")
    order = calendar(slots, idx["block"])
    fixed = _basis(idx["source"], idx["driver"], idx["binary"], idx["block"], order)
    provenance.native(idx["native"], fj.CLOCK)
    files = {OUTPUTS[0]: sha(receipts), OUTPUTS[1]: sha(raw)}
    require(
        data == encode(dict(fixed, native=idx["native"], files=files)), "in614r_origin"
    )
    rows = _rows(receipts, order)
    reads = storage.record(raw, "in614r_rpc")
    require(raw == encode(reads), "in614r_rpc")
    fj.check_calls(reads)
    transport.join([dict(r, schema=src.SCHEMA) for r in rows], reads)
    provenance.asr(reads["identity"], idx["source"])
    return rows, reads, idx


def _output(root, out):
    require(
        isinstance(root, Path)
        and isinstance(out, Path)
        and out.parent == root
        and re.fullmatch(r"in614r-[a-z0-9-]{1,55}", out.name),
        "in614r_output",
    )
    storage.private(root, folder=True)


def _reopen(root, out, pin, slots):
    before = fj._stamp(root, out)
    data = storage.locked(out / OUTPUTS[2], pin)
    storage.locked(root / "in614.plan", PLAN)
    if slots is None:
        slots = bank.load(root, root / FOLDER, BANK)
    result = _read(slots, data, *(storage.locked(out / k) for k in OUTPUTS[:2]))
    require(before == fj._stamp(root, out), "in614r_changed")
    return result


def verified(root: Path, out: Path, pin: str, slots=None):
    """Use bank.load's checked slots to amortize WAV verification across blocks."""
    with fj._evidence():
        _output(root, out)
        require(provenance.digest(pin), "in614r_pin")
        return _reopen(root, out, pin, slots)


async def _measure(root, binary, order):
    import journey_asr

    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        runtime = Path(tmp).resolve()
        before = storage.private(runtime, folder=True)
        data = encode(order)
        async with journey_asr.serve(root, runtime) as service:
            storage.publish(runtime / "input.json", data)
            perf = await child.switch(
                binary, runtime, src.environment(root, runtime, sha(data)), len(order)
            )
            async with asyncio.timeout(20):
                while True:
                    calls = service.snapshot()
                    if not calls["inflight"] and not calls["counts"]["pending"]:
                        drained = encode(calls)
                        break
                    await asyncio.sleep(0.05)
        require(encode(service.snapshot()) == drained, "in614r_late")
        require(
            os.path.samestat(before, storage.private(runtime, folder=True))
            and storage.locked(runtime / "input.json") == data,
            "in614r_runtime",
        )
        return perf, storage.locked(runtime / OUTPUTS[0]), drained


async def run(root, out, wt, binary, revision, pin, block, *, preflight=False):
    def attest():
        storage.locked(root / "in614.plan", PLAN)
        slots = bank.load(root, root / FOLDER, BANK)
        order = calendar(slots, block)
        require(src.native_assets(root) == src.ASSETS, "in614r_assets")
        target = _target(wt, binary, revision, pin)
        driver = {name: exp.digest(exp.LAB / name) for name in DRIVER}
        fixed = _basis(fj.source(), driver, target, block, order)
        stamps = exp.stamps(
            dict(
                binary=binary,
                plan=root / "in614.plan",
                manifest=root / FOLDER / "manifest.jsonl",
            )
        )
        return slots, order, fixed, stamps

    with fj._evidence():
        _output(root, out)
        require(type(preflight) is bool and not os.path.lexists(out), "in614r_new")
        slots, order, idx, before = attest()
        fixed = encode(idx)
        if preflight:
            return sha(fixed)
        perf, raw, reads = await _measure(root, binary, order)
        _, repeated, after, stamps = attest()
        require(
            fixed == encode(idx) == encode(after)
            and before == stamps
            and encode(order) == encode(repeated),
            "in614r_drift",
        )
        files = {OUTPUTS[0]: raw, OUTPUTS[1]: reads}
        data = encode(
            dict(idx, native=perf, files={k: sha(v) for k, v in files.items()})
        )
        # Validate before and after writing. Install only the complete private set.
        _read(slots, data, raw, reads)
        with storage.pending(root, out) as staged:
            for name, body in dict(files, **{OUTPUTS[2]: data}).items():
                storage.publish(staged / name, body)
            _reopen(root, staged, sha(data), slots)
            await asyncio.sleep(0)
        return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    for name, kind in (("wt", Path), ("binary", Path), ("revision", str), ("pin", str)):
        p.add_argument("--" + name, type=kind, action="append")
    p.add_argument("--block", choices=[str(i) for i in range(17)], action="append")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--verify", action="append")
    action.add_argument("--preflight", action="count")
    args = p.parse_args(argv)
    try:
        native = (args.wt, args.binary, args.revision, args.pin, args.block)
        if args.verify is not None:
            require(len(args.verify) == 1 and not any(native), "in614r_args")
            pin = args.verify[0]
            verified(args.root, args.out, pin)
        else:
            require(
                args.preflight in (None, 1) and all(v and len(v) == 1 for v in native),
                "in614r_args",
            )
            wt, binary, revision, digest, block = (v[0] for v in native)
            pin = asyncio.run(
                run(
                    args.root,
                    args.out,
                    wt,
                    binary,
                    revision,
                    digest,
                    int(block),
                    preflight=bool(args.preflight),
                )
            )
    except (
        Invalid,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        LookupError,
        ImportError,
        ArithmeticError,
    ):
        print("IN614-R invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
