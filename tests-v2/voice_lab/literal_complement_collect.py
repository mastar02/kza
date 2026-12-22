"""WN15-F. Replay the CPU reader on authenticated, synthetic LP5 crops."""

import os
from pathlib import Path
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import literal_complement_inputs as inputs
import literal_complement_run as reader

# Bind both FJ1 and its shared VD54 helpers, including the production-like
# test binary pair. A new seal never changes the original measurements.
INPUTS = "4c12e23e34d9df529500f5647890ede15c28d7eba60202154dad3b8262e0c5e0"
READER = "16ea57a30a9771a8c2a83d1a0ca2c17c600e1d2f4a9fcb789849920b11a85d1e"


# The only changed leaf of the 274-module input closure is journey_run.
# WK482 completes the WK475 launcher. LP5 rechecks existing receipts without launching.
# The reader is common to both, and the actual closure stays in the bank seal.
_INVENTORIES = (
    (
        "25bc106effe7fcaf2991d03947ac613107c9594d39746b564f7fbb4c145ad6fd",
        INPUTS,
    ),
    (
        "acfe452c13a26be3bf432a80ad534a5fb9ac55145094bde2470482341320f772",
        "cb5b76e74d0afd380fdb8328d41a65944953301178282eece41ca7e9f42b5203",
    ),
)


def _frozen():
    source = inputs.source()
    require(
        type(source) is str
        and (exp.digest(exp.LAB / "journey_run.py"), source) in _INVENTORIES
        and reader.source() == READER
        and reader.store is inputs.lp5.storage
        and inputs.Bank is reader.Bank,
        "wn15f_version",
    )
    return source


def _same(source):
    require(type(source) is str and source == _frozen(), "wn15f_version")


def load(root, blocks):
    reader.store.private(root, folder=True)
    source = _frozen()
    bank = inputs.load(root, blocks)
    _same(source)
    require(len(bank.forward) == {2: 142, 3: 222, 16: 1204}[len(blocks)], "wn15f_size")
    return bank, source


def recheck(root, blocks, bank, source):
    _same(source)
    inputs.recheck(root, blocks, bank)
    _same(source)


def collect(root, blocks, replica=None, verify=None):
    require(
        (replica is None and verify is not None)
        or (type(replica) is int and replica in (1, 2) and verify is None),
        "wn15f_arguments",
    )
    bank, source = load(root, blocks)
    if verify is not None:
        # Comparing the two semantic digests is a later decision. Preserve
        # differences and the exact two pass orders, even when one abstains.
        votes = reader.verified(root, bank, verify, producer=READER)
        answer = sha(encode([bank.seal, verify, votes]))
    else:
        answer = reader.produce(root, bank, replica)
    # A file alone is not accepted evidence. Publish the pin to the caller
    # only after authenticating the original ledgers and rebuilding all slots.
    recheck(root, blocks, bank, source)
    if verify is None:
        reader.store.locked(reader._path(root, bank, replica), answer)
    else:
        for n, pin in enumerate(verify, 1):
            reader.store.locked(reader._path(root, bank, n), pin)
    return answer


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--block", action="append", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replica", type=int, choices=(1, 2))
    mode.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        print(collect(args.root, args.block, args.replica, args.verify))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        known = {"wn15f_" + s for s in ("version", "size", "arguments")}
        print(
            str(exc)
            if type(exc) is exp.Invalid and str(exc) in known
            else "wn15f_invalid",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
