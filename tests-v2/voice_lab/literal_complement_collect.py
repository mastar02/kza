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


# WN15 validates existing LP5 receipts and never launches new trials. Only
# two modules in the 274-module closure changed: the WK475/WK482 P12
# launcher and the subsequent IN614 switch launcher. Never accept their
# digests independently or substitute the current seal on older receipts.
_CHILD = "811dd8780ddfd48038a369883f096c38cbe855b853e1380e661cf436504ce136"
_P12 = "acfe452c13a26be3bf432a80ad534a5fb9ac55145094bde2470482341320f772"
_INVENTORIES = (
    (
        "25bc106effe7fcaf2991d03947ac613107c9594d39746b564f7fbb4c145ad6fd",
        _CHILD,
        INPUTS,
    ),
    (
        _P12,
        _CHILD,
        "cb5b76e74d0afd380fdb8328d41a65944953301178282eece41ca7e9f42b5203",
    ),
    (
        _P12,
        "e896a07f1045d48e783f574e987fcef8f94714ef0e73e82163a54cdd30ea8554",
        "eb297666d2230f7f2e809f433d4763fed54199b1c0d6b9fc1877542d38d5facf",
    ),
)


def _frozen():
    source = inputs.source()
    runner = exp.digest(exp.LAB / "journey_run.py")
    child = exp.digest(exp.LAB / "journey_child.py")
    require(
        type(runner) is type(child) is type(source) is str
        and (runner, child, source) in _INVENTORIES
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
