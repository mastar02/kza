"""FT109. Repeat FT63 in a separate, revision-bound directory (synthetic only)."""

import os
from pathlib import Path
import re

import delivery_echo_run as echo
import experiment as exp
from experiment import require
from hybrid_run import sha
import profile_stage as stage


def folder(root, revision):
    require(
        type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision),
        "ft109_revision",
    )
    stage.private(root, folder=True)
    return root / ("ft109-echo-" + revision)


def run(root, binary, pin, revision, verify=None):
    target = folder(root, revision)
    source = dict(git=revision, binary=pin, test=echo.TEST)
    live, stamp = echo._target(binary, pin)
    require(live == source, "ft109_source")
    if verify is None:
        require(not os.path.lexists(target), "ft109_new")
        stored = None
    else:
        stored = echo._saved(target, False, verify)
    files = echo._files(root, binary, pin, False, stored)
    raw = files[echo.INDEX]
    index = stage.record(raw, "ft109_index")
    require(
        index["source"] == source
        and echo._target(binary, pin) == (live, stamp)
        and index["n"] == 312
        and index["cases"] == echo.CASES
        and index["deliveries"] == echo.INVENTORY
        and index["pilot"] is False,
        "ft109_identity",
    )
    seal = sha(raw)
    if verify is None:
        stage.store_new(root, target, files)
    else:
        require(verify == seal and stored == files, "ft109_recheck")
    echo._saved(target, False, seal, files)
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("revision")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(**vars(args)))
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
