"""FT109. Repeat FT63 in a separate, revision-bound directory (synthetic only)."""

import os
from pathlib import Path
import re
import sys

import delivery_echo_run as echo
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage


def folder(root, revision):
    require(
        type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision),
        "ft109_revision",
    )
    stage.private(root, folder=True)
    return root / ("ft109-echo-" + revision)


def _manifest(files, source):
    names = {name for _, _, name in echo.series(False)}
    outputs = names | {echo.TABLE}
    require(
        type(files) is dict
        and files.keys() == outputs | {echo.INDEX}
        and all(type(b) is bytes and 0 < len(b) <= stage.LIMIT for b in files.values()),
        "ft109_set",
    )
    raw = files[echo.INDEX]
    idx = stage.record(raw, "ft109_index")
    require(
        type(idx) is dict
        and type(idx.get("inputs")) is dict
        and idx["inputs"].keys() == names
        and all(
            type(v) is str and re.fullmatch("[0-9a-f]{64}", v)
            for v in (idx.get("order"), *idx["inputs"].values())
        ),
        "ft109_inputs",
    )
    expected = dict(
        schema="ft63-run-v1",
        pilot=False,
        source=source,
        cases=echo.CASES,
        deliveries=echo.INVENTORY,
        n=312,
        order=idx["order"],
        inputs=idx["inputs"],
        outputs={n: sha(files[n]) for n in outputs},
    )
    require(encode(expected) == raw, "ft109_identity")
    return sha(raw)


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
    seal = _manifest(files, source)
    require(echo._target(binary, pin) == (live, stamp), "ft109_identity")
    if verify is None:
        with stage.pending(root, target) as tmp:
            for name, body in files.items():
                stage.publish(tmp / name, body)
            echo._saved(tmp, False, seal, files)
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
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        return 1
    except Exception:
        print("ft109_error", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
