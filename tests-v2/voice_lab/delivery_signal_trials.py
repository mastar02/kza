"""FT64-C. Attach the sealed synthetic COMMAND readings to the FT63 simulation.

Only reads[0] changes. An observed tail can be quiet, nonquiet or unknown.
The experiment cannot fill a missing observation or infer a second read.
The same sealed FT63 file must be reproduced by the new binary, byte for
byte, before either direction can contribute to the comparison.
"""

import logging
import os
from pathlib import Path
import sys

import delivery_echo_run as echo
import delivery_signal_effects as effects
import delivery_signal_runs as signals
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_identity import digest
import profile_stage as stage

ANCHOR = "e2cee8446b20b62356d5bff0095527e818396b90e94abb00990c273e063d792a"
INDEX = signals.INDEX
TABLE = "effects.json"
FOLDER = "ft64-effects1"
MODEL = "silent"


def _series():
    for order in signals.PASSES:
        for view in effects.VIEWS:
            yield order, view, f"{order}-{view}.jsonl"


FILES = (TABLE, *(filename for _, _, filename in _series()))


def _anchor(root):
    archive = echo._saved(root / "ft63-echo1", False, ANCHOR)
    return {order: archive[f"{MODEL}-{order}.jsonl"] for order in signals.PASSES}


def _trials(root, binary, stamp, grid, anchors, stored):
    cases, ledger, baseline, items, passes = grid
    keys = signals.words._validate(cases, ledger, baseline, items, passes)
    require(
        keys == echo.selected(cases, items, False)
        and len(keys) == 312
        and all(len(items[k]["reads"]) == 1 for k in keys),
        "ft64c_reads",
    )
    files, inputs, results = {}, {}, {}
    for order, view, filename in _series():
        sequence = keys if order == "forward" else keys[::-1]
        payloads = {}
        for key in sequence:
            item = items[key]
            if view != "original":
                item = dict(item, reads=[passes[order][key][view]])
            payloads[key] = echo.payload(cases[key], baseline[key], item, MODEL)
        batch = echo._batch(list(payloads.values()))
        raw = (
            echo.execute(root, binary, stamp, batch)
            if stored is None
            else stored[filename]
        )
        if view == "original":
            require(raw == anchors[order], "ft64c_anchor")
        scored = echo.evaluate(raw, cases, payloads)
        inputs[filename] = sha(batch)
        files[filename] = raw
        results.setdefault(order, {})[view] = {k: scored[k] for k in keys}
    table = effects.report(*grid, results)
    files[TABLE] = encode(table)
    require(
        len(files) == 25
        and all(0 < len(body) <= stage.LIMIT for body in files.values()),
        "ft64c_size",
    )
    return files, inputs


def _files(root, binary, pin, readings, stored):
    source, stamp = echo._target(binary, pin)
    anchors = _anchor(root)
    grid = signals.load(root, readings)
    files, inputs = _trials(root, binary, stamp, grid, anchors, stored)
    # Reread under the same acquisition, model and code constraints. Verification
    # launches neither the engine nor a second round of the native simulation.
    again = signals.load(root, readings)
    require(
        echo._target(binary, pin) == (source, stamp)
        and anchors == _anchor(root)
        and all(
            encode(list(a.items())) == encode(list(b.items()))
            for a, b in zip(grid, again, strict=True)
        ),
        "ft64c_drift",
    )
    files[INDEX] = encode(
        dict(
            schema="ft64-effects-v1",
            pilot=False,
            synthetic_only=True,
            source=source,
            readings=readings,
            anchor=ANCHOR,
            model=MODEL,
            cases=echo.CASES,
            items=echo.INVENTORY,
            n=312,
            views=list(effects.VIEWS),
            orders=list(signals.PASSES),
            inputs=inputs,
            outputs={name: sha(body) for name, body in files.items()},
        )
    )
    return files


def _stored(folder, seal):
    return signals._stored(folder, seal, False, names=FILES)


def run(root, binary, pin, readings, *, verify=None):
    require(
        digest(pin) and digest(readings) and (verify is None or digest(verify)),
        "ft64c_pins",
    )
    node = stage.private(root, folder=True)
    folder = root / FOLDER
    if verify is None:
        require(not os.path.lexists(folder), "ft64c_new")
        stored = None
    else:
        stored = _stored(folder, verify)
    files = _files(root, binary, pin, readings, stored)
    seal = sha(files[INDEX])
    require(os.path.samestat(node, stage.private(root, folder=True)), "ft64c_root")
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(verify == seal and files == stored, "ft64c_replay")
    require(_stored(folder, seal) == files, "ft64c_integrity")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("readings")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        print(run(args.root, args.binary, args.pin, args.readings, verify=args.verify))
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        print("ft64c_invalid", file=sys.stderr)
        return 1
    except Exception:
        print("ft64c_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())
