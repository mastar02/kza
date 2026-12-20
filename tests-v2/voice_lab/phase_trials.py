"""FT78-T. Compare fixed FJ2 deliveries under four FT69 COMMAND readings.

No sound, model server or physical controller is required. Bind the input
batches of all three shared views in both orders to the FT64 control before
running any synthetic simulation. The target is the final patched test binary,
so the FT64 *outputs* are not used as a correctness oracle.
"""

import logging
import os
from pathlib import Path
import sys

import delivery_echo_run as echo
import delivery_signal_runs as signals
import delivery_signal_trials as control
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_identity import digest
import phase_effects as effects
import phase_readings as readings
import profile_stage as stage

ANCHOR = "aa751265cb2b9e42e03b0a7405c1c35dd8ed34f2d86f09f79e5e48ceb1e42d77"
TARGET = "4ecfa53f069107e0b304078836b4f9c63b28efb3d432ea6543af7b50d08f2005"
INDEX = signals.INDEX
TABLE = "effects.json"
FOLDER = "ft78-effects1"
MODEL = "silent"
SHARED = ("original", "native", "left160")


def _series():
    for order in effects.ORDERS:
        for view in effects.VIEWS:
            yield order, view, f"{order}-{view}.jsonl"


FILES = (TABLE, *(filename for _, _, filename in _series()))


def _anchor(root):
    archive = control._stored(root / control.FOLDER, ANCHOR)
    doc = stage.record(archive[INDEX], "ft78t_control")
    return {name: doc["inputs"][name] for _, view, name in _series() if view in SHARED}


def _prepare(grid, anchors):
    cases, _, baseline, items, passes = grid
    keys = effects._inventory(*grid[:4])[0]
    require(
        keys == echo.selected(cases, items, False)
        and len(keys) == 312
        and tuple(passes) == effects.ORDERS
        and all(list(rows) == keys for rows in passes.values()),
        "ft78t_order",
    )
    batches, inputs = {}, {}
    for order, view, filename in _series():
        sequence = keys if order == "forward" else keys[::-1]
        payloads = {}
        for key in sequence:
            item = items[key]
            if view != "original":
                item = dict(item, reads=[passes[order][key][view]])
            payloads[key] = echo.payload(cases[key], baseline[key], item, MODEL)
        batch = echo._batch(list(payloads.values()))
        inputs[filename] = sha(batch)
        batches[filename] = payloads, batch
    require(
        anchors == {name: inputs[name] for _, view, name in _series() if view in SHARED}
        and all(
            inputs[f"{o}-native.jsonl"] == inputs[f"{o}-original.jsonl"]
            for o in effects.ORDERS
        ),
        "ft78t_anchor",
    )
    return keys, batches, inputs


def _trials(root, binary, stamp, grid, anchors, stored):
    keys, batches, inputs = _prepare(grid, anchors)
    files, results = {}, {}
    for order, view, filename in _series():
        payloads, batch = batches[filename]
        raw = (
            echo.execute(root, binary, stamp, batch)
            if stored is None
            else stored[filename]
        )
        scored = echo.evaluate(raw, grid[0], payloads)
        if view == "native":
            require(raw == files[f"{order}-original.jsonl"], "ft78t_repeat")
        files[filename] = raw
        results.setdefault(order, {})[view] = {k: scored[k] for k in keys}
    table = effects.report(*grid, results)
    files[TABLE] = encode(table)
    require(
        set(files) == set(FILES)
        and all(0 < len(body) <= stage.LIMIT for body in files.values()),
        "ft78t_size",
    )
    return files, inputs


def _files(root, binary, pin, stored):
    source, stamp = echo._target(binary, pin)
    anchors = _anchor(root)
    grid = readings.load(root)
    files, inputs = _trials(root, binary, stamp, grid, anchors, stored)
    again = readings.load(root)
    require(
        echo._target(binary, pin) == (source, stamp)
        and anchors == _anchor(root)
        and all(
            encode(list(a.items())) == encode(list(b.items()))
            for a, b in zip(grid, again, strict=True)
        ),
        "ft78t_drift",
    )
    files[INDEX] = encode(
        dict(
            schema="ft78-effects-v1",
            pilot=False,
            synthetic_only=True,
            source=source,
            readings=readings.TURBO,
            anchor=ANCHOR,
            model=MODEL,
            cases=echo.CASES,
            items=echo.INVENTORY,
            n=312,
            views=list(effects.VIEWS),
            orders=list(effects.ORDERS),
            inputs=inputs,
            outputs={name: sha(body) for name, body in files.items()},
        )
    )
    return files


def _stored(folder, seal):
    return signals._stored(folder, seal, False, names=FILES)


def run(root, binary, pin, *, verify=None):
    require(
        digest(pin) and pin == TARGET and (verify is None or digest(verify)),
        "ft78t_pins",
    )
    node = stage.private(root, folder=True)
    folder = root / FOLDER
    if verify is None:
        require(not os.path.lexists(folder), "ft78t_new")
        stored = None
    else:
        stored = _stored(folder, verify)
    files = _files(root, binary, pin, stored)
    seal = sha(files[INDEX])
    require(os.path.samestat(node, stage.private(root, folder=True)), "ft78t_root")
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(verify == seal and files == stored, "ft78t_replay")
    require(_stored(folder, seal) == files, "ft78t_integrity")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        print(run(args.root, args.binary, args.pin, verify=args.verify))
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        print("ft78t_invalid", file=sys.stderr)
        return 1
    except Exception:
        print("ft78t_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())
