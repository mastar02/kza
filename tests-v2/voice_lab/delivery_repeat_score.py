"""FT109-C. Compare two sealed, isolated BA1 simulations with frozen readings.

python -BsuP -m delivery_repeat_score ROOT --ft63 INDEX_SHA \
    --left REVISION BINARY_SHA INDEX_SHA --right REVISION BINARY_SHA INDEX_SHA \
    [--verify SUMMARY_SHA]

left_only and right_only are paired losses and gains for success. For hazards,
right_only counts new risks. Each model and direction has a separate denominator.
Groups overlap. different_wire counts byte differences, different compares
verified FT63-J counters, and different_bits compares the FT63-M projection.
An exact mock plan can be idempotent. Only success also requires coverage,
a usable first reading, a complete response and no leading cut or FT63-M risk.

The supplied hashes bind the index bytes and the producer identities declared
there. This offline check assumes a trusted Python environment and imports.
File hashes check on-disk consistency. The comparison rebuilds inputs and scores
from the saved receipts without opening either binary. It cannot establish
which code ran, live capture, playback or physical effects.
"""

import os
from pathlib import Path
import sys

import delivery_echo_run as echo
import delivery_echo_tables as tables
import delivery_repeat as repeat
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_identity import digest, revision
import profile_stage as stage
from voice_design_bank import _snapshot

# Published FT63 anchor used by delivery_signal_trials, without its model imports.
FT63 = "e2cee8446b20b62356d5bff0095527e818396b90e94abb00990c273e063d792a"
SUMMARY = "summary.json"
# Bind the exact campaign and scoring contracts independently of the binary pins.
_DRIVER = {
    "delivery_repeat": "9f00042ca34c263703431928f38315777e198eeebfa4bf1144379820e2b6571d",
    "delivery_echo": "1b75df11af1fd2aeebf759ab67d65d3ff6281d8f601160e24e2e8417a1a49777",
    "delivery_echo_run": "eee6d78146bb55e65c30da199a62444e8449552a1b37c779343985d2e7d89b54",
    "delivery_echo_tables": "68bbefeab4e791e539d212a6a67c536dabe10a4bda71717e12b739c37e333461",
    "delivery_echo_receipts": "ec117be02fab21f2e66346c763b5d74d3e429116d94bf226c2cda91171b88a1c",
}


def _source():
    for module in (repeat, echo.inputs, echo, tables, echo.receipts):
        path = exp.LAB / (module.__name__ + ".py")
        require(
            Path(module.__file__).resolve() == path
            and exp.digest(path) == _DRIVER[module.__name__],
            "ft109c_driver",
        )
    source = echo.inputs.offline._source()
    require(revision(source["reader"]["git"]), "ft109c_revision")
    return dict(
        git=source["reader"]["git"],
        reader=sha(encode(source)),
        driver=_DRIVER.copy(),
        scorer=exp.digest(Path(__file__)),
    )


def _schedule(data):
    cases, _, baseline, items = data
    original, ids = tables._inventory(*data)
    require(ids == echo.selected(cases, items, False), "ft109c_selection")
    batches = {}
    for model, order, name in echo.series(False):
        sequence = ids if order == "forward" else ids[::-1]
        batches[name] = {
            k: echo.payload(cases[k], baseline[k], items[k], model) for k in sequence
        }
    return original, ids, batches


def _rebuild(files, seal, expected, data, schedule):
    """Check the whole producer envelope, then bind every row in wire order."""
    cases, _, _, items = data
    original, ids, batches = schedule
    idx = stage.record(files[echo.INDEX], "ft109c_index")
    # Only the published FT63 index supplies its own source identity.
    if expected is None:
        require(seal == FT63 and digest(seal), "ft109c_anchor")
        identity = idx.get("source") if type(idx) is dict else None
        require(
            type(identity) is dict
            and revision(identity.get("git"))
            and digest(identity.get("binary")),
            "ft109c_anchor",
        )
        expected = dict(git=identity["git"], binary=identity["binary"], test=echo.TEST)
    require(repeat._manifest(files, expected) == seal, "ft109c_index")
    require(
        idx["order"] == sha(encode(ids))
        and idx["inputs"]
        == {
            name: sha(echo._batch(list(batch.values())))
            for name, batch in batches.items()
        },
        "ft109c_schedule",
    )
    passes, wire = {}, {}
    for model, order, name in echo.series(False):
        payloads = batches[name]
        raw = files[name]
        results = echo.evaluate(raw, cases, payloads)
        passes.setdefault(model, {})[order] = {k: results[k] for k in ids}
        wire[model, order] = {
            k: sha(line)
            for k, line in zip(payloads, raw[:-1].split(b"\n"), strict=True)
        }
    report = tables.report(*data, passes)
    require(encode(report) == files[echo.TABLE], "ft109c_table")
    projected = {
        (model, order): {
            k: tables._projection(cases[k], items[k], original[k], row)
            for k, row in passes[model][order].items()
        }
        for model, order, _ in echo.series(False)
    }
    return dict(
        source=dict(expected, index=seal),
        wire=wire,
        rows=passes,
        bits=projected,
        discordance={m: report["models"][m]["discordance"] for m in echo.MODELS},
    )


def _pair(cases, ledger, anchor, left, right, model, order):
    key = model, order
    a, b = (p["rows"][model][order] for p in (left, right))
    x, y = (p["bits"][key] for p in (left, right))

    def cell(scheduled):
        ids = [k for k in scheduled if k in a]
        full = [k for k in ids if ledger[k]["complete"]]
        return dict(
            n=len(scheduled),
            delivered=len(ids),
            absent=len(scheduled) - len(ids),
            coverage=len(full),
            partial=len(ids) - len(full),
            covered_hit={
                "left": sum(a[k]["hit"] for k in full),
                "right": sum(b[k]["hit"] for k in full),
                "both": sum(a[k]["hit"] and b[k]["hit"] for k in full),
            },
            leading_cut=sum(ledger[k]["leading_cut"] for k in ids),
            different_wire=sum(
                left["wire"][key][k] != right["wire"][key][k] for k in ids
            ),
            different=sum(a[k] != b[k] for k in ids),
            different_bits=sum(x[k] != y[k] for k in ids),
            left_vs_ft63=sum(anchor["bits"][key][k] != x[k] for k in ids),
            right_vs_ft63=sum(anchor["bits"][key][k] != y[k] for k in ids),
            bits=tables._contrast(ids, x, y, "left", "right"),
            fields={
                f: dict(
                    left=sum(a[k][f] for k in ids),
                    right=sum(b[k][f] for k in ids),
                    changed=sum(a[k][f] != b[k][f] for k in ids),
                )
                for f in (
                    "hit",
                    "complete",
                    "failed",
                    "llm_calls",
                    "posts",
                    "receipts",
                    "control_reply",
                    "control_effect",
                    "wrong_route",
                    "contradiction",
                )
            },
        )

    return tables._groups(cases, ledger, cell)


def _report(data, panels, source):
    cases, ledger, *_ = data
    models = {}
    for model in echo.MODELS:
        models[model] = {
            order: _pair(
                cases,
                ledger,
                panels["ft63"],
                panels["left"],
                panels["right"],
                model,
                order,
            )
            for order in echo.ORDERS
        }
        models[model]["discordance"] = {
            side: panels[side]["discordance"][model] for side in ("left", "right")
        }
    return dict(
        schema="nexa-synthetic-ft109c-v1",
        synthetic_only=True,
        frozen_readings=True,
        physical_actions_measured=False,
        source=source,
        inventory=dict(
            cases=echo.CASES,
            deliveries=echo.INVENTORY,
            ledger=echo.inputs.replay.LEDGER,
            baseline=echo.inputs.offline.BASELINE,
            original=echo.inputs.replay.ORIGINAL,
        ),
        inputs={side: panel["source"] for side, panel in panels.items()},
        models=models,
    )


def _summary(out, pin):
    stamp = _snapshot(out)
    require(stamp[1].keys() == {SUMMARY}, "ft109c_files")
    raw = stage.locked(out / SUMMARY, pin)
    require(_snapshot(out) == stamp, "ft109c_output")
    return raw, stamp


def _arm(values):
    require(
        type(values) in (list, tuple)
        and len(values) == 3
        and revision(values[0])
        and all(digest(pin) for pin in values[1:]),
        "ft109c_arm",
    )
    rev, binary, seal = values
    return seal, dict(git=rev, binary=binary, test=echo.TEST)


def run(root, ft63, left, right, verify=None):
    """Recompute paired results; --verify never writes or replaces a file."""
    with echo.inputs.run._evidence():
        require(digest(ft63) and ft63 == FT63, "ft109c_anchor")
        require(verify is None or digest(verify), "ft109c_pin")
        arms = dict(left=_arm(left), right=_arm(right))
        require(
            left[0] != right[0] and len({ft63, left[2], right[2]}) == 3, "ft109c_repeat"
        )
        source = _source()
        stamp = stage.private(root, folder=True)
        out = root / f"ft109-score-{left[0]}-{right[0]}"
        if verify is None:
            require(not os.path.lexists(out), "ft109c_new")
        else:
            stored = _summary(out, verify)
        paths = dict(ft63=root / "ft63-echo1")
        paths.update(
            {side: repeat.folder(root, src["git"]) for side, (_, src) in arms.items()}
        )
        bindings = dict(ft63=(ft63, None), **arms)
        before = {s: echo._saved(p, False, bindings[s][0]) for s, p in paths.items()}
        bound = {
            (side, name): path / name
            for side, path in paths.items()
            for name in ("", *before[side])
        }
        snapshots = exp.stamps(bound)
        data = echo._load(root)
        schedule = _schedule(data)
        panels = {
            s: _rebuild(files, *bindings[s], data, schedule)
            for s, files in before.items()
        }
        raw = encode(_report(data, panels, source))
        require(len(raw) < stage.LIMIT, "ft109c_size")
        # _load recomputes all four FT63 digests on each read, including
        # the ordered deliveries and the original, unpublished positions.
        after = echo._load(root)
        for s, path in paths.items():
            echo._saved(path, False, bindings[s][0], before[s])
        require(exp.stamps(bound) == snapshots, "ft109c_changed")
        seal = sha(raw)
        if verify is not None:
            require(verify == seal and stored[0] == raw, "ft109c_recheck")
            require(_summary(out, seal) == stored, "ft109c_output")
        require(
            echo.selected(after[0], after[3], False) == schedule[1]
            and source == _source()
            and os.path.samestat(stamp, stage.private(root, folder=True)),
            "ft109c_drift",
        )
        if verify is None:
            stage.store_new(root, out, {SUMMARY: raw})
            require(_summary(out, seal)[0] == raw, "ft109c_output")
        return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ft63", required=True, action="append")
    for side in ("left", "right"):
        parser.add_argument(
            "--" + side,
            required=True,
            action="append",
            nargs=3,
            metavar=("REVISION", "BINARY_SHA", "INDEX_SHA"),
        )
    parser.add_argument("--verify", action="append")
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        params = vars(args)
        for key, value in params.items():
            if key != "root" and value is not None:
                require(len(value) == 1, "ft109c_duplicate")
                params[key] = value[0]
        print(run(**params))
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        return 1
    except Exception:
        print("ft109c_error", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
