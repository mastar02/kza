"""WT453. Replay the frozen synthetic verifier contrast with FT63 and PJ87.

The two CPU jobs must first be verified in their own VD54-I environments.
This step authenticates their exact envelopes, reopens every synthetic wave
and recomputes the comparison. It never queries production or a live model.
"""

import os
from pathlib import Path
import sys

import delivery_lost_run as ft
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import profile_stage as stage
import verifier_audio as audio
import verifier_wire as wire
import voice_design_bank as bank

SOURCE = "c751dca220a3cb45e94298d3878970696d2256421aa3c2361f14ef42530c360d"
VERIFIED = {
    "cohere": "099fa7aef3c6b018d0a39459ceaac9bb97c7779187c1acd0365f165226e61b31",
    "nano": "f70e89f68a46a1aa1d0a219d71cd412733ca27048f50e29abbd148a946c19f30",
}
N = 35
OUT = "wt453-replay"
INDEX = "index.json"
REPORT = "summary.json"
FILES = wire.RECEIPTS
FLAGS = dict(
    **audio.FLAGS,
    pilot=False,
    clock_replaced=False,
    new_tail_assumed=False,
    end_to_end_latency_measured=False,
    evidence_for_release=False,
)


def _origin():
    modules = (
        audio,
        audio.reader,
        audio.source,
        ft,
        ft.echo,
        ft.echo.receipts,
        wire,
        wire.effects,
        wire.effects.ft63,
        stage,
        exp,
    )
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    plan = exp.LAB / "VERIFIER_REPLAY.md"
    require(
        all(p.resolve() == p and p.parent == exp.LAB for p in files)
        and plan.resolve() == plan
        and exp.digest(plan) == audio.source.PLAN
        and tuple(VERIFIED) == audio.NAMES == wire.WITNESSES[1:]
        and wire.ORDERS == audio.source.ORDERS
        and wire.PRIMARY == audio.source.ENGINES
        and len(FILES) == len(set(FILES)) == 18
        and ft.echo.TEST == "echo63::synthetic_echo",
        "wt457_origin",
    )
    return dict(
        checkout=exp.source(),
        modules={p.name: exp.digest(p) for p in files},
        protocol=audio.source.PLAN,
    )


def _snapshot(root):
    return [
        bank._snapshot(root / d)
        for d in (audio.source.OUT, "wt453-cohere", "wt453-nano")
    ]


def _load(root):
    cases, slots, pcm, counts = audio.inventory(root, SOURCE)
    require(
        counts == dict(absent=90, primary=97, secondary=N)
        and len(cases) == len(slots) == len(pcm) == N
        and tuple(cases) == tuple(slots)
        and all(r["representable"] is True for r in slots.values()),
        "wt457_inventory",
    )
    usable, costs = {}, {}
    for name, pin in VERIFIED.items():
        readings, costs[name] = audio.load(root, SOURCE, name, pcm, pin)
        require(
            wire.effects._keys(readings, wire.ORDERS)
            and all(tuple(d) == tuple(pcm) for d in readings.values()),
            "wt457_readings",
        )
        usable[name] = readings
    return (cases, slots, usable), counts, costs


def _build(root, origin, target, cache):
    grid, counts, costs = _load(root)
    before = wire._stamp(*grid)
    if cache is None:
        binary, stamp = target

        def execute(body):
            return ft.echo.execute(root, binary, stamp, body)

        stored = None
    else:
        require(target is None, "wt457_mode")
        execute = None
        stored = {k: cache[k] for k in FILES}
    files, inputs, reports = wire.evaluate(*grid, execute, stored)
    require(
        tuple(files) == tuple(inputs) == FILES
        and tuple(reports) == wire.PRIMARY
        and all(identity.digest(v) for v in inputs.values())
        and all(type(r["n"]) is int and r["n"] == N for r in reports.values())
        and before == wire._stamp(*grid),
        "wt457_receipts",
    )
    native = ft._identity(81)
    context = dict(inventory=SOURCE, witnesses=VERIFIED, ordered_grid=before)
    order = list(FILES[:9]) + list(reversed(FILES[9:]))
    slots = {}
    for i, k in enumerate(order):
        raw = files[k]
        require(
            type(raw) is bytes and raw.endswith(b"\n") and raw.count(b"\n") == N,
            "wt457_rows",
        )
        out = sha(raw)
        bind = sha(encode([origin, native, context, i, k, inputs[k], out]))
        slots[k] = dict(n=N, body=inputs[k], receipt=out, binding=bind)
    files[REPORT] = encode(
        dict(
            schema="nexa-wt453-summary-v1",
            **FLAGS,
            inventory=counts,
            verifier_metrics=costs,
            comparisons=reports,
        )
    )
    files[INDEX] = encode(
        dict(
            schema="nexa-wt453-index-v1",
            **FLAGS,
            origin=origin,
            target=native,
            inputs=context,
            order=order,
            slots=slots,
            outputs={k: sha(v) for k, v in files.items()},
        )
    )
    require(
        all(
            type(raw) is bytes and 0 < len(raw) <= stage.LIMIT for raw in files.values()
        ),
        "wt457_sizes",
    )
    return files


def _stored(folder, pin):
    return ft.saved._stored(folder, pin, False, names=(*FILES, REPORT))


def run(root, *, wt=None, verify=None):
    require(
        (verify is None and isinstance(wt, Path))
        or (wt is None and identity.digest(verify)),
        "wt457_mode",
    )
    node = stage.private(root, folder=True)
    out = root / OUT
    if verify is None:
        require(not os.path.lexists(out), "wt457_new")
        target = ft._target(wt, 81)
        cache = None
    else:
        target = None
        prior = bank._snapshot(out)
        cache = _stored(out, verify)
    origin = _origin()
    before = _snapshot(root)
    files = _build(root, origin, target, cache)
    pin = sha(files[INDEX])
    require(
        origin == _origin()
        and before == _snapshot(root)
        and os.path.samestat(node, stage.private(root, folder=True)),
        "wt457_changed",
    )
    if verify is None:
        require(target == ft._target(wt, 81), "wt457_target")
        stage.store_new(root, out, files)
    else:
        require(
            verify == pin and cache == files and prior == bank._snapshot(out),
            "wt457_replay",
        )
    require(_stored(out, pin) == files, "wt457_store")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--wt", type=Path, action="append")
    modes.add_argument("--verify", action="append")
    old = os.umask(0o077)
    try:
        args = p.parse_args(argv)
        [wt] = args.wt or [None]
        [pin] = args.verify or [None]
        print(run(args.root, wt=wt, verify=pin))
        return 0
    except (Exception, KeyboardInterrupt):
        print("WT453 replay failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())
