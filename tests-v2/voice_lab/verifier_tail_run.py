"""WT456: capture a separate pair of full-wave FT68 command-tail probes.

Only WT307 synthetic requests already bound to an observed WT453 type-5
publication. No Brain, primary ASR, household socket or historical replay.
"""

import os
from pathlib import Path

import adapted_journey as native
import delivery_signal_runs as records
import delivery_tail_run as probe
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import verifier_audio as audio

INPUT = "c751dca220a3cb45e94298d3878970696d2256421aa3c2361f14ef42530c360d"
PLAN = "02925d3340aafc89f15116ea059968547de2c7847ba67a2eaec0131b0d1581b3"
OUT = "wt456-probe"
ORDERS = ("forward", "reverse")
NAMES = tuple(f"{s}.jsonl" for s in ORDERS)
INDEX = "index.json"
FLAGS = dict(**audio.FLAGS, pilot=False, previous_tail_replaced=False)


def _panel(root):
    cases, slots, pcm, counts = audio.inventory(root, INPUT)
    require(
        len(cases) == len(pcm) == len(slots) == 35
        and counts == dict(absent=90, primary=97, secondary=35)
        and all(p["representable"] is True for p in slots.values()),
        "wt456_inventory",
    )
    baseline = {k: p["readings"]["base"]["forward"] for k, p in slots.items()}
    for k, row in baseline.items():
        require(row["condition"]["initial"] == cases[k]["initial"], "wt456_initial")
    keys = list(slots)
    return (
        cases,
        slots,
        {
            o: probe._batch(baseline, keys if o == "forward" else keys[::-1])
            for o in ORDERS
        },
    )


def _origin():
    plan = exp.LAB / "VERIFIER_TAIL.md"
    modules = (audio, audio.source, probe, probe.acquisition, native)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    require(
        plan == plan.resolve()
        and exp.digest(plan) == PLAN
        and exp.digest(exp.LAB / "VERIFIER_REPLAY.md") == audio.source.PLAN
        and all(p == p.resolve() and p.parent == exp.LAB for p in paths)
        and probe.TEST == "journey::live_synthetic_tails",
        "wt456_plan",
    )
    return dict(checkout=exp.source(), modules={p.name: exp.digest(p) for p in paths})


def _target(wt, binary):
    stamp = probe._stamp(binary)
    target, plan = native._target(wt, binary)
    require(
        plan == native.PJ81_PLAN
        and target["sha256"] == native.PJ81_BINARY
        and target["git"] == native.PJ81
        and probe._stamp(binary) == stamp,
        "wt456_native",
    )
    return stamp, dict(target, test=probe.TEST)


def _parse(raw, body):
    rows = probe._read(raw, 35)
    require(encode([r["case"] for r in rows]) == body, "wt456_order")
    return rows


def _stored(folder, pin):
    return records._stored(folder, pin, False, names=NAMES)


def acquire(root, wt, binary):
    node = stage.private(root, folder=True)
    out = root / OUT
    require(not os.path.lexists(out), "wt456_exists")
    origin = _origin()
    stamp, target = _target(wt, binary)
    cases, positions, bodies = _panel(root)
    files, times = {}, {}
    for order, name in zip(ORDERS, NAMES, strict=True):
        body = bodies[order]
        raw, meta = probe._capture(root, binary, stamp, body, len(cases))
        _parse(raw, body)
        times[order] = meta
        files[name] = raw
    require(
        (stamp, target) == _target(wt, binary)
        and (cases, positions, bodies) == _panel(root)
        and origin == _origin()
        and os.path.samestat(node, stage.private(root, folder=True)),
        "wt456_changed",
    )
    files[INDEX] = encode(
        dict(
            schema="nexa-synthetic-wt456-capture-v1",
            **FLAGS,
            source=origin,
            target=target,
            plan=PLAN,
            inventory=INPUT,
            n=len(positions),
            order=list(ORDERS),
            inputs={k: sha(body) for k, body in bodies.items()},
            times=times,
            outputs={k: sha(body) for k, body in files.items()},
        )
    )
    pin = sha(files[INDEX])
    stage.store_new(root, out, files)
    require(files == _stored(out, pin), "wt456_store")
    return pin
