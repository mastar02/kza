"""WT456. Reopen the two complete-wave probes without executing a binary.

Use only with the independently sealed WT456 acquisition. A repeated RPC
can never replace an unobserved historical tail or authorize an action.
"""

import os
from pathlib import Path
import sys

import delivery_lost_run as ft
import experiment as exp
from experiment import require
import hybrid_run
from hybrid_run import encode, sha
import journey_identity as identity
import journey_run
import profile_stage as stage
import verifier_tail as score
import verifier_tail_run as acq
import voice_design_bank as bank

CAPTURE = "4e3057cab0efe9abacf27e1129f02b513e45bfbb"
N = 35
OUT = "wt456-results"
INDEX = "index.json"
REPORT = "totals.json"
ROWS = "rows.json"
FILES = (ROWS, REPORT)


def _target():
    return dict(
        git=acq.native.PJ81,
        sha256=acq.native.PJ81_BINARY,
        path=ft.BINARY,
        test=acq.probe.TEST,
    )


def _driver():
    modules = (
        acq,
        score,
        score.probe,
        acq.records,
        identity,
        stage,
        hybrid_run,
        bank,
        ft,
    )
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]
    require(
        all(p == p.resolve() and p.parent == exp.LAB for p in paths)
        and acq.ORDERS == score.wire.ORDERS == ("forward", "reverse")
        and acq.NAMES == ("forward.jsonl", "reverse.jsonl")
        and acq.INDEX == INDEX
        and acq.probe.TEST == "journey::live_synthetic_tails",
        "wt456_source",
    )
    # The capture commit predates the observational scorer. Recompute its
    # entire source projection. Only the checkout field differs.
    origin = acq._origin()
    checkout = origin["checkout"]
    require(
        identity.revision(checkout["git"]) and checkout["dirty"] is False,
        "wt456_checkout",
    )
    capture = dict(origin, checkout=dict(checkout, git=CAPTURE))
    return capture, dict(origin=origin, modules={p.name: exp.digest(p) for p in paths})


def _open(root, pin, capture):
    raw = acq._stored(root / acq.OUT, pin)
    manifest = stage.record(raw[INDEX], "wt456_manifest")
    times = manifest.get("times")
    require(type(times) is dict and times.keys() == set(acq.ORDERS), "wt456_times")
    for order in acq.ORDERS:
        identity.native(times[order], journey_run.CLOCK)
    cases, slots, bodies = acq._panel(root)
    require(
        tuple(cases) == tuple(slots)
        and len(cases) == N
        and tuple(bodies) == acq.ORDERS,
        "wt456_cases",
    )
    header = dict(
        schema="nexa-synthetic-wt456-capture-v1",
        **acq.FLAGS,
        source=capture,
        target=_target(),
        plan=acq.PLAN,
        inventory=acq.INPUT,
        n=N,
        order=list(acq.ORDERS),
        inputs={k: sha(v) for k, v in bodies.items()},
        times=times,
        outputs={k: sha(raw[k]) for k in acq.NAMES},
    )
    require(encode(header) == raw[INDEX], "wt456_manifest")
    observed = {}
    for order, name in zip(acq.ORDERS, acq.NAMES, strict=True):
        observed[order] = acq._parse(raw[name], bodies[order])
    rows, totals = score.verify(cases, slots, observed)
    for order, batch in observed.items():
        require(
            sum(r["elapsed_us"] for r in batch) * 1000 <= times[order]["wall_ns"],
            "wt456_duration",
        )
    require(
        tuple(rows) == tuple(cases) and totals["groups"]["all"]["n"] == N,
        "wt456_population",
    )
    return rows, totals, times


def _stored(folder, pin):
    return acq.records._stored(folder, pin, False, names=FILES)


def _snapshot(root):
    return tuple(bank._snapshot(root / d) for d in (acq.audio.source.OUT, acq.OUT))


def run(root, pin, verify=None):
    require(
        identity.digest(pin) and (verify is None or identity.digest(verify)),
        "wt456_pin",
    )
    base = stage.private(root, folder=True)
    out = root / OUT
    if verify is None:
        require(not os.path.lexists(out), "wt456_taken")
    else:
        prior = bank._snapshot(out)
        cache = _stored(out, verify)
    before = _snapshot(root)
    capture, driver = _driver()
    # The native files live outside both receipt snapshots. Check their
    # contents against the same inventory before and after scoring.
    acquisition = acq.probe.acquisition
    assets = acquisition.ASSETS
    require(
        identity.digest(assets) and acquisition.native_assets(root) == assets,
        "wt456_changed",
    )
    with journey_run._evidence():
        rows, totals, times = _open(root, pin, capture)
    files = {ROWS: encode(list(rows.items())), REPORT: encode(totals)}
    files[INDEX] = encode(
        dict(
            schema="nexa-synthetic-wt456-results-v1",
            **acq.FLAGS,
            driver=driver,
            capture=pin,
            inventory=acq.INPUT,
            native_assets_verified_after_capture=assets,
            plan=acq.PLAN,
            n=N,
            times=times,
            functional_success_measured=False,
            outputs={k: sha(v) for k, v in files.items()},
        )
    )
    require(
        all(0 < len(v) <= stage.LIMIT for v in files.values())
        and assets == acquisition.native_assets(root) == acquisition.ASSETS
        and _snapshot(root) == before
        and (capture, driver) == _driver()
        and os.path.samestat(base, stage.private(root, folder=True)),
        "wt456_changed",
    )
    seal = sha(files[INDEX])
    if verify is None:
        stage.store_new(root, out, files)
    else:
        require(
            cache == files and verify == seal and prior == bank._snapshot(out),
            "wt456_result",
        )
    require(files == _stored(out, seal), "wt456_not_saved")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--verify", action="append")
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        [check] = args.verify or [None]
        print(run(args.root, args.pin, check))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("WT456 verification failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())
