"""FT68. Probe the real audio service on complete, pinned laboratory waves.

Conditional on a historical delivery. A repeat is neither a substitute for
a missing tail RPC nor permission to use that delivery for another action.
No recognition client, household fixture or private recording is opened.
"""

import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import delivery_echo_run as echo
import delivery_signal_runs as records
import delivery_tail_observation as observations
import delivery_tail_probe as scoring
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_inputs as acquisition
import journey_run as journey
import profile_stage as stage
from transfer_router import _stamp

TEST = "journey::live_synthetic_tails"
OBSERVED = "f78b8a473fdf648c346dcacb6fb84de875a3c9f204416f95ee42f18c51287a85"
PILOT = (0, 1, 7, 8, 37, 55, 192, 195, 196, 208, 210, 223, 224, 225, 226, 306)
ORDERS = ("pilot", "forward", "reverse")
BATCH = 52
INDEX = "index.json"
REPORT = "totals.json"
PROOFS = "per_case.json"


def _target(binary, pin):
    require(
        identity.digest(pin)
        and isinstance(binary, Path)
        and binary.is_absolute()
        and binary.is_relative_to(exp.ROOT)
        and exp.ROOT.resolve() == exp.ROOT
        and identity.RELEASE.fullmatch(binary.relative_to(exp.ROOT).as_posix()),
        "ft68_target",
    )
    stamp = _stamp(binary)
    source = journey.source()
    identity.source(source)
    require(exp.digest(binary) == pin and _stamp(binary) == stamp, "ft68_release")
    native = dict(
        git=source["git"],
        sha256=pin,
        path=binary.relative_to(exp.ROOT).as_posix(),
        test=TEST,
    )
    identity.binary(native, TEST)
    files = [
        Path(m.__file__).resolve()
        for m in (echo, records, observations, scoring, sys.modules[__name__])
    ]
    require(all(p.is_file() and p.parent == exp.LAB for p in files), "ft68_files")
    return stamp, dict(
        binary=native, source=source, code={p.name: exp.digest(p) for p in files}
    )


def _panel(root):
    data = echo._load(root)
    obs = observations.load(root)
    require(
        sha(
            encode(
                dict(rows=[r._asdict() for r in obs], report=observations.report(obs))
            )
        )
        == OBSERVED,
        "ft68_historical",
    )
    return *data, obs


def _select(panel, order):
    cases, _, _, items, obs = panel
    keys = echo.selected(cases, items, False)
    require(
        type(order) is str
        and order in ORDERS
        and len(keys) == 312
        and len(obs) == len(cases) == 1204,
        "ft68_order",
    )
    historical = {k: obs[i] for i, k in enumerate(cases)}
    if order == "pilot":
        keys = [keys[i] for i in PILOT]
        require(
            all(cases[k]["split"] != "holdout" for k in keys)
            and [historical[k].estimate for k in keys]
            == ["quiet"] * 6 + ["continued"] * 9 + ["unknown"]
            and sum(
                cases[k]["cohort"] == "reference" and cases[k]["goal"] == "f02"
                for k in keys
            )
            == 4,
            "ft68_pilot",
        )
    return keys[::-1] if order == "reverse" else keys


def _groups(keys):
    require(len(keys) in (16, 312) and len(set(keys)) == len(keys), "ft68_series")
    return [keys[i : i + BATCH] for i in range(0, len(keys), BATCH)]


def _batch(baseline, keys):
    rows = []
    for k in keys:
        p = baseline[k]["condition"]
        require(
            p
            == dict(
                id=k, scene="solo", model="silent", fault="none", initial=p["initial"]
            ),
            "ft68_schedule",
        )
        rows.append(p)
    return encode(rows)


def _schedule(panel, order):
    cases, _, baseline, _, _ = panel
    keys = _select(panel, order)
    groups = _groups(keys)
    batches = {
        f"block{n}.jsonl": (ks, _batch(baseline, ks)) for n, ks in enumerate(groups)
    }
    return (
        keys,
        batches,
        dict(
            schema="ft68-tail-probes-v1",
            synthetic_only=True,
            pilot=order == "pilot",
            order=order,
            n=len(keys),
            group_size=BATCH,
            observations=OBSERVED,
            cases=echo.CASES,
            deliveries=echo.INVENTORY,
            schedule={n: sha(body) for n, (_, body) in batches.items()},
            audio_ms=sum(cases[k]["samples"] for k in keys) // 16,
        ),
    )


def _read(raw, count):
    require(
        type(raw) is bytes
        and 0 < len(raw) <= stage.LIMIT
        and raw.endswith(b"\n")
        and b"\r" not in raw,
        "ft68_records",
    )
    lines = raw[:-1].split(b"\n")
    require(
        len(lines) == count and all(0 < len(x) <= 256 * 1024 for x in lines),
        "ft68_rows",
    )
    return [stage.record(x, "ft68_json") for x in lines]


def _child(binary, env, runtime, n):
    start = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.perf_counter_ns()
    proc = subprocess.run(
        [str(binary), "--ignored", "--exact", TEST, "--test-threads=1", "--quiet"],
        cwd=runtime,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=120 + 60 * n,
        check=False,
        start_new_session=True,
        umask=0o077,
    )
    elapsed = time.perf_counter_ns() - t
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    summaries = [
        line for line in proc.stdout.splitlines() if line.startswith(b"test result:")
    ]
    require(
        proc.returncode == 0
        and proc.stderr == b""
        and 0 < len(proc.stdout) <= 65536
        and len(summaries) == 1
        and journey.DONE.fullmatch(summaries[0]),
        "ft68_process",
    )
    return dict(
        wall_ns=elapsed,
        clock=journey.CLOCK,
        cpu_user_s=end.ru_utime - start.ru_utime,
        cpu_sys_s=end.ru_stime - start.ru_stime,
        # RUSAGE_CHILDREN retains the largest child so far in this process.
        child_peak_rss_kib=(end.ru_maxrss + 1023) // 1024
        if sys.platform == "darwin"
        else end.ru_maxrss,
        stdout_sha256=sha(proc.stdout),
    )


def _capture(root, binary, stamp, body, n):
    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        runtime = Path(tmp).resolve()
        node = stage.private(runtime, folder=True)
        source = runtime / "input.json"
        result = runtime / "receipts.jsonl"
        stage.publish(source, body)
        before = exp.stamps({"input": source})
        require(_stamp(binary) == stamp and stage.locked(source) == body, "ft68_before")
        meta = _child(
            binary, acquisition.environment(root, runtime, sha(body)), runtime, n
        )
        raw = stage.locked(result)
        require(
            _stamp(binary) == stamp
            and stage.locked(source) == body
            and exp.stamps({"input": source}) == before
            and os.path.samestat(node, stage.private(runtime, folder=True))
            and set(runtime.iterdir()) == {source, result},
            "ft68_after",
        )
        return raw, meta


def _parts(batches):
    return (*batches, "timings.json", PROOFS, REPORT)


def _measure(root, binary, stamp, panel, keys, batches, cached):
    output, metrics, rows = {}, {}, []
    timing = None
    if cached is not None:
        timing = stage.record(cached["timings.json"], "ft68_timing")
        require(
            type(timing) is dict and timing.keys() == batches.keys(), "ft68_columns"
        )
    for name, (ids, body) in batches.items():
        if cached is None:
            raw, meta = _capture(root, binary, stamp, body, len(ids))
        else:
            raw, meta = cached[name], timing[name]
        identity.native(meta, journey.CLOCK)
        parsed = _read(raw, len(ids))
        require(
            [v["case"]["id"] for v in parsed] == ids
            and encode([v["case"] for v in parsed]) == body,
            "ft68_join",
        )
        rows.extend(parsed)
        metrics[name] = meta
        output[name] = raw
    verified = scoring.verify(*panel, keys, rows)
    require(list(verified) == keys, "ft68_coverage")
    output["timings.json"] = encode(metrics)
    output[PROOFS] = encode(list(verified.items()))
    output[REPORT] = encode(scoring.report(panel[0], keys, verified))
    require(all(0 < len(v) <= stage.LIMIT for v in output.values()), "ft68_bound")
    return output


def _plan(root, binary, pin, order):
    node = stage.private(root, folder=True)
    stamp, source = _target(binary, pin)
    assets = acquisition.native_assets(root)
    panel = _panel(root)
    keys, batches, header = _schedule(panel, order)
    return node, stamp, dict(header, assets=assets, **source), panel, keys, batches


def _check(root, binary, pin, node, stamp, plan):
    current, source = _target(binary, pin)
    require(
        os.path.samestat(node, stage.private(root, folder=True))
        and stamp == current
        and encode(source) == encode({k: plan[k] for k in source})
        and acquisition.native_assets(root) == plan["assets"],
        "ft68_drift",
    )


def _folder(root, order):
    require(type(order) is str and order in ORDERS, "ft68_order")
    return root / ("ft68-tail1-" + order)


def run(root, binary, pin, order, *, preflight=False, verify=None):
    require(
        type(preflight) is bool
        and (verify is None or (not preflight and identity.digest(verify))),
        "ft68_mode",
    )
    folder = _folder(root, order)
    if not preflight and verify is None:
        require(not os.path.lexists(folder), "ft68_new")
    node, stamp, plan, panel, keys, batches = _plan(root, binary, pin, order)
    _check(root, binary, pin, node, stamp, plan)
    if preflight:
        return sha(encode(plan))
    pilot = plan["pilot"]
    names = _parts(batches)
    cached = None
    if verify is not None:
        cached = records._stored(folder, verify, pilot, names=names)
        prior = stage.record(cached[INDEX], "ft68_index")
        prior.pop("outputs")
        require(encode(prior) == encode(plan), "ft68_plan")
    files = _measure(root, binary, stamp, panel, keys, batches, cached)
    _check(root, binary, pin, node, stamp, plan)
    # Every tag is authenticated by echo._load, the observation pin and the
    # original bank. Re-read all inputs after the last paced block too.
    require(_schedule(_panel(root), order)[:2] == (keys, batches), "ft68_input_drift")
    _check(root, binary, pin, node, stamp, plan)
    files[INDEX] = encode(
        dict(plan, outputs={name: sha(data) for name, data in files.items()})
    )
    seal = sha(files[INDEX])
    if cached is None:
        stage.store_new(root, folder, files)
    else:
        require(verify == seal and files == cached, "ft68_verify")
    require(records._stored(folder, seal, pilot, names=names) == files, "ft68_stored")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("order", choices=ORDERS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(
            run(
                args.root,
                args.binary,
                args.pin,
                args.order,
                preflight=args.preflight,
                verify=args.verify,
            )
        )
        return 0
    except KeyboardInterrupt:
        return 130
    except subprocess.TimeoutExpired:
        print("ft68_timeout", file=sys.stderr)
    except exp.Invalid:
        print("ft68_invalid", file=sys.stderr)
    except Exception:
        print("ft68_failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
