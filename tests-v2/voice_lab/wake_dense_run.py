"""WN3. Private CPU transfer to the known synthetic BA15 bank. No dispatch."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_dense_fit as fit
import wake_sequence_report as score
import wake_sequence_run as wn2

model = fit.model
base = model.base
mel = base.mel
OUTPUTS = ("wn3-ba15-1.json", "wn3-ba15-2.json")
TOLERANCE = 1e-5
CLOCKS = ("prefix_ms", "stream_prefix_ms")
RSS = "process_peak_rss_kib"


def source():
    files = wn2.source()["files"]
    return dict(
        fit=fit.source(), files=files | {"wake_dense_run": exp.digest(Path(__file__))}
    )


def _masses(pair):
    """Adapt the two dense states to the three-column scorer, never to CTC."""
    require(
        type(pair) is tuple
        and len(pair) == 2
        and all(type(p) is float and 0 <= p <= 1 for p in pair)
        and sum(pair) <= 1 + 2**-23,
        "wn3_states",
    )
    on, off = pair
    # The two float32 softmax outputs may exceed unity by a rounding unit.
    # Preserve the winner exactly. Parity and the digest use the original pair.
    if on + off > 1:
        if on > off:
            off = 1 - on
        else:
            on = 1 - off
    return on, off, 1 - (on + off)


class Meter(wn2.Meter):
    def __init__(self, torch, params, net):
        super().__init__(torch, params, net)
        self.outputs = hashlib.sha256()

    def __call__(self, pcm):
        start = time.perf_counter_ns()
        x = base.features(pcm)
        whole = model.classify(self.torch, self.net, self.params, x)
        done = time.perf_counter_ns()
        # Independent frontend and GRU state for the same causal prefix.
        front = mel._Front()
        y = np.concatenate(
            [front.consume(f[None]) for f in pcm.reshape(-1, mel.FRAME)]
        ).reshape(-1, mel.BANDS)
        require(np.array_equal(x, y), "wn3_features")
        stream = model.classify(self.torch, self.net, self.params, y, stride=4)
        stop = time.perf_counter_ns()
        masses = _masses(whole)
        _masses(stream)
        self.timings.append((done - start) / 1e6)
        self.deadlines.append((stop - done) / 1e6)
        self.max_error = max(
            self.max_error, *(abs(a - b) for a, b in zip(whole, stream, strict=True))
        )
        self.changed += int(base.winner(whole) != base.winner(stream))
        self.outputs.update(encode([whole, stream]))
        return masses


def _pin(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "wn3_pin")


def _performance(cost, n):
    require(
        type(n) is int
        and 0 < n <= 1152
        and type(cost) is dict
        and cost.keys() == {*CLOCKS, RSS, "changed", "max_error"}
        and type(cost[RSS]) is int
        and 0 < cost[RSS] <= (2**63 - 1) // 1024
        and type(cost["changed"]) is int
        and 0 <= cost["changed"] <= n
        and type(cost["max_error"]) is float
        and 0 <= cost["max_error"] <= 1,
        "wn3_performance",
    )
    for key in CLOCKS:
        clock = cost[key]
        require(
            type(clock) is dict
            and clock.keys() == {"n", "p50", "p95", "p99"}
            and type(clock["n"]) is int
            and clock["n"] == n
            and all(
                type(clock[k]) in (int, float) and 0 <= clock[k] <= (2**63 - 1) / 1e6
                for k in ("p50", "p95", "p99")
            )
            and clock["p50"] <= clock["p95"] <= clock["p99"],
            "wn3_latency",
        )


def result(root, torch, idx, timing, pin, producer):
    require(type(idx) is int and idx in (1, 2), "wn3_pass")
    _pin(timing)
    _pin(pin)
    require(
        type(producer) is str and re.fullmatch("[0-9a-f]{40}", producer), "wn3_producer"
    )
    before = source()
    # verified authenticates both pairs of files, reconstructs held results
    # and restores only the selected replica. Nothing from BA15 enters fit.
    params, net = fit.verified(torch, root, pin, producer, timing, replica=idx)
    meter = Meter(torch, params, net)
    report = score.run(root, meter)
    n = report["all"]["classified"]
    require(report["all"]["waves"] == 1152, "wn3_inventory")
    cost = meter.summary(n)
    # Process high water mark, including input verification and model restore.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost[RSS] = rss // 1024 if sys.platform == "darwin" else rss
    _performance(cost, n)
    for name in fit.times.OUTPUTS:
        store.locked(root / name, timing)
    require(
        fit.files(root, 1, pin) == fit.files(root, 2, pin) and source() == before,
        "wn3_changed",
    )
    return dict(
        schema="nexa-synthetic-wn3-transfer-v1",
        source=before,
        fit_sha256=pin,
        fit_git=producer,
        timing_sha256=timing,
        timing_git=fit.TIMING_GIT,
        synthetic_only=True,
        independent_validation=False,
        production_authorized=False,
        mass_order=["on", "off", "residual"],
        performance=cost,
        replica=idx,
        transfer=report | dict(state_pairs_sha256=meter.outputs.hexdigest()),
    )


def compare(reports):
    require(
        len(reports) == 2
        and all(
            type(r["replica"]) is int and r["replica"] == i
            for i, r in enumerate(reports, start=1)
        ),
        "wn3_order",
    )
    for r in reports:
        _performance(r["performance"], r["transfer"]["all"]["classified"])
    # WN2 already vetoes any decision change in streaming or between
    # processes, any drift of the ordered transfer, and all BA15 blockers.
    status = wn2.compare(reports)
    blockers = set(status["blockers"])
    if any(r["performance"]["max_error"] > TOLERANCE for r in reports):
        blockers.add("stream_error")
    return status | dict(discard=bool(blockers), blockers=sorted(blockers))


def verify(root, torch, pins, timing, pin, producer):
    require(type(pins) in (tuple, list) and len(pins) == 2, "wn3_pins")
    proofs = []
    for idx, (name, seal) in enumerate(zip(OUTPUTS, pins, strict=True), start=1):
        _pin(seal)
        raw = store.locked(root / name, seal)
        item = store.record(raw, "wn3_report")
        require(
            type(item) is dict
            and type(item.get("replica")) is int
            and item["replica"] == idx
            and encode(item) == raw,
            "wn3_order",
        )
        proofs.append(item)

    for idx, item in enumerate(proofs, start=1):
        measured = result(root, torch, idx, timing, pin, producer)
        old = item.get("performance")
        _performance(old, measured["transfer"]["all"]["classified"])
        # Only validated timing and RSS can differ between fresh measurements.
        for key in (*CLOCKS, RSS):
            measured["performance"][key] = old[key]
        require(encode(measured) == encode(item), "wn3_repeat")
    for name, seal in zip(OUTPUTS, pins, strict=True):
        store.locked(root / name, seal)
    return compare(proofs)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--timing", required=True)
    p.add_argument("--fit", required=True)
    p.add_argument("--producer", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replica", choices=("1", "2"))
    mode.add_argument("--verify", nargs=2)
    a = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(a.root, folder=True)
        identity = exp.source()
        if a.verify is None:
            idx = int(a.replica)
            path = a.root / OUTPUTS[idx - 1]
            require(not os.path.lexists(path), "wn3_new")
        torch = fit.fit.runtime()
        if a.verify is not None:
            status = verify(a.root, torch, a.verify, a.timing, a.fit, a.producer)
            require(identity == exp.source(), "wn3_dirty")
            print(encode(status).decode("ascii").strip())
        else:
            raw = encode(result(a.root, torch, idx, a.timing, a.fit, a.producer))
            require(identity == exp.source(), "wn3_dirty")
            store.publish(path, raw)
            require(store.locked(path, sha(raw)) == raw, "wn3_publication")
            print(sha(raw))
    except (Exception, KeyboardInterrupt):
        print("wn3_failure", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
