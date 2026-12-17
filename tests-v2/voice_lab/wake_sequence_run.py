"""WN2. Private CPU evaluation on known BA15 synthetic waves, no dispatch."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import signal
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import profile_stage as store
import wake_sequence_fit as fit
import wake_sequence_report as score

model = fit.model
mel = model.mel
FIT = "e6d5d45836a193745b3bf55ad7cbe4e421587a7b0cf71d6a983c2b4ed36abed4"
PRODUCER = "721334bad578d9fe61e16e4283e7f5d4e49ee8aa"
OUTPUTS = ("wn2-ba15-1.json", "wn2-ba15-2.json")


def source():
    return dict(
        fit=fit.source(),
        files={
            n: exp.digest(exp.LAB / (n + ".py"))
            for n in (
                "wake_sequence_run",
                "wake_sequence_report",
                "wake_sequence_ceiling",
                "measure",
            )
        },
    )


class Meter:
    def __init__(self, torch, params, net):
        self.torch, self.params, self.net = torch, params, net
        self.timings = []
        self.deadlines = []
        self.max_error = 0.0
        self.changed = 0

    def __call__(self, pcm):
        start = time.perf_counter_ns()
        x = model.features(pcm)
        masses = model.classify(self.torch, self.net, self.params, x)
        done = time.perf_counter_ns()
        # New recurrent state and a fresh filter history at the beginning of
        # each wave. Stream the very same prefix one 80 ms frame at a time.
        front = mel._Front()
        y = np.concatenate(
            [front.consume(f[None]) for f in pcm.reshape(-1, mel.FRAME)]
        ).reshape(-1, mel.BANDS)
        require(np.array_equal(y, x), "wn2_feature_drift")
        stream = model.classify(self.torch, self.net, self.params, y, stride=4)
        stop = time.perf_counter_ns()
        self.timings.append((done - start) / 1e6)
        self.deadlines.append((stop - done) / 1e6)
        self.max_error = max(
            self.max_error, *(abs(a - b) for a, b in zip(masses, stream, strict=True))
        )
        self.changed += int(model.winner(masses) != model.winner(stream))
        return masses

    def summary(self, n):
        require(len(self.timings) == len(self.deadlines) == n and n > 0, "wn2_count")
        return dict(
            prefix_ms=measure.percentiles(self.timings),
            stream_prefix_ms=measure.percentiles(self.deadlines),
            changed=self.changed,
            max_error=self.max_error,
        )


def result(root, torch, idx):
    require(type(idx) is int and idx in (1, 2), "wn2_pass")
    before = source()
    # Equality of both files and both fit reports is mandatory, even
    # when the caller selects one of them to measure inference.
    snaps = [fit.files(root, i, FIT) for i in (1, 2)]
    require(snaps[0] == snaps[1], "wn2_fit_drift")
    params, net = fit.verified(torch, root, FIT, PRODUCER, (idx,))
    meter = Meter(torch, params, net)
    report = score.run(root, meter)
    cost = meter.summary(report["all"]["classified"])
    require(
        source() == before and [fit.files(root, i, FIT) for i in (1, 2)] == snaps,
        "wn2_changed",
    )
    return dict(
        schema="nexa-synthetic-wn2-transfer-v1",
        source=before,
        fit_sha256=FIT,
        fit_git=PRODUCER,
        synthetic_only=True,
        production_authorized=False,
        performance=cost,
        replica=idx,
        transfer=report,
    )


def compare(reports):
    a, b = reports
    require(a["replica"] == 1 and b["replica"] == 2, "wn2_order")
    blockers = set()
    for item in reports:
        s = item["transfer"]
        require(
            type(s["discard"]) is bool and s["discard"] == bool(s["blockers"]),
            "wn2_discard",
        )
        blockers.update(s["blockers"])
        if item["performance"]["changed"]:
            blockers.add("stream_drift")
    if a["transfer"]["decisions_sha256"] != b["transfer"]["decisions_sha256"]:
        blockers.add("decision_drift")
    if encode(a["transfer"]) != encode(b["transfer"]):
        blockers.add("report_drift")
    return dict(
        discard=bool(blockers), blockers=sorted(blockers), production_authorized=False
    )


def verify(root, torch, pins):
    reports = []
    for i, (pin, name) in enumerate(zip(pins, OUTPUTS, strict=True), start=1):
        require(type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin), "wn2_pin")
        proof = store.locked(root / name, pin)
        item = store.record(proof, "wn2_report")
        measured = result(root, torch, i)
        for key in ("prefix_ms", "stream_prefix_ms"):
            old = item["performance"][key]
            require(
                type(old["n"]) is int
                and old["n"] == measured["performance"][key]["n"]
                and old.keys() == {"n", "p50", "p95", "p99"}
                and all(
                    type(old[k]) in (int, float) and math.isfinite(old[k])
                    for k in ("p50", "p95", "p99")
                )
                and 0 <= old["p50"] <= old["p95"] <= old["p99"],
                "wn2_latency",
            )
            measured["performance"][key] = old
        require(
            encode(measured) == proof and store.locked(root / name, pin) == proof,
            "wn2_repeat",
        )
        reports.append(item)
    return compare(reports)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--replica", type=int, choices=(1, 2))
    m.add_argument("--verify", nargs=2)
    a = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(a.root, folder=True)
        torch = fit.runtime()
        identity = exp.source()
        if a.verify:
            status = verify(a.root, torch, a.verify)
            print(encode(status).decode("ascii").strip())
        else:
            path = a.root / OUTPUTS[a.replica - 1]
            require(not os.path.lexists(path), "wn2_new")
            raw = encode(result(a.root, torch, a.replica))
            require(identity == exp.source(), "wn2_dirty")
            store.publish(path, raw)
            require(store.locked(path, sha(raw)) == raw, "wn2_publication")
            print(sha(raw))
    except (Exception, KeyboardInterrupt) as exc:
        reason = str(exc)
        code = (
            reason
            if isinstance(exc, exp.Invalid)
            and re.fullmatch("wn[12]_[a-z0-9_]{1,40}", reason)
            else "wn2_failure"
        )
        print(code, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
