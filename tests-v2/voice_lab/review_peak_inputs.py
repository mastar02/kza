"""RC3. Bind RW13 controls, fixed synthetic crops and their paired PCM views."""

import os
import re
import stat
from copy import deepcopy

import experiment as exp
import numpy as np
import review_locality as rw13
import review_locality_inputs as locality
import review_perf_inputs as rw6
import signal_views as signal
from experiment import require
from verifier_io import encode, sha

PROTOCOL = "d7d1225d44cc2a7807ce3dee8a63a88424434fad7df59591fcc9d3e90e8a128b"
REFERENCE = "63ac684674715bd02a63c4739fec9158b315bb39b3682695fcffeba9da841a5c"
DIVISOR = 16
LEVELS = ("original", "faint")
ARMS = ("neutral", "peak")
PASSES = ("forward", "reverse")
WARM = rw6.WARM
FINGERPRINT = ("pcm_sha256", "text_sha256", "f64_sha256", "f32_sha256")
FORWARD = tuple(
    (i, level, arm) for i in range(WARM) for level in LEVELS for arm in ARMS
)
SCHEDULE = (
    ("warmup", WARM, LEVELS[0], ARMS[0]),
    *((PASSES[0], *job) for job in FORWARD),
    *((PASSES[1], *job) for job in reversed(FORWARD)),
)


def private(root):
    require(root.is_absolute() and exp.outside(root) == root, "rc3_root")
    info = root.lstat()
    require(
        stat.S_ISDIR(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o700
        and info.st_uid == os.getuid(),
        "rc3_private",
    )
    return info.st_dev, info.st_ino


def provenance():
    require(exp.digest(exp.LAB / "REVIEW_PEAK.md") == PROTOCOL, "rc3_protocol")
    files = (
        "review_peak.py",
        "review_peak_inputs.py",
        "review_peak_score.py",
        "signal_views.py",
        "factor_score.py",
        "rate_views.py",
        "sherpa_score.py",
        "word_context_score.py",
        "third_vote_report.py",
        "name_controls.py",
    )
    return {name: exp.digest(exp.LAB / name) for name in files}


def fingerprint(row):
    return {field: row[field] for field in FINGERPRINT}


def reference(raw, current):
    """The external digest authenticates the old revision. Only HEAD may differ."""
    saved = rw13._object(raw, "rc3_reference")
    past = saved["plan"]
    git = past["rw6"]["software"]["git"]
    require(type(git) is str and re.fullmatch("[0-9a-f]{40}", git), "rc3_revision")
    cloned = deepcopy(current)
    cloned["rw6"]["software"]["git"] = git
    cloned["rw6_plan_sha256"] = sha(encode(cloned["rw6"]))
    require(encode(past) == encode(cloned), "rc3_plan_parity")
    pin = sha(encode(past))
    require(raw == encode(rw13.report(past, pin, saved["records"])), "rc3_reference")
    free = [r["rw6_block"] for r in saved["records"] if r["job"]["arm"] == "free"]
    require(len(free) == 4, "rc3_free")
    controls = []
    for block in free:
        # RW13 presents some calls in reverse order.
        by_index = {
            r["index"]: fingerprint(r) for r in [*block["calls"], block["warmup"]]
        }
        controls.append([by_index[i] for i in range(WARM + 1)])
    require(
        all(c == controls[0] for c in controls)
        and all(b["backend"] == free[0]["backend"] for b in free),
        "rc3_free_parity",
    )
    return dict(
        git=git,
        report_sha256=REFERENCE,
        plan_sha256=pin,
        backend=free[0]["backend"],
        anchors=controls[0],
    )


def labels(root, grid):
    files = rw6.sm._Files()
    raw = files.read(root / "tune/manifest.jsonl", rw6.sm.BANKS["tune"])
    cases = list(rw6.sm._cases(raw, "tune", 348).values())
    require(len(grid) == WARM + 1, "rc3_grid")
    chosen = []
    for i, row in enumerate(grid):
        n = row["row"]
        require(
            type(n) is int
            and 0 <= n < len(cases)
            and row["sha256"] == cases[n]["sha256"]
            and row["request"] is cases[n]["request"] is (i % 2 == 0),
            "rc3_label",
        )
        chosen.append(cases[n])
    files.verify()
    return chosen


def prepare(pcm, level, arm):
    require(
        level in LEVELS and arm in ARMS and not pcm.flags.writeable,
        "rc3_condition",
    )
    if level == "faint":
        # Cast via signed PCM16 to canonicalize negative zeros after rounding.
        units = np.rint(signal.pcm_units(pcm) / DIVISOR)
        pcm = units.astype("<i2").astype(np.float32) / 32768
    gain = 1.0
    if arm == "peak":
        pcm, gain = signal.transform(pcm, "peak")
    pcm.setflags(write=False)
    return pcm, gain


def views(signals, grid):
    require(
        len(signals) == len(grid) == WARM + 1
        and signal.TARGET == 24576
        and signal.MAX_GAIN == 4.0,
        "rc3_views",
    )
    result = []
    for i, (pcm, crop) in enumerate(zip(signals, grid, strict=True)):
        raw = signal.levels(pcm, 1.0)
        require(
            raw["pcm_f32le_sha256"] == crop["pcm_sha256"]
            and raw["samples"] == crop["samples"]
            and not pcm.flags.writeable,
            "rc3_pcm",
        )
        levels = {}
        for level in LEVELS if i != WARM else LEVELS[:1]:
            levels[level] = {}
            for arm in ARMS if i != WARM else ARMS[:1]:
                item = signal.levels(*prepare(pcm, level, arm))
                require(item["samples"] == raw["samples"], "rc3_length")
                levels[level][arm] = item
        result.append(levels)
    return result


def bind(root, prior):
    folder = private(root)
    require(prior == root / "rc50rw13c1.json", "rc3_location")
    files, raw = rw13._sealed(prior, REFERENCE)
    runners = provenance()
    current, signals, check, pin = locality.bind(root)
    history = reference(raw, current)
    grid = current["rw6"]["grid"]
    cases = labels(root, grid)
    plan = dict(
        protocol_sha256=PROTOCOL,
        runners=runners,
        rw13=current,
        rw13_plan_sha256=pin,
        reference=history,
        divisor=DIVISOR,
        schedule=SCHEDULE,
        views=views(signals, grid),
    )
    digest = sha(encode(plan))

    def recheck():
        check()
        files.verify()
        require(
            private(root) == folder
            and provenance() == runners
            and views(signals, grid) == plan["views"]
            and sha(encode(plan)) == digest,
            "rc3_drift",
        )

    return plan, signals, cases, recheck
