"""RW13. Closed receipts, repeated parity and contemporaneous control pairs."""

import review_locality_boot as boot
import review_perf_score as rw6
from experiment import require
from verifier_io import encode, sha

ARMS = ("free", "local", "spread")
CONFIGURED_THREADS = 4  # Pinned review_loader cpu_threads, not the process task count.


def receipt(n, pin, perf, mask, checks):
    observed = dict(
        plan_sha256=pin,
        job=boot.job(n),
        allowed=mask,
        checked_threads=checks,
        rw6_block=perf,
    )
    return dict(**observed, sha256=sha(encode(observed)))


def validate(record, n, grid, pin):
    spec = boot.job(n)
    require(type(record) is dict and "rw6_block" in record, "rw13_receipt")
    perf = record["rw6_block"]
    # Frozen RW6 divides each read's wall_ns before validating its type.
    # Guard only that operation. Other errors inside RW6 are not necessarily
    # caused by the worker receipt (the caller also supplies the grid).
    if type(perf) is dict:
        calls = perf.get("calls")
        if type(calls) is list and len(calls) == rw6.WARM:
            for read in (perf.get("warmup"), *calls):
                if type(read) is dict and "wall_ns" in read:
                    require(type(read["wall_ns"]) is int, "rw13_receipt")
    rw6.validate(perf, spec["rw6_ordinal"], grid)
    require(
        perf["threads"] == CONFIGURED_THREADS
        and perf["nice"] == 13
        and perf["affinity"] == len(spec["cpus"]),
        "rw13_settings",
    )
    scans = []
    peak = 0
    for call in (perf["load"], perf["warmup"], *perf["calls"]):
        require(
            peak <= call["peak_kib"] and call["wall_ns"] <= 1200 * 10**9,
            "rw13_measurement",
        )
        peak = call["peak_kib"]
        scans.extend((call["threads_before"], call["threads_after"]))
    require(
        encode(record) == encode(receipt(n, pin, perf, spec["cpus"], scans)),
        "rw13_binding",
    )
    return perf


def parity(left, right):
    return dict(
        warmup=rw6.compare([left["warmup"]], [right["warmup"]]),
        calls=rw6.compare(left["calls"], right["calls"]),
    )


def changed(check):
    return any(any(section.values()) for section in check.values())


def delta(calls, ref):
    # Join by index, never by the presentation position of a crop.
    base = {r["index"]: r for r in ref}

    def diff(field):
        return [r[field] - base[r["index"]][field] for r in calls]

    wall = diff("wall_ns")
    return dict(
        faster=sum(v < 0 for v in wall),
        same=sum(v == 0 for v in wall),
        slower=sum(v > 0 for v in wall),
        wall_ms=rw6.dist(v / 1e6 for v in wall),
        cpu_ms=rw6.dist(v / 1e6 for v in diff("cpu_ns")),
    )


def limits(calls, ref, control):
    reasons = rw6.limits(rw6.stats(calls), rw6.stats(ref), control)
    if not control:
        for name, field in (("rss", "after_bytes"), ("hwm", "peak_kib")):
            if 100 * max(c[field] for c in calls) > 105 * max(c[field] for c in ref):
                reasons.append(name)
    return reasons


def summarize(records, grid, pin):
    require(type(records) is list and len(records) == len(boot.SCHEDULE), "rw13_count")
    blocks = [validate(r, n, grid, pin) for n, r in enumerate(records)]
    require(len({b["backend"] for b in blocks}) == 1, "rw13_backend")
    arms = [job[2] for job in boot.SCHEDULE]
    results = {}
    for arm in ARMS:
        indices = [n for n, name in enumerate(arms) if name == arm]
        passes = []
        vetoes = []
        for n in indices:
            first = n - n % len(ARMS)
            control = arms.index("free", first, first + len(ARMS))
            ref, trial = blocks[control], blocks[n]
            calls = trial["calls"]
            diff = parity(ref, trial)
            repeat = parity(blocks[indices[0]], trial)
            failures = limits(calls, ref["calls"], arm == "free")
            if changed(diff):
                failures.append("parity")
            if changed(repeat):
                failures.append("repeat")
            vetoes.extend(f"{n}_{reason}" for reason in failures)
            passes.append(
                dict(
                    ordinal=n,
                    reference=control,
                    metrics=rw6.stats(calls),
                    delta=delta(calls, ref["calls"]),
                    vs_free=diff,
                    vs_first=repeat,
                    limits=failures,
                )
            )
        if arm != "free" and any(
            changed(p["vs_first"]) for p in results["free"]["passes"]
        ):
            vetoes.append("unstable_control")
        results[arm] = dict(
            passes=passes,
            pooled=rw6.stats([c for n in indices for c in blocks[n]["calls"]]),
            vetoes=vetoes,
        )
    return results
