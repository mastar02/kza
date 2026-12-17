"""RW13 child. Standard library only until the private interpreter is pinned."""

import os
import sys

FREE = tuple(range(48))
GROUPS = (
    (("free", FREE), ("local", (1, 2, 3, 4)), ("spread", (1, 7, 13, 19))),
    (("spread", (4, 10, 16, 22)), ("free", FREE), ("local", (19, 20, 21, 22))),
)
SCHEDULE = tuple(
    (group, reverse, arm, cpus)
    for group, order in enumerate(GROUPS, 1)
    for reverse in (False, True)
    for arm, cpus in (reversed(order) if reverse else order)
)
FIXED = dict(
    CUDA_VISIBLE_DEVICES="",
    OPENBLAS_NUM_THREADS="1",
    BLIS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    NUMEXPR_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
    PYTHONNOUSERSITE="1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
)
STRIP = ("OMP_", "KMP_", "GOMP_", "CT2_")


class _Failure(RuntimeError):
    """Only explicit startup rejections and the child's Invalid may use codes."""


def job(n):
    group, reverse, arm, cpus = SCHEDULE[n]
    return dict(
        ordinal=n,
        group=group,
        reverse=reverse,
        arm=arm,
        cpus=list(cpus),
        rw6_ordinal=7 if reverse else 0,
    )


def _prepare(n):
    # Called only by this fresh -S interpreter. No PID or mask argument.
    if not (
        __name__ == "__main__"
        and sys.platform == "linux"
        and sys.flags.no_site
        and not {"numpy", "ctranslate2", "faster_whisper", "nexa_ml"}
        & sys.modules.keys()
        and 0 <= n < len(SCHEDULE)
        and FIXED.items() <= os.environ.items()
        and not any(k.startswith(STRIP) for k in os.environ)
        and len(os.listdir("/proc/self/task")) == 1
        and os.sched_getaffinity(0) == set(FREE)
    ):
        raise _Failure("rw13_startup")
    nice = os.getpriority(os.PRIO_PROCESS, 0)
    if nice > 13:
        raise _Failure("rw13_priority")
    if nice < 13:
        os.nice(13 - nice)
    cpus = set(SCHEDULE[n][3])
    if cpus != set(FREE):
        os.sched_setaffinity(0, cpus)
    if os.getpriority(os.PRIO_PROCESS, 0) != 13 or os.sched_getaffinity(0) != cpus:
        raise _Failure("rw13_mask")


def main():
    _, root, ordinal, pin = sys.argv
    n = int(ordinal)
    _prepare(n)
    import site

    site.main()
    from experiment import Invalid
    from review_locality import child

    try:
        child(root, n, pin)
    except Invalid as error:
        raise _Failure(*error.args) from None


# No diagnostic stream crosses the worker boundary. Parent and child use
# this same sealed table. Other failures (including signals) stay opaque.
FAILURES = dict(
    enumerate(
        """
    rw13_startup rw13_priority rw13_mask rw13_child rw13_process
    rw13_threads rw13_thread_policy rw13_backend rw13_options rw13_import
    rw13_plan rw13_sysfs rw13_host rw13_cpulist rw13_cpu_range
    rw13_duplicate_cpu rw13_inventory rw13_smt rw13_cache rw13_l3 rw13_package
    rw13_protocol rw13_reference rw13_drift rw13_plan_changed rw13_measurement
    rw13_receipt rw13_settings rw13_binding rw13_output rw13_count
    rw6_decode rw6_scores rw6_read rw6_usage rw6_block rw6_changed rw6_seals
""".split(),
        start=64,
    )
)


def entry():
    try:
        main()
    except _Failure as error:
        if len(error.args) == 1 and type(error.args[0]) is str:
            for code, reason in FAILURES.items():
                if error.args[0] == reason:
                    return code
        return 1
    except (Exception, SystemExit):
        # A dependency exiting, even with zero or one of our reserved
        # numbers, did not return a complete worker result.
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(entry())
