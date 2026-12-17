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
        raise RuntimeError("rw13_startup")
    nice = os.getpriority(os.PRIO_PROCESS, 0)
    if nice > 13:
        raise RuntimeError("rw13_priority")
    if nice < 13:
        os.nice(13 - nice)
    cpus = set(SCHEDULE[n][3])
    if cpus != set(FREE):
        os.sched_setaffinity(0, cpus)
    if os.getpriority(os.PRIO_PROCESS, 0) != 13 or os.sched_getaffinity(0) != cpus:
        raise RuntimeError("rw13_mask")


def main():
    _, root, ordinal, pin = sys.argv
    n = int(ordinal)
    _prepare(n)
    import site

    site.main()
    from review_locality import child

    child(root, n, pin)


if __name__ == "__main__":
    main()
