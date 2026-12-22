"""RV461. Synthetic Linux experiment on the RV394 WLA1 lane only.

Use a quiescent process during load. Task snapshots witness concurrent masks
and priorities, not parentage, uninterrupted affinity or actual CPU time.
The caller owns the model after load and must check the reader after join.
"""

import os
import threading

from experiment import Invalid, require
import priority_probe as priority

_FREE = frozenset(range(48))
_LOCAL = frozenset({18, 19, 20, 21})
_NICE = 13


def _mask(tid=0):
    try:
        cpus = os.sched_getaffinity(tid)
    except (AttributeError, OSError, OverflowError):
        pass
    else:
        if (
            type(cpus) is set
            and cpus
            and cpus <= _FREE
            and all(type(cpu) is int for cpu in cpus)
        ):
            return frozenset(cpus)
    raise Invalid("rv461_mask")


def _parent():
    pid = os.getpid()
    require(_mask(pid) == _FREE and priority._nice(pid) == _NICE, "rv461_parent")


def _plan(callback, limited):
    require(callable(callback) and type(limited) is bool, "rv461_input")
    priority._caller()
    _parent()
    return _LOCAL if limited else _FREE


def _snapshot():
    return {tid: (nice, _mask(tid)) for tid, nice in priority._snapshot().items()}


def _stable():
    snapshot = _snapshot()
    require(snapshot == _snapshot(), "rv461_unstable")
    require(snapshot.get(os.getpid()) == (_NICE, _FREE), "rv461_parent")
    return snapshot


def _check(mask):
    _parent()
    require(_mask() == mask, "rv461_worker")


def _enter(name, mask):
    # RV422 has already checked dedicated thread identity and inherited nice.
    require(
        threading.current_thread().name == name
        and threading.get_native_id() != os.getpid(),
        "rv461_thread",
    )
    _check(_FREE)
    if mask != _FREE:
        # Linux tid=0 addresses this task only. Native workers inherit it.
        os.sched_setaffinity(0, mask)
        _check(mask)


def load(factory, limited: bool):
    """Bind only the short-lived loader, then audit the surviving workers."""
    mask = _plan(factory, limited)
    before = _stable()
    loader = None

    def build():
        nonlocal loader
        loader = threading.get_native_id()
        _enter("rv422-load", mask)
        model = factory()
        try:
            _check(mask)
        except BaseException:
            # The model has not yet been handed to RV422.
            priority._unload(model)
            raise
        return model

    model, audit = priority.load(build, _NICE)
    try:
        after = _stable()
        new = after.keys() - before.keys()
        require(
            before.items() <= after.items()
            and loader not in before
            and loader not in after
            and audit["before"] == len(before)
            and audit["after"] == len(after)
            and audit["new"] == len(new) > 0
            and all(after[tid] == (_NICE, mask) for tid in new),
            "rv461_workers",
        )
        return model, dict(limited=limited, mask=sorted(mask), **audit)
    except BaseException:
        priority._unload(model)
        raise


class _Reader:
    def __init__(self, decode, mask):
        first = True

        def read(pcm, stop):
            nonlocal first
            if first:
                _enter("rv394", mask)
                first = False
            else:
                _check(mask)
            value = decode(pcm, stop)
            _check(mask)
            return value

        # RV422 binds the first call to one Probe thread and latches failures.
        self._lane = priority.wrap(read, _NICE)

    def __call__(self, pcm, stop):
        try:
            return self._lane(pcm, stop)
        finally:
            del pcm, stop

    def check(self) -> int:
        calls = self._lane.check()
        _parent()
        return calls


def wrap(decode, limited: bool):
    """Bind a single RV394 reader. Control verifies the full mask without writing."""
    return _Reader(decode, _plan(decode, limited))
