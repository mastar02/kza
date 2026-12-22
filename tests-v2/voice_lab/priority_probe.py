"""RV422. Synthetic CPU lab only. No model, service or clock changes.

Run load in an otherwise quiescent Linux process. Stable snapshots witness
new tasks and their nice values, not their ownership or later scheduling.
The caller owns the model on success. Pass wrap's callable to one RV394
Probe, then call its check() after join, even if a read returned no marks.
"""

from contextlib import contextmanager
import os
import sys
import threading
from time import monotonic_ns, sleep

from experiment import Invalid, require

_PARENT = 13


def _nice(tid=0):
    try:
        value = os.getpriority(os.PRIO_PROCESS, tid)
    except OSError:
        pass
    else:
        if type(value) is int and -20 <= value <= 19:
            return value
    raise Invalid("rv422_priority")


def _caller():
    require(
        sys.platform == "linux"
        and threading.current_thread() is threading.main_thread()
        and threading.get_native_id() == os.getpid()
        and _nice() == _PARENT,
        "rv422_parent",
    )


def _enter(target):
    require(
        threading.current_thread() is not threading.main_thread()
        and threading.get_native_id() != os.getpid()
        and _nice() == _PARENT,
        "rv422_inherit",
    )
    if target != _PARENT:
        # Linux PRIO_PROCESS, who=0 addresses the calling task only.
        os.setpriority(os.PRIO_PROCESS, 0, target)
    require(_nice() == target, "rv422_target")


def _snapshot():
    try:
        tasks = {}
        for name in os.listdir("/proc/self/task"):
            tid = int(name)
            require(tid > 0 and name == str(tid) and tid not in tasks, "rv422_census")
            tasks[tid] = _nice(tid)
        require(tasks.get(os.getpid()) == _PARENT, "rv422_census")
        return tasks
    except (OSError, ValueError, OverflowError):
        pass
    raise Invalid("rv422_census")


def _stable():
    tasks = _snapshot()
    require(tasks == _snapshot(), "rv422_unstable")
    return tasks


def _retired(worker, before):
    # After join the Linux task may briefly outlive the Python thread. Poll
    # only this TID for up to 20 ms. Never retry or filter a full census.
    tid = worker.native_id
    require(
        not worker.is_alive() and type(tid) is int and tid > 0 and tid not in before,
        "rv422_loader",
    )
    path = f"/proc/self/task/{tid}"
    deadline = monotonic_ns() + 20_000_000
    for step in range(21):
        try:
            os.stat(path)
        except FileNotFoundError:
            if monotonic_ns() <= deadline:
                return
            break
        except OSError:
            break
        remaining = deadline - monotonic_ns()
        if remaining <= 0 or step == 20:
            break
        # Leave time for stat and the deadline check after a delayed wake.
        sleep(min(max(1, remaining // 2), 1_000_000) / 1e9)
    raise Invalid("rv422_loader")


def _unload(model):
    if model is not None:
        try:
            model.model.unload_model()
        except BaseException:
            # Only used when already rejecting this run. Never retry cleanup.
            pass


def _validate(fn, target):
    require(
        callable(fn) and type(target) is int and target in (_PARENT, 19), "rv422_input"
    )
    _caller()


def load(factory, target: int):
    """Build on a short-lived thread, then audit surviving tasks in the caller."""
    _validate(factory, target)
    before = _stable()
    handoff = threading.Lock()
    closed = False
    loaded = None

    def build():
        nonlocal loaded
        model = None
        try:
            _enter(target)
            model = factory()
            if _nice() == target and callable(model.model.unload_model):
                with handoff:
                    if not closed:
                        loaded, model = model, None
        except BaseException:
            # No callback exception or traceback escapes the loading thread.
            pass
        finally:
            _unload(model)

    worker = threading.Thread(target=build, name="rv422-load")
    try:
        worker.start()
        worker.join()
        require(loaded is not None, "rv422_load")
        _caller()
        _retired(worker, before)
        after = _stable()
        new = after.keys() - before.keys()
        require(
            before.items() <= after.items()
            and worker.native_id not in after
            and new
            and all(after[tid] == target for tid in new),
            "rv422_workers",
        )
        receipt = dict(
            caller_nice=_PARENT,
            target_nice=target,
            before=len(before),
            after=len(after),
            new=len(new),
        )
        model, loaded = loaded, None
        return model, receipt
    except (RuntimeError, OSError):
        pass
    finally:
        # If join is interrupted, either this side already has the model or
        # build will see closed and dispose of it itself.
        with handoff:
            closed = True
        _unload(loaded)
    raise Invalid("rv422_thread")


class _Reader:
    def __init__(self, decode, target):
        self._decode = decode
        self._target = target
        self._lock = threading.Lock()
        self._thread = None
        self._failed = False
        self._calls = 0

    @contextmanager
    def _guard(self):
        # A binding failure must be visible before a concurrent reader
        # finishes its native call and reacquires the lock to publish.
        with self._lock:
            try:
                yield
            except BaseException:
                self._failed = True
                raise

    def __call__(self, pcm, stop):
        try:
            thread = threading.current_thread()
            with self._guard():
                require(not self._failed and thread.name == "rv394", "rv422_thread")
                if self._thread is None:
                    self._thread = thread
                    _enter(self._target)
                else:
                    require(
                        thread is self._thread and _nice() == self._target,
                        "rv422_thread",
                    )
            result = self._decode(pcm, stop)
            with self._guard():
                require(not self._failed and _nice() == self._target, "rv422_thread")
                self._calls += 1
                return result
        except BaseException:
            # Probe swallows native exceptions. Latch the failure for check().
            with self._lock:
                self._failed = True
        finally:
            del pcm, stop
        raise Invalid("rv422_read")

    def check(self) -> int:
        """Require a drained, nonempty, fault-free lane. Return audited calls."""
        _caller()
        with self._lock:
            require(
                not self._failed and self._calls and not self._thread.is_alive(),
                "rv422_audit",
            )
            return self._calls


def wrap(decode, target: int):
    """Bind exactly one Probe worker without retaining samples or stop callbacks."""
    _validate(decode, target)
    return _Reader(decode, target)
