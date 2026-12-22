"""RV422. Simulate Linux task priorities without any real priority syscall."""

import gc
import threading
from time import monotonic_ns
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from experiment import Invalid
import priority_probe as lab
from test_parallel_probe import opened, settled, signal

_OK = (2, 0, 1, 2)
_SECRET = "synthetic-private"


class _Kernel:
    PRIO_PROCESS = 0

    def __init__(self):
        self.main = threading.get_native_id()
        self.old = self.main + 20_000_000
        self.fresh = self.old + 1
        self.tasks = {self.main: 13, self.old: 7}
        self.sets = []
        self.inherited = 13
        self.scans = 0
        self.after = None
        self.ignore = False
        self.loader = None
        self.polls = 0
        self.remaining = 0
        self.elapsed_ns = 0

    def stat(self, path):
        assert path == f"/proc/self/task/{self.loader}"
        assert threading.current_thread() is threading.main_thread()
        self.polls += 1
        if not self.remaining:
            self.tasks.pop(self.loader, None)
            raise FileNotFoundError(_SECRET)
        self.remaining -= 1
        return object()

    def sleep(self, seconds):
        assert 0 < seconds <= 0.001
        self.elapsed_ns += round(seconds * 1e9)

    def getpid(self):
        return self.main

    def getpriority(self, which, tid):
        assert which == self.PRIO_PROCESS
        return (
            self.tasks[tid]
            if tid
            else self.tasks.get(threading.get_native_id(), self.inherited)
        )

    def setpriority(self, which, tid, value):
        self.sets.append((threading.current_thread(), which, tid, value))
        if not self.ignore:
            self.tasks[threading.get_native_id()] = value

    def listdir(self, path):
        assert path == "/proc/self/task"
        self.scans += 1
        if self.after:
            self.after()
        return [str(k) for k in self.tasks]


@pytest.fixture
def kernel(monkeypatch):
    k = _Kernel()
    monkeypatch.setattr(lab, "os", k)
    monkeypatch.setattr(lab, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(lab, "monotonic_ns", lambda: k.elapsed_ns)
    monkeypatch.setattr(lab, "sleep", k.sleep)
    return k


class _Model:
    def __init__(self, kernel):
        self.kernel = kernel
        self.model = self
        self.loader = None
        self.unloads = 0

    def create(self):
        self.loader = threading.current_thread()
        k = self.kernel
        k.tasks[k.fresh] = k.getpriority(k.PRIO_PROCESS, 0)
        k.loader = self.loader.native_id
        k.tasks[k.loader] = k.tasks[k.fresh]
        return self

    def unload_model(self):
        self.unloads += 1


@pytest.mark.parametrize("target", (13, 19))
def test_load_dedicated_and_transfer_ownership(kernel, target):
    model = _Model(kernel)
    got, receipt = lab.load(model.create, target)
    assert got is model and not model.unloads
    assert model.loader is not threading.main_thread() and not model.loader.is_alive()
    assert kernel.sets == ([(model.loader, 0, 0, 19)] if target == 19 else [])
    assert kernel.tasks == {kernel.main: 13, kernel.old: 7, kernel.fresh: target}
    assert receipt == dict(caller_nice=13, target_nice=target, before=2, after=3, new=1)
    assert all(type(v) is int for v in receipt.values())
    got.model.unload_model()
    assert model.unloads == 1


@pytest.mark.parametrize("target", [True, 13.0, "19", 12, 14, 20, None])
def test_reject_non_recipe_targets_before_any_change(kernel, target):
    for function in (lab.load, lab.wrap):
        with pytest.raises(Invalid, match="^rv422_input$"):
            function(lambda: None, target)
    assert kernel.sets == [] and kernel.scans == 0


@pytest.mark.parametrize(
    "problem",
    ("os", "parent", "missing", "unstable", "gone", "duplicate", "zero", "malformed"),
)
def test_preflight_rejects_gaps_before_factory(kernel, problem, monkeypatch):
    model = _Model(kernel)
    if problem == "os":
        monkeypatch.setattr(lab.sys, "platform", "darwin")
    elif problem == "parent":
        kernel.tasks[kernel.main] = 19
    elif problem == "missing":
        kernel.tasks.pop(kernel.main)
    elif problem == "unstable":
        kernel.after = lambda: kernel.tasks.update({kernel.old: kernel.scans})
    elif problem == "gone":

        def vanished(*_):
            raise ProcessLookupError(_SECRET)

        monkeypatch.setattr(kernel, "listdir", vanished)
    else:
        extra = dict(duplicate=str(kernel.main), zero="0", malformed="a")[problem]
        monkeypatch.setattr(kernel, "listdir", lambda _: [str(kernel.main), extra])
    with pytest.raises(Invalid, match="^rv422_(parent|unstable|census)$") as err:
        lab.load(model.create, 19)
    assert err.value.__context__ is None
    assert kernel.sets == [] and model.loader is None and not model.unloads


@pytest.mark.parametrize("problem", ("wrong_parent", "ignored", "denied", "factory"))
def test_cannot_build_without_worker_inheritance_and_effective_priority(
    kernel, problem, monkeypatch, capsys
):
    calls = []

    def fail(*_):
        raise OSError(_SECRET)

    def factory():
        calls.append(1)
        fail()

    if problem == "wrong_parent":
        kernel.inherited = 19
    elif problem == "ignored":
        kernel.ignore = True
    elif problem == "denied":
        monkeypatch.setattr(kernel, "setpriority", fail)
    with pytest.raises(Invalid, match="^rv422_load$") as err:
        lab.load(factory, 19)
    assert err.value.__context__ is None
    assert len(calls) == int(problem == "factory")
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "problem",
    (
        "loader",
        "caller",
        "no_workers",
        "changed",
        "missing",
        "second_mismatch",
        "transient",
        "loader_only",
        "exited",
        "unload_failure",
    ),
)
def test_failed_postcondition_unloads_exactly_once(
    kernel, problem, monkeypatch, capsys
):
    model = _Model(kernel)

    def factory():
        model.create()
        if problem == "loader":
            kernel.tasks[model.loader.native_id] = 13
        elif problem == "caller":
            kernel.tasks[kernel.main] = 19
        elif problem == "changed":
            kernel.tasks[kernel.old] = 13
        elif problem == "missing":
            kernel.tasks.pop(kernel.old)
        elif problem == "second_mismatch":
            kernel.tasks[kernel.fresh + 1] = 13
        elif problem == "transient":

            def change():
                if kernel.scans == 4:
                    kernel.tasks[kernel.fresh + 1] = 19

            kernel.after = change
        elif problem == "exited":
            prior = kernel.getpriority

            def disappearing(which, tid):
                if tid == kernel.fresh:
                    raise ProcessLookupError(_SECRET)
                return prior(which, tid)

            monkeypatch.setattr(kernel, "getpriority", disappearing)
        else:
            kernel.tasks.pop(kernel.fresh)
            if problem == "loader_only":
                # Retire normally, then observe this TID alone on both
                # scans. The retired loader cannot count as a worker.
                kernel.after = lambda: kernel.tasks.update({kernel.loader: 19})
            elif problem == "unload_failure":

                def unload():
                    model.unloads += 1
                    raise RuntimeError(_SECRET)

                monkeypatch.setattr(model, "unload_model", unload)
        return model

    with pytest.raises(Invalid, match="^rv422_") as err:
        lab.load(factory, 19)
    if problem == "loader_only":
        assert str(err.value) == "rv422_workers" and kernel.scans == 4
    assert err.value.__context__ is None
    assert model.unloads == 1
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("early", (False, True))
def test_interrupted_join_cannot_orphan_a_returned_model(kernel, monkeypatch, early):
    model = _Model(kernel)
    built = threading.Event()
    release = threading.Event()

    class Interrupted(threading.Thread):
        def join(self):
            assert built.wait(4)
            if not early:
                super().join(4)
                assert not self.is_alive()
            raise KeyboardInterrupt

    def factory():
        model.create()
        built.set()
        if early:
            assert release.wait(4)
        return model

    monkeypatch.setattr(
        lab,
        "threading",
        SimpleNamespace(
            Thread=Interrupted,
            Lock=threading.Lock,
            main_thread=threading.main_thread,
            current_thread=threading.current_thread,
            get_native_id=threading.get_native_id,
        ),
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            lab.load(factory, 19)
    finally:
        release.set()
        threading.Thread.join(model.loader, 4)
    assert not model.loader.is_alive()
    assert model.unloads == 1


def _attempt(probe, pcm):
    ticket = probe.start(pcm, threading.Event(), monotonic_ns() + 4_000_000_000)
    assert ticket is not None
    settled(probe)
    return probe.finish(ticket)


@pytest.mark.parametrize("target", (13, 19))
def test_real_probe_priority_once_per_thread_and_no_retained_views(kernel, target):
    pcm = signal()
    borrowed = []
    threads = []

    def decode(x, stop):
        assert not stop() and not x.flags.writeable and np.shares_memory(x, pcm)
        assert kernel.getpriority(kernel.PRIO_PROCESS, 0) == target
        borrowed.append(weakref.ref(x))
        threads.append(threading.current_thread())
        return _OK if len(threads) == 1 else None

    reader = lab.wrap(decode, target)
    with opened(reader) as probe:
        assert _attempt(probe, pcm) == _OK
        assert _attempt(probe, pcm) is None
        with pytest.raises(Invalid, match="^rv422_audit$"):
            reader.check()
        gc.collect()
        assert all(ref() is None for ref in borrowed)
    assert reader.check() == 2
    assert threads == [probe._thread] * 2
    assert kernel.sets == ([(probe._thread, 0, 0, 19)] if target == 19 else [])
    assert kernel.tasks[kernel.main] == 13


@pytest.mark.parametrize(
    "failure", ("inheritance", "ignored", "before", "after", "decoder")
)
def test_final_failure_cannot_be_hidden_as_optional_miss(kernel, failure, capsys):
    calls = []

    def decode(x, stop):
        calls.append(threading.current_thread())
        if len(calls) == 2:
            if failure == "after":
                kernel.tasks[threading.get_native_id()] = 13
            if failure == "decoder":
                raise RuntimeError(_SECRET)
        return _OK

    reader = lab.wrap(decode, 19)
    with opened(reader) as probe:
        if failure == "inheritance":
            kernel.inherited = 19
        elif failure == "ignored":
            kernel.ignore = True
        else:
            assert _attempt(probe, signal()) == _OK
            if failure == "before":
                kernel.tasks[probe._thread.native_id] = 13
        assert _attempt(probe, signal()) is None
        kernel.ignore = False
        kernel.tasks[probe._thread.native_id] = 19
        assert _attempt(probe, signal()) is None
    assert (
        len(calls)
        == {"inheritance": 0, "ignored": 0, "before": 1, "after": 2, "decoder": 2}[
            failure
        ]
    )
    with pytest.raises(Invalid, match="^rv422_audit$"):
        reader.check()
    assert capsys.readouterr() == ("", "")


def test_no_audit_for_idle_worker_or_rebinding_to_another_probe(kernel):
    reader = lab.wrap(lambda x, stop: _OK, 19)
    with opened(reader):
        pass
    with pytest.raises(Invalid, match="^rv422_audit$"):
        reader.check()
    with opened(reader) as first:
        assert _attempt(first, signal()) == _OK
    with opened(reader) as second:
        assert _attempt(second, signal()) is None
    assert kernel.sets == [(first._thread, 0, 0, 19)]
    with pytest.raises(Invalid, match="^rv422_audit$"):
        reader.check()


def test_cannot_renice_main_or_unrelated_thread(kernel):
    failures = []

    def invoke():
        reader = (
            lab.wrap(lambda x, stop: _OK, 19)
            if threading.current_thread() is threading.main_thread()
            else other
        )
        with pytest.raises(Invalid, match="^rv422_read$"):
            reader(signal(), lambda: False)
        failures.append(1)

    other = lab.wrap(lambda x, stop: _OK, 19)
    invoke()
    t = threading.Thread(target=invoke, name="unrelated")
    t.start()
    t.join(4)
    assert len(failures) == 2 and not kernel.sets


def test_control_rejects_higher_nice_worker_in_both_paths(kernel):
    model = _Model(kernel)

    def changed():
        model.create()
        kernel.tasks[kernel.fresh] = 19
        return model

    with pytest.raises(Invalid, match="^rv422_workers$"):
        lab.load(changed, 13)
    assert model.unloads == 1
    reader = lab.wrap(lambda x, stop: _OK, 13)
    with opened(reader) as probe:
        assert _attempt(probe, signal()) == _OK
        kernel.tasks[probe._thread.native_id] = 19
        assert _attempt(probe, signal()) is None
    with pytest.raises(Invalid, match="^rv422_audit$"):
        reader.check()
    assert kernel.sets == []


def test_reader_failure_cannot_retain_native_traceback_or_payload(kernel, capsys):
    refs = []

    def decode(pcm, stop):
        refs.extend((weakref.ref(pcm), weakref.ref(stop)))
        raise ValueError(_SECRET)

    reader = lab.wrap(decode, 19)
    with opened(reader) as probe:
        assert _attempt(probe, signal()) is None
        gc.collect()
        assert len(refs) == 2 and all(ref() is None for ref in refs)
    with pytest.raises(Invalid, match="^rv422_audit$") as err:
        reader.check()
    assert err.value.__cause__ is err.value.__context__ is None
    assert capsys.readouterr() == ("", "")


def test_failed_native_thread_start_has_no_external_diagnostic(kernel, monkeypatch):
    model = _Model(kernel)

    class Failed(threading.Thread):
        def start(self):
            raise RuntimeError(_SECRET)

    monkeypatch.setattr(
        lab,
        "threading",
        SimpleNamespace(
            Thread=Failed,
            Lock=threading.Lock,
            main_thread=threading.main_thread,
            current_thread=threading.current_thread,
            get_native_id=threading.get_native_id,
        ),
    )
    with pytest.raises(Invalid, match="^rv422_thread$") as err:
        lab.load(model.create, 19)
    assert err.value.__context__ is None
    assert model.loader is None and model.unloads == 0 and not kernel.sets


@pytest.mark.parametrize("target", (13, 19))
def test_wait_only_for_own_transient_tid_then_take_both_censuses(kernel, target):
    model = _Model(kernel)
    kernel.remaining = 3
    got, receipt = lab.load(model.create, target)
    assert got is model and kernel.polls == 4 and kernel.elapsed_ns == 3_000_000
    assert kernel.scans == 4 and receipt["new"] == 1
    assert kernel.loader not in kernel.tasks
    assert kernel.sets == ([(model.loader, 0, 0, 19)] if target == 19 else [])
    assert model.unloads == 0
    got.model.unload_model()
    assert model.unloads == 1


@pytest.mark.parametrize(
    "fault,reason",
    (
        ("persists", "loader"),
        ("forbidden", "loader"),
        ("reappears", "workers"),
        ("flickers", "unstable"),
        ("other_task", "unstable"),
    ),
)
def test_transient_wait_never_filters_or_retries_bad_samples(
    kernel, monkeypatch, capsys, fault, reason
):
    model = _Model(kernel)
    kernel.remaining = 1000 if fault == "persists" else 2
    if fault == "forbidden":

        def denied(_):
            raise PermissionError(_SECRET)

        monkeypatch.setattr(kernel, "stat", denied)

    def after():
        if kernel.scans == 3 and fault == "reappears":
            kernel.tasks[kernel.loader] = 19
        if kernel.scans == 4 and fault == "flickers":
            kernel.tasks[kernel.loader] = 19
        if kernel.scans == 4 and fault == "other_task":
            kernel.tasks[kernel.fresh + 1] = 19

    kernel.after = after
    with pytest.raises(Invalid, match=f"^rv422_{reason}$") as err:
        lab.load(model.create, 19)
    assert model.unloads == 1
    assert kernel.scans == (2 if fault in {"persists", "forbidden"} else 4)
    if fault == "persists":
        assert 19_000_000 <= kernel.elapsed_ns <= 20_000_000 and kernel.polls == 21
    assert err.value.__context__ is None
    assert capsys.readouterr() == ("", "")


def test_invalid_concurrent_entry_latches_failure_while_decoder_runs_unlocked(kernel):
    entered = threading.Event()
    release = threading.Event()
    resumed = []

    def decode(x, stop):
        entered.set()
        resumed.append(release.wait(4))
        return _OK

    reader = lab.wrap(decode, 19)
    with opened(reader) as probe:
        ticket = probe.start(
            signal(), threading.Event(), monotonic_ns() + 10_000_000_000
        )
        try:
            assert ticket is not None and entered.wait(4)
            with pytest.raises(Invalid, match="^rv422_read$"):
                reader(signal(), lambda: False)
        finally:
            release.set()
        settled(probe)
        assert resumed == [True]
        assert probe.finish(ticket) is None
    with pytest.raises(Invalid, match="^rv422_audit$"):
        reader.check()
    assert kernel.sets == [(probe._thread, 0, 0, 19)]


@pytest.mark.parametrize("delay_ns", (20_000_000, 20_000_001))
def test_loader_disappearance_must_be_observed_within_budget(
    kernel, monkeypatch, delay_ns
):
    model = _Model(kernel)
    kernel.remaining = 1

    def delayed_wakeup(seconds):
        assert seconds == 0.001
        kernel.elapsed_ns += delay_ns

    monkeypatch.setattr(lab, "sleep", delayed_wakeup)
    if delay_ns == 20_000_000:
        got, receipt = lab.load(model.create, 13)
        assert receipt["new"] == 1 and kernel.scans == 4
        got.model.unload_model()
    else:
        with pytest.raises(Invalid, match="^rv422_loader$"):
            lab.load(model.create, 13)
        assert kernel.scans == 2
    assert model.unloads == 1 and not kernel.sets


def test_late_poll_leaves_time_for_the_observation(kernel, monkeypatch):
    model = _Model(kernel)
    kernel.remaining = 2
    naps = []

    def jitter(seconds):
        naps.append(seconds)
        kernel.elapsed_ns += (
            19_500_000 if len(naps) == 1 else round(seconds * 1e9) + 50_000
        )

    monkeypatch.setattr(lab, "sleep", jitter)
    got, _ = lab.load(model.create, 13)
    assert kernel.polls == 3 and len(naps) == 2 and 0 < naps[1] < 0.0005
    assert kernel.elapsed_ns <= 20_000_000
    got.model.unload_model()


def test_invalid_binding_is_latched_before_other_threads_can_observe(kernel):
    reader = lab.wrap(lambda *_: _OK, 19)
    snapshots = []
    guard = reader._lock

    class ObserveUnlock:
        def __enter__(self):
            guard.acquire()

        def __exit__(self, *unused):
            snapshots.append(reader._failed)
            guard.release()

    reader._lock = ObserveUnlock()
    with pytest.raises(Invalid, match="^rv422_read$"):
        reader(signal(), lambda: False)
    assert snapshots and all(snapshots)
    assert not kernel.sets
