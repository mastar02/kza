"""RV461. Exercise real probe threads with an entirely simulated Linux scheduler."""

import gc
import threading
from types import SimpleNamespace
import weakref

import pytest

from experiment import Invalid
import locality_probe as lab
import priority_probe
from test_parallel_probe import opened, signal
from test_priority_probe import _Kernel, _Model, _attempt

_FREE = set(range(48))
_LOCAL = {18, 19, 20, 21}
_OK = (2, 0, 1, 2)
_SECRET = "synthetic-private"


class _Host(_Kernel):
    def __init__(self):
        super().__init__()
        self.masks = {self.main: _FREE.copy(), self.old: {2, 7}}
        self.writes = []
        self.inherit = _FREE
        self.deny = False

    def sched_getaffinity(self, tid):
        if not tid:
            tid = threading.get_native_id()
            return self.masks.get(tid, self.inherit).copy()
        if tid not in self.masks:
            raise ProcessLookupError(_SECRET)
        return self.masks[tid].copy()

    def sched_setaffinity(self, tid, mask):
        self.writes.append((threading.current_thread(), tid, set(mask)))
        if self.deny:
            raise PermissionError(_SECRET)
        if not self.ignore:
            self.masks[threading.get_native_id()] = set(mask)


class _Bundle(_Model):
    def create(self):
        super().create()
        k = self.kernel
        k.masks[k.fresh] = k.sched_getaffinity(0)
        return self


@pytest.fixture
def host(monkeypatch):
    kernel = _Host()
    monkeypatch.setattr(lab, "os", kernel)
    monkeypatch.setattr(priority_probe, "os", kernel)
    monkeypatch.setattr(priority_probe, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(priority_probe, "monotonic_ns", lambda: kernel.elapsed_ns)
    monkeypatch.setattr(priority_probe, "sleep", kernel.sleep)
    return kernel


@pytest.mark.parametrize("limited,mask", [(False, _FREE), (True, _LOCAL)])
def test_loader_and_probe_only_write_self_once(host, limited, mask):
    bundle = _Bundle(host)
    host.remaining = 2
    model, audit = lab.load(bundle.create, limited)
    assert model is bundle and bundle.unloads == 0
    assert host.polls == 3 and host.masks[host.fresh] == mask
    assert audit == dict(
        limited=limited,
        mask=sorted(mask),
        caller_nice=13,
        target_nice=13,
        before=2,
        after=3,
        new=1,
    )
    assert audit["limited"] is limited

    readings = []

    def decode(pcm, stop):
        assert not pcm.flags.writeable and not stop()
        readings.append((host.sched_getaffinity(0), host.getpriority(0, 0)))
        return _OK if len(readings) == 1 else None

    reader = lab.wrap(decode, limited)
    with opened(reader) as probe:
        assert _attempt(probe, signal()) == _OK
        assert _attempt(probe, signal()) is None
        with pytest.raises(Invalid):
            reader.check()
    assert reader.check() == 2 and readings == [(mask, 13)] * 2
    assert host.writes == (
        [(bundle.loader, 0, mask), (probe._thread, 0, mask)] if limited else []
    )
    assert host.sets == [] and host.masks[host.main] == _FREE
    assert host.masks[host.old] == {2, 7} and host.tasks[host.old] == 7
    model.model.unload_model()
    assert bundle.unloads == 1


@pytest.mark.parametrize("limited", [0, 1, "local", None, 1.0])
def test_only_explicit_boolean_arm(host, limited):
    for f in lab.load, lab.wrap:
        with pytest.raises(Invalid):
            f(lambda: None, limited)
    assert host.scans == 0 and not host.writes and not host.sets


@pytest.mark.parametrize(
    "issue",
    [
        "parent",
        "unstable",
        "missing",
        "outside",
        "inherit",
        "denied",
        "ignored",
        "platform",
    ],
)
def test_reject_before_factory(host, issue):
    bundle = _Bundle(host)
    if issue == "parent":
        host.masks[host.main] = _LOCAL
    elif issue == "unstable":
        host.after = lambda: host.masks.update({host.old: {host.scans}})
    elif issue == "missing":
        del host.masks[host.old]
    elif issue == "outside":
        host.masks[host.old] = {48}
    elif issue == "inherit":
        host.inherit = _LOCAL
    elif issue == "denied":
        host.deny = True
    elif issue == "ignored":
        host.ignore = True
    else:
        priority_probe.sys.platform = "darwin"
    with pytest.raises(Invalid) as err:
        lab.load(bundle.create, True)
    assert err.value.__context__ is None and _SECRET not in str(err.value)
    assert bundle.loader is None and not bundle.unloads
    assert len(host.writes) == int(issue in ("denied", "ignored"))


@pytest.mark.parametrize("limited", [True, False])
@pytest.mark.parametrize(
    "issue",
    ["parent", "old", "loader", "fresh", "missing", "nice", "unstable", "extra"],
)
def test_reject_and_unload_once_after_load(host, limited, issue):
    model = _Bundle(host)
    wrong = _FREE if limited else _LOCAL

    def factory():
        model.create()
        if issue == "parent":
            host.masks[host.main] = _LOCAL
        elif issue == "old":
            host.masks[host.old] = {2}
        elif issue == "loader":
            host.masks[host.loader] = wrong
        elif issue == "fresh":
            host.masks[host.fresh] = wrong
        elif issue == "missing":
            del host.masks[host.fresh]
        elif issue == "nice":
            host.tasks[host.fresh] = 19
        elif issue == "unstable":
            host.after = lambda: host.masks.update({host.old: {host.scans}})
        else:
            host.tasks[host.fresh + 1] = 13
            host.masks[host.fresh + 1] = wrong
        return model

    with pytest.raises(Invalid) as err:
        lab.load(factory, limited)
    assert err.value.__context__ is None and _SECRET not in str(err.value)
    if issue == "unstable":
        assert str(err.value) == "rv461_unstable"
    assert model.unloads == 1 and host.sets == []


@pytest.mark.parametrize(
    "issue",
    ["inherit", "denied", "ignored", "before", "after", "caller", "nice", "native"],
)
def test_probe_requires_effective_affinity_and_latches_failures(host, issue, capsys):
    refs = []

    def decode(pcm, stop):
        refs.append((weakref.ref(pcm), weakref.ref(stop)))
        if len(refs) == 2:
            if issue == "after":
                host.masks[threading.get_native_id()] = _FREE
            if issue == "caller":
                host.masks[host.main] = _LOCAL
            if issue == "nice":
                host.tasks[threading.get_native_id()] = 19
            if issue == "native":
                raise RuntimeError(_SECRET)
        return _OK

    reader = lab.wrap(decode, True)
    with opened(reader) as probe:
        if issue == "inherit":
            host.inherit = _LOCAL
        elif issue == "denied":
            host.deny = True
        elif issue == "ignored":
            host.ignore = True
        else:
            assert _attempt(probe, signal()) == _OK
            if issue == "before":
                host.masks[probe._thread.native_id] = _FREE
        assert _attempt(probe, signal()) is None
        host.masks[host.main] = _FREE
        host.masks[probe._thread.native_id] = _LOCAL
        assert _attempt(probe, signal()) is None
    assert len(refs) == {"inherit": 0, "denied": 0, "ignored": 0, "before": 1}.get(
        issue, 2
    )
    with pytest.raises(Invalid) as err:
        reader.check()
    gc.collect()
    assert all(ref() is None for pair in refs for ref in pair)
    assert err.value.__context__ is None and _SECRET not in str(err.value)
    assert capsys.readouterr() == ("", "")


def test_never_bind_main_or_release_audit_after_caller_change(host):
    reader = lab.wrap(lambda *_: _OK, True)
    with pytest.raises(Invalid):
        reader(signal(), lambda: False)
    assert not host.writes
    reader = lab.wrap(lambda *_: _OK, False)
    with opened(reader) as probe:
        assert _attempt(probe, signal()) == _OK
    host.masks[host.main] = _LOCAL
    with pytest.raises(Invalid):
        reader.check()
    assert not host.writes


def test_receipt_cannot_count_tasks_first_seen_after_the_loader_audit(
    host, monkeypatch
):
    model = _Bundle(host)
    original = priority_probe.load

    def drift(factory, target):
        result = original(factory, target)
        host.tasks[host.fresh + 1] = target
        host.masks[host.fresh + 1] = _LOCAL
        return result

    monkeypatch.setattr(priority_probe, "load", drift)
    with pytest.raises(Invalid, match="^rv461_workers$"):
        lab.load(model.create, True)
    assert model.unloads == 1


@pytest.mark.parametrize("where", ["inherit", "before", "after"])
def test_control_rejects_affinity_drift_without_trying_to_fix_it(host, where):
    calls = []

    def decode(pcm, stop):
        calls.append(threading.current_thread())
        if where == "after":
            host.masks[threading.get_native_id()] = _LOCAL
        return _OK

    reader = lab.wrap(decode, False)
    with opened(reader) as probe:
        if where == "inherit":
            host.inherit = _LOCAL
        if where == "before":
            assert _attempt(probe, signal()) == _OK
            host.masks[probe._thread.native_id] = _LOCAL
        assert _attempt(probe, signal()) is None
    assert len(calls) == int(where != "inherit")
    with pytest.raises(Invalid, match="^rv422_audit$"):
        reader.check()
    assert not host.writes and not host.sets
