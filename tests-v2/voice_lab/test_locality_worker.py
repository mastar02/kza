"""RV464. Check the affinity audit on the real agenda without a socket or model."""

import asyncio
import importlib

import numpy as np
import pytest

from experiment import Invalid
import locality_probe
import priority_probe
from test_priority_worker import CLOSED, trial as trial


@pytest.fixture
def run(request, monkeypatch):
    # Reuse RV434's fake Reader, with a distinct marker for the new route.
    def bind(meter, limited):
        assert type(limited) is bool
        return priority_probe.wrap(meter, ("locality", limited))

    monkeypatch.setattr(locality_probe, "wrap", bind)
    return request.getfixturevalue("trial")


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("busy", [False, True])
def test_audit_native_calls_after_join_in_both_arms(run, limited, busy):
    run.busy = busy
    rows, clocks = run.run(locality=limited)
    assert run.events == [("locality", limited), *CLOSED, "audit"]
    assert len(rows) == len(clocks) == 24
    assert sum(c is not None for c in clocks) == run.calls == 24 - busy
    assert all(r["marks"] == [2, 0, 1, 2] for r in rows[int(busy) :])
    if busy:
        assert not rows[0]["started"] and clocks[0] is None


@pytest.mark.parametrize("target", [None, 13, 19])
def test_absent_option_preserves_legacy_routes(run, target):
    rows, clocks = run.run(target=target, locality=None)
    assert len(rows) == len(clocks) == 24
    assert run.events == (CLOSED if target is None else [target, *CLOSED, "audit"])
    assert run.calls == (0 if target is None else 24)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(locality=False, target=13),
        dict(locality=True, target=19),
        dict(locality=False, target=0),
        *(dict(locality=x) for x in [0, 1, "false", [], np.bool_(True)]),
    ],
)
def test_exclusive_exact_mode_before_startup(run, monkeypatch, kwargs):
    u = importlib.import_module("parallel_uds")
    monkeypatch.setattr(u.uds, "_agenda", lambda *_: pytest.fail("unexpected agenda"))
    with pytest.raises(Invalid, match="^rv464_locality$"):
        run.run(**kwargs)
    assert run.events == [] and run.calls == 0


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_no_result_on_counter_drift_or_audit_failure(run, limited, delta):
    run.delta = delta
    if not delta:
        run.audit = Invalid("rv461_parent")
    reason = "rv464_count" if delta else "rv461_parent"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run.run(locality=limited)
    assert run.events == [("locality", limited), *CLOSED, "audit"]
    assert run.calls == 24


@pytest.mark.parametrize(
    "where", ["cancel", "review", "stop", "runtime_close", "drain", "join"]
)
def test_cleanup_preserves_original_cancellation_or_failure(run, where):
    run.fail = where
    run.error = asyncio.CancelledError() if where == "cancel" else RuntimeError(where)
    run.audit = Invalid("rv461_parent")
    with pytest.raises(type(run.error)) as caught:
        run.run(locality=False)
    assert caught.value is run.error
    early = [where] if where in ("cancel", "review") else []
    assert run.events == [("locality", False), *early, *CLOSED]
    assert run.calls == {"review": 0, "cancel": 1}.get(where, 24)
