"""RV461. Keep the two affinity masks distinct even with resealed receipts."""

from types import SimpleNamespace
import sys

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import locality_result as result
import parallel_run as run
from test_parallel_run import _trial


def _audit(limited):
    return dict(
        limited=limited,
        mask=[18, 19, 20, 21] if limited else list(range(48)),
        caller_nice=13,
        target_nice=13,
        before=5,
        after=9,
        new=4,
    )


@pytest.mark.parametrize("limited", [True, False])
@pytest.mark.parametrize(
    "bad",
    [
        lambda a: None,
        lambda a: dict(a, extra="fixture"),
        lambda a: dict(a, limited=int(a["limited"])),
        lambda a: dict(a, limited=not a["limited"]),
        lambda a: dict(a, mask=[float(a["mask"][0]), *a["mask"][1:]]),
        lambda a: dict(a, mask=a["mask"][1:]),
        lambda a: dict(a, mask=a["mask"][::-1]),
        lambda a: dict(a, mask=tuple(a["mask"])),
        lambda a: dict(a, mask=_audit(not a["limited"])["mask"]),
        lambda a: dict(a, target_nice=19),
        lambda a: dict(a, caller_nice=13.0),
        lambda a: dict(a, after=8),
    ],
)
def test_audit_is_bound_to_the_chosen_mask(limited, bad):
    bound, i, rows, native, cost = _trial()
    saved = run._receipt(result.bind(bound, limited), i, rows, native, cost)
    with pytest.raises(Invalid):
        result.augment(saved, bad(_audit(limited)))


@pytest.mark.parametrize(
    "value,target", [(0, None), (1, None), ("local", None), (True, 13), (False, 19)]
)
def test_invalid_selection_precedes_loader(tmp_path, value, target):
    with pytest.raises(Invalid, match="rv394_arguments"):
        run._run(tmp_path, [None] * 4, "run", 1, [], target, locality=value)
    with pytest.raises(Invalid, match="rv461_lane"):
        run._measure(tmp_path, [], 1, target, locality=value)


def sessions(root, monkeypatch, times=(501, 510, 490, 500), *, miss=False):
    root.chmod(0o700)
    monkeypatch.setattr(run, "_offline", lambda: None)
    monkeypatch.setattr(run, "_identity", lambda *_: _trial()[0])

    def measure(_root, samples, i, *, locality):
        assert type(locality) is bool and len(samples) == 24
        _, _, rows, native, cost = _trial(i)
        for row in rows:
            row["B"]["ns"] = row["A"]["ns"] + times[locality * 2 + i - 1] * 1000000
        if miss and locality and i == 2:
            rows[0]["marks"] = [2, 0, 1, 2]
        cost["wall_ns"] = sum(r[k]["ns"] for k in "AB" for r in rows)
        return rows, native, cost, _audit(locality)

    monkeypatch.setattr(run, "_measure", measure)
    paths = [None] * 4
    pins = []
    for limited, name in enumerate(("control", "local")):
        (root / f"rv461-run-{name}").mkdir(mode=0o700)
        for i in (1, 2):
            pin = run.run(root, paths, "run", i, [], locality=bool(limited))
            assert run.run(root, paths, "run", i, [pin], locality=bool(limited)) == pin
            pins.append(pin)
    return root, paths, "run", pins


@pytest.mark.parametrize(
    "times,expected",
    [
        ((501, 510, 490, 500), []),
        ((501, 510, 490, 501), ["candidate_warm_delta"]),
        ((490, 501, 490, 500), ["no_reduction"]),
        ((490, 499, 489, 500), ["no_reduction"]),
    ],
)
def test_synthetic_delta_by_direction(tmp_path, monkeypatch, times, expected):
    report = result.compare(*sessions(tmp_path.resolve(), monkeypatch, times))
    assert report["veto"] == expected
    assert report["change_ns"] == [(times[i + 2] - times[i]) * 1000000 for i in (0, 1)]
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    for k, limited in (("control", False), ("candidate", True)):
        arm = report[k]
        assert arm["target"] == 13 and arm["limited"] is limited
        assert arm["counts"]["same"] == 24
        assert [r["audit"] for r in arm["replicas"]] == [_audit(limited)] * 2


def test_drift_survives_strict_latency_improvement(tmp_path, monkeypatch):
    r = result.compare(*sessions(tmp_path.resolve(), monkeypatch, miss=True))
    assert {"candidate_reference", "candidate_replicas"} <= set(r["veto"])


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["audit"].update(mask=list(range(48))),
        lambda d: d["identity"].update(limited=False),
        lambda d: d["identity"]["affinity_files"].pop("locality_probe.py"),
        lambda d: d["identity"]["priority_files"].pop("priority_probe.py"),
        lambda d: d.update(schema="rv416-synthetic-v1"),
        lambda d: d["deadline"].update(late=1),
    ],
)
def test_even_resealed_receipts_require_matching_provenance(
    tmp_path, monkeypatch, change
):
    root, paths, name, pins = sessions(tmp_path.resolve(), monkeypatch)
    path = root / "rv461-run-local" / "pass-2.json"
    value = run.store.record(path.read_bytes(), "fixture")
    change(value)
    path.write_bytes(encode(value))
    pins[-1] = sha(path.read_bytes())
    with pytest.raises(Invalid):
        result.compare(root, paths, name, pins)


def test_swapping_arms_or_order_fails(tmp_path, monkeypatch):
    root, paths, name, (a, b, c, d) = sessions(tmp_path.resolve(), monkeypatch)
    for pins in ([a, b, c], [c, d, a, b], [a, b, d, c], [a, b, a, b]):
        with pytest.raises(Invalid):
            result.compare(root, paths, name, pins)


@pytest.mark.parametrize("limited", [False, True])
def test_model_and_reader_share_lane_even_if_control(tmp_path, monkeypatch, limited):
    events = []
    root = tmp_path.resolve()
    (root / run.ct.OUT / "wla1").mkdir(parents=True)
    model = SimpleNamespace(
        model=SimpleNamespace(
            device="cpu",
            compute_type="int8_float32",
            unload_model=lambda: events.append("unload"),
        )
    )

    def load(factory, lane):
        assert lane is limited and factory() is model
        events.append("load")
        return model, _audit(limited)

    async def worker(r, s, i, m, **options):
        assert (
            options.keys() == {"locality"}
            and options["locality"] is limited
            and m is model
        )
        events.append("worker")
        return [], []

    monkeypatch.setattr(run, "_offline", lambda: None)
    monkeypatch.setattr(result.locality_probe, "load", load)
    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=lambda *a, **kw: model),
    )
    monkeypatch.setitem(sys.modules, "parallel_uds", SimpleNamespace(worker=worker))
    assert run._measure(root, [], 1, locality=limited)[3] == _audit(limited)
    assert events == ["load", "worker", "unload"]
