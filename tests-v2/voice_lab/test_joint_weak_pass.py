"""NV723. Synthetic replay at the boundaries between NV700, WK264 and NV712."""

from itertools import count
import struct
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import joint_weak as study
import test_weak_replay

lab = test_weak_replay.lab
KEYS = test_weak_replay.KEYS
SIZES = {"ba1": 1204, "hf2": 512, "wn4": 384}


def _seal(rows):
    return sha(encode(list(rows.items())))


@pytest.fixture
def small(lab, monkeypatch):
    # Four distinct WAVs, the actual two NV700 passes and their ordered seals.
    # Keep the crossings themselves instead of requiring full-size panels.
    def summary(cases, first, pins):
        return dict(hits=first, pins=pins)

    monkeypatch.setattr(study.bound.ba, "_summarize", summary)
    monkeypatch.setattr(
        study.bound.weak_ideal, "summarize", lambda *args: dict(raw=summary(*args))
    )
    base = encode(study.bound.evaluate(lab.root))
    lab.path = lab.root / "rc700run1.json"
    lab.path.write_bytes(base)
    monkeypatch.setattr(study, "BASE", sha(base))
    lab.scans.clear()
    lab.clips = {k: sha(bytes(3 * 2560) + lab.raw[k][: 16 * 2560]) for k in ("c", "a")}

    class Reader:
        exposures = frozenset()

        def __init__(self):
            self.calls = []

        def __call__(self, clip):
            self.calls.append(sha(clip))
            return 0.99, 1.0, self.calls[-1] == lab.clips["c"]

    lab.reader = Reader()
    for module, step in ((study, 1_000_000), (study.deadline, 2_000_000)):
        clock = SimpleNamespace(perf_counter_ns=count(step=step).__next__)
        monkeypatch.setattr(module, "time", clock)
    return lab


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("plan", "nv712_contract"),
        ("cut", "nv712_contract"),
        ("base", "sc2_pin"),
    ],
)
def test_inputs_bind_the_plan_threshold_and_exact_baseline(
    small, monkeypatch, fault, reason
):
    base, _, stamps = study._inputs(small.root)
    assert base["bank"] == _seal(small.cases)
    assert stamps == study.exp.stamps({"plan": study.exp.LAB / "JOINT_WEAK.md"})
    if fault == "plan":
        monkeypatch.setattr(study, "PLAN", "0" * 64)
    elif fault == "cut":
        monkeypatch.setattr(study.readers.wn4.score, "CUT", 0.98)
    else:
        small.path.write_bytes(encode(dict(base, passes=1)))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study._inputs(small.root)
    assert not small.scans


def _grid_stub(small, monkeypatch, name, *, mismatch=False):
    # Independent first P12 ticks as returned by the upstream grid. The
    # observed segmental tick is the only value supplied by the callback.
    cases = {k: dict(pcm_sha256=sha(raw)) for k, raw in small.raw.items()}

    def run(root, observe, reverse):
        assert root == small.root
        hits = {}
        for key in KEYS[::-1] if reverse else KEYS:
            _, tick = study.grid._observe(small.raw[key], observe)
            p12 = {"c": 19 if mismatch else 18, "d": 12}.get(key)
            hits[key] = study.grid._first(p12, tick)
        return cases, hits

    def report(bank, metadata, hits):
        assert bank == name and metadata is cases
        return dict(hits=hits, pins={k: c["pcm_sha256"] for k, c in metadata.items()})

    monkeypatch.setattr(study.grid, "_fresh" if name == "hf2" else "_held", run)
    monkeypatch.setattr(study.grid, "_report", report)


@pytest.mark.parametrize("name", SIZES)
@pytest.mark.parametrize("reverse", [False, True])
def test_observation_order_and_paired_clock_reach_each_report(
    small, monkeypatch, name, reverse
):
    base, (fixed, _), _ = study._inputs(small.root)
    seen = set()
    args = fixed[0], small.reader, seen, reverse
    if name == "ba1":
        cases, rows, report = study._ba1(small.root, *args, base)
        assert base["raw"]["hits"]["c"]["segmental"] == 16
        assert base["raw"]["hits"]["a"]["segmental"] == 16
    else:
        _grid_stub(small, monkeypatch, name)
        cases, rows, report = study._grid(small.root, name, *args)

    order = KEYS[::-1] if reverse else KEYS
    assert tuple(cases) == KEYS
    assert tuple(rows) == order and small.scans == [list(order)]
    assert small.reader.calls == [small.clips[k] for k in order if k in small.clips]
    pins = {k: sha(v) for k, v in small.raw.items()}
    assert seen == set(pins.values())
    assert report["pins"] == {k: r["pcm"] for k, r in rows.items()} == pins
    assert {k: r["window"] for k, r in rows.items() if r["window"]} == small.clips
    for key, scores in zip(KEYS, test_weak_replay.SCORES, strict=True):
        assert rows[key]["scores"] == sha(
            b"".join(
                struct.pack("<f", scores.get(i, 0.0))
                for i in range(1, test_weak_replay.N + 1)
            )
        )
    assert all(r["reference_ns"] == 1_000_000 for r in rows.values())
    assert {k: r["elapsed_ns"] for k, r in rows.items()} == dict(
        c=2_000_000, a=2_000_000, d=None, b=None
    )
    assert report["hits"] == dict(
        c=study.grid._first(18, 17),
        a=study.grid._first(None, None),
        d=study.grid._first(12, None),
        b=study.grid._first(None, None),
    )


@pytest.mark.parametrize(
    "fault", ["schedule", "bank", "raw", "cache", "late_bank", "late_cache"]
)
def test_ba1_reference_is_verified_before_using_adjusted_report(small, fault):
    base, (fixed, _), _ = study._inputs(small.root)
    if fault == "schedule":
        base["schedule_sha256"].reverse()
    elif fault == "bank":
        base["bank"] = _seal(dict(reversed(small.cases.items())))
    elif fault == "raw":
        base["raw"]["hits"]["a"] = study.grid._first(None, None)
    elif fault == "cache":
        # The cached P12 is only diagnostic, yet belongs to the sealed pass.
        small.cache["a"] = small.cache["c"]
    else:
        # Affect only the reopened inputs, leaving the in-flight reference intact.
        def change():
            if len(small.scans[-1]) == len(KEYS):
                if fault == "late_bank":
                    small.cases["a"]["samples"] += 1280
                else:
                    small.cache["a"] = small.cache["c"]

        small.on_scan = change
    with pytest.raises(Invalid, match="^nv712_ba1_reference$"):
        study._ba1(small.root, fixed[0], small.reader, set(), True, base)


def test_independent_grid_p12_must_agree_even_with_the_same_union(small, monkeypatch):
    _grid_stub(small, monkeypatch, "hf2", mismatch=True)
    _, (fixed, _), _ = study._inputs(small.root)
    with pytest.raises(Invalid, match="^nv712_grid_reference$"):
        study._grid(small.root, "hf2", fixed[0], small.reader, set(), True)


def test_missing_durations_do_not_count_and_zero_does():
    rows = {0: dict(cost=None)}
    assert study._times(rows, "cost") == dict(
        total_ns=0, maximum_ns=None, ms=dict(n=0, p50=None, p95=None, p99=None)
    )
    rows.update({1: dict(cost=0), 2: dict(cost=1_250_000)})
    assert study._times(rows, "cost") == dict(
        total_ns=1_250_000,
        maximum_ns=1_250_000,
        ms=dict(n=2, p50=0.0, p95=1.25, p99=1.25),
    )


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    # Keep the 2,100 distinct identities for _pass, with no full-grid audio.
    state = SimpleNamespace(
        root=tmp_path.resolve(), events=[], drift=None, checks=0, cases={}
    )
    for name, size in SIZES.items():
        state.cases[name] = {
            f"{name}-{i}": dict(pcm_sha256=sha(f"{name}-{i}".encode()))
            for i in range(size)
        }
    torch, paths, base = object(), object(), object()
    events = state.events

    def inputs(root):
        assert root == state.root
        events.append("inputs")
        return base, ((paths,), {}), state.checks == state.drift

    def runtime():
        events.append("runtime")
        return torch

    class Reader:
        exposures = frozenset([sha(b"training")])

        def __init__(self, root, engine, replica):
            assert root == state.root and engine is torch
            self.replica = replica
            events.append(("load", replica))

        def recheck(self):
            state.checks += 1
            events.append(("checked", self.replica))

    def bank(root, name, files, reader, seen, reverse):
        assert root == state.root and files is paths
        events.append((name, reader.replica, reverse))
        cases = state.cases[name]
        rows = {}
        for key in reversed(cases) if reverse else cases:
            pin = cases[key]["pcm_sha256"]
            assert pin not in seen
            seen.add(pin)
            rows[key] = dict(
                pcm=pin,
                scores=sha(b"trace"),
                first=study.grid._first(None, None),
                tick=None,
                window=None,
                votes=None,
                probabilities=None,
                completion=None,
                elapsed_ns=None,
                reference_ns=1_000_000,
            )
        return cases, rows, dict(bank=name)

    def ba1(root, files, reader, seen, reverse, original):
        assert original is base
        return bank(root, "ba1", files, reader, seen, reverse)

    def panels(name, cases, rows):
        assert cases == state.cases[name] and cases.keys() == rows.keys()
        return dict(n=len(rows))

    def blockers(reports):
        assert reports == {name: dict(bank=name) for name in SIZES}
        return ["stop"]

    monkeypatch.setattr(study, "_inputs", inputs)
    monkeypatch.setattr(study.readers.wn4.fit.base, "runtime", runtime)
    monkeypatch.setattr(study.readers, "Reader", Reader)
    monkeypatch.setattr(study, "_ba1", ba1)
    monkeypatch.setattr(study, "_grid", bank)
    monkeypatch.setattr(study.votes, "summarize", panels)
    monkeypatch.setattr(study.policy, "blockers", blockers)
    return state


def test_two_replicas_check_each_bank_and_reverse_only_the_positions(campaign):
    result = study.evaluate(campaign.root)
    expected = ["inputs", "runtime"]
    for replica, direction in ((1, "forward"), (2, "reverse")):
        expected.append(("load", replica))
        record = result[direction]
        assert record["replica"] == replica
        assert record["exposures"] == sha(encode([sha(b"training")]))
        assert tuple(record["reports"]) == tuple(record["trace"]) == tuple(SIZES)
        for name, size in SIZES.items():
            expected.extend(
                [(name, replica, replica == 2), ("checked", replica), "inputs"]
            )
            rows = record["trace"][name]
            cases = campaign.cases[name]
            assert list(rows) == (
                list(cases) if replica == 1 else list(reversed(cases))
            )
            diag = record["diagnostics"][name]
            assert diag["bank_sha256"] == _seal(cases)
            assert diag["schedule_sha256"] == _seal(rows)
            assert diag["reference"]["ms"]["n"] == diag["panels"]["n"] == size
            assert diag["decision"]["ms"]["n"] == 0
    assert campaign.events == expected
    assert result["blockers"] == ["stop"]


@pytest.mark.parametrize("after", [1, 2, 3, 4, 5, 6])
def test_input_drift_at_any_bank_aborts_immediately(campaign, after):
    campaign.drift = after
    with pytest.raises(Invalid, match="^nv712_changed$"):
        study.evaluate(campaign.root)
    assert campaign.checks == after


def test_missing_position_aborts_before_second_pass(campaign):
    campaign.cases["wn4"].popitem()
    with pytest.raises(Invalid, match="^nv712_population$"):
        study.evaluate(campaign.root)
    assert campaign.checks == 3
