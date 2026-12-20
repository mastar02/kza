"""RT101-B. Synthetic signals, deterministic process clocks and a tiny network double."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import duration_compute as lab
from experiment import Invalid
from hybrid_run import encode, sha
from nexa_ml import review_spanish as spanish

LIMIT = 210_000_000
TIMES = (
    1_000_000_001,
    LIMIT - 1,
    LIMIT,
    LIMIT + 1,
    LIMIT + 2,
    999_999_999,
    LIMIT,
    LIMIT - 2,
    LIMIT + 3,
    LIMIT - 4,
)
CODES = [2, 0, 1, 2, 2, 1, 1, 0]


def _pcm(n):
    samples = ((np.arange(n) % 7) - 3).astype("<f4") / np.float32(32768)
    samples[0], samples[-1] = -1, 32767 / 32768
    return np.frombuffer(samples.tobytes(), "<f4")


def _ticks(durations):
    now = 700
    for elapsed in durations:
        yield now
        now += elapsed
        yield now


@pytest.fixture
def trial(tmp_path, monkeypatch):
    directory = tmp_path.resolve() / "synthetic"
    x = _pcm(5120)
    rows = [(0, x), (17, x), (88, _pcm(64001)), (1535, _pcm(109440))]
    loads = []
    calls = []
    masks = []
    clocks = SimpleNamespace(
        perf_counter_ns=_ticks(TIMES).__next__,
        process_time_ns=_ticks(2 * t for t in TIMES).__next__,
    )
    peaks = iter([1025, 2048, 2049, 4096])
    monkeypatch.setattr(lab, "time", clocks)
    monkeypatch.setattr(lab, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(
        lab,
        "resource",
        SimpleNamespace(
            RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=next(peaks))
        ),
    )

    def network(folder, stop):
        assert stop() is False
        direction = len(loads)
        loads.append(folder)
        observed = []
        calls.append(observed)

        def decode(pcm, lead, stop):
            assert stop() is False
            assert not pcm.flags.writeable
            if not lead:
                observed.append((len(pcm), sha(pcm)))
            masks.append(lead)
            if len(pcm) == 64001 and not direction and lead:
                raise ValueError("fixture-private-error")
            if len(pcm) == 5120 and len(observed) == 2:
                return ""
            if lead:
                return "Nexa, no apagues la luz."
            return "Nexa, prendé la luz." if direction else "Nexa, apagá la luz."

        return SimpleNamespace(decode=decode)

    # Exercise the real reader, PCM checks and projection, substituting only
    # the network construction. There is no access to weights or devices.
    monkeypatch.setattr(spanish, "_open", network)
    return SimpleNamespace(
        directory=directory,
        rows=rows,
        loads=loads,
        calls=calls,
        masks=masks,
        clocks=clocks,
    )


def test_sparse_schedule_two_cold_readers_clocks_and_no_inference_on_validate(
    trial, monkeypatch
):
    rows = trial.rows
    keys = [(i, x.size, sha(x.tobytes())) for i, x in rows]
    work = [r[1:] for r in keys]
    data = lab.compute(trial.directory, rows)
    assert trial.loads == [trial.directory] * 2
    assert trial.calls == [work, work[::-1]]
    assert trial.masks == [0, 2560] * 8
    assert data["schema"] == "rt101-compute-v1"
    assert data["catalog_sha256"] == sha(encode(keys))
    assert data["recipe"] == "es-rnnt-160-v1"
    assert data["n"] == 4 and data["requires_synthetic_source"]
    assert "synthetic_only" not in data
    assert data["prepare_budget_ns"] == 1_000_000_000 and data["budget_ns"] == LIMIT
    assert not any(
        data[k]
        for k in (
            "production_authorized_by_report",
            "independent_validation",
            "physical_actions_measured",
            "rpc_limits_applied",
        )
    )
    a, b = (data["passes"][k] for k in ("forward", "reverse"))
    for run, offset, order, peak in ((a, 0, keys, (2, 2)), (b, 5, keys[::-1], (3, 4))):
        assert run["load"] == dict(
            wall_ns=TIMES[offset], cpu_ns=2 * TIMES[offset], peak_rss_kib=peak[0]
        )
        assert run["peak_rss_kib"] == peak[1]
        assert run["at_budget"] == 1
        assert [(r["position"], r["samples"]) for r in run["rows"]] == [
            r[:2] for r in order
        ]
        for i, r in enumerate(run["rows"], offset + 1):
            assert r["wall_ns"] == TIMES[i]
            assert r["cpu_ns"] == 2 * TIMES[i]
    assert (a["over_budget"], a["failed"]) == (2, 1)
    assert (b["over_budget"], b["failed"]) == (1, 0)
    assert [r["codes"] for r in a["rows"]] == [CODES, [0] * 8, None, CODES]
    assert [r["status"] for r in a["rows"]] == ["ok", "ok", "failed", "ok"]
    assert all(r["status"] == "ok" for r in b["rows"])
    assert b["rows"][-1]["codes"] == [2, 0, 1, 1, 2, 1, 1, 0]
    assert a["rows"][-1]["wall_ns"] > LIMIT and a["rows"][-1]["codes"] == CODES
    payload = encode(data)
    for sentinel in (
        b"fixture-private-error",
        b"Nexa",
        b"luz",
        str(trial.directory).encode(),
        b'"text"',
        b'"pcm"',
    ):
        assert sentinel not in payload
    assert all(k.encode() not in payload for _, _, k in keys)
    assert [(i, x.size, sha(x)) for i, x in rows] == keys
    monkeypatch.setattr(
        spanish, "SpanishReader", lambda *a: pytest.fail("inference during validation")
    )
    decoded = json.loads(payload)
    assert lab.validate(decoded, rows) == data == decoded


def test_peak_linux_kib_not_rescaled(trial, monkeypatch):
    monkeypatch.setattr(lab, "sys", SimpleNamespace(platform="linux"))
    data = lab.compute(trial.directory, trial.rows)
    assert data["passes"]["forward"]["load"]["peak_rss_kib"] == 1025
    assert data["passes"]["reverse"]["peak_rss_kib"] == 4096


def test_constant_or_one_lsb_is_counted_as_failed_and_never_decoded(trial):
    x = np.zeros(5121, dtype="<f4")
    x[-1] = 1 / 32768
    x.setflags(write=False)
    data = lab.compute(trial.directory, [(15, x)])
    assert trial.calls == [[], []]
    for run in data["passes"].values():
        assert run["failed"] == 1
        (r,) = run["rows"]
        assert r["codes"] is None and r["status"] == "failed" and r["position"] == 15


def test_incomplete_bundle_is_not_timed_as_success(tmp_path):
    with pytest.raises(Invalid, match="rt101b_prepare"):
        lab.compute(tmp_path.resolve(), [(3, _pcm(5400))])


@pytest.mark.parametrize(
    "directory", ["local", Path("relative"), Path("/"), Path("/tmp/../bad")]
)
def test_invalid_directory_rejected_before_reader(trial, directory):
    with pytest.raises(Invalid):
        lab.compute(directory, trial.rows)
    assert not trial.loads


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "tuple",
        "malformed",
        "id_bool",
        "id_low",
        "id_high",
        "order",
        "same_id",
        "too_short",
        "too_long",
        "writable",
        "wrong_type",
        "byteorder",
        "shape",
        "stride",
        "metadata",
        "negative_zero",
        "nonfinite",
        "non_s16",
        "positive_one",
        "too_negative",
        "absent",
    ],
)
def test_validate_full_catalog_before_opening_either_reader(trial, fault):
    rows = trial.rows[:]
    if fault == "empty":
        rows.clear()
    elif fault == "tuple":
        rows = tuple(rows)
    elif fault == "malformed":
        rows[-1] = list(rows[-1])
    elif fault == "order":
        rows.reverse()
    elif fault in ("id_bool", "id_low", "id_high", "same_id"):
        index = {"id_bool": True, "id_low": -1, "id_high": 1536, "same_id": 88}[fault]
        rows[-1] = (index, rows[-1][1])
    elif fault == "absent":
        rows[-1] = (1535, None)
    else:
        x = _pcm(109439).copy()
        if fault == "too_short":
            x = _pcm(5119)
        elif fault == "too_long":
            x = _pcm(109441)
        elif fault == "wrong_type":
            x = x.astype("<f8")
        elif fault == "byteorder":
            x = x.astype(">f4")
        elif fault == "shape":
            x = x.reshape((-1, 1))
        elif fault == "stride":
            x = x[::2]
        elif fault == "metadata":
            x = x.view(np.dtype("<f4", metadata={"field": 1}))
        elif fault != "writable":
            # Also check the last partial frame.
            x[-1] = {
                "negative_zero": -0.0,
                "nonfinite": np.nan,
                "non_s16": 1 / 65536,
                "positive_one": 1,
                "too_negative": -32769 / 32768,
            }[fault]
        if fault != "writable":
            x.setflags(write=False)
        rows[-1] = (1535, x)
    with pytest.raises(Invalid):
        lab.compute(trial.directory, rows)
    assert not trial.loads


@pytest.mark.parametrize(
    "mutation",
    ["base", "shape", "dtype", "write", "last_slot", "remove", "future", "past"],
)
def test_reject_input_change_during_measurement(trial, monkeypatch, mutation):
    rows = trial.rows
    x = rows[0][1].copy()
    x.setflags(write=False)
    rows[0] = (0, x)
    compare = spanish.SpanishReader.compare
    observed = 0

    def change(self, pcm, *, stop):
        nonlocal observed
        value = compare(self, pcm, stop=stop)
        observed += 1
        if observed == 1:
            if mutation == "base":
                x.setflags(write=True)
                x[-1] = 0
                x.setflags(write=False)
            elif mutation == "shape":
                x.shape = (1, x.size)
            elif mutation == "dtype":
                x.dtype = np.uint32
            elif mutation == "write":
                x.setflags(write=True)
            elif mutation == "remove":
                rows.pop()
            elif mutation == "future":
                rows[-1] = (1535, _pcm(109439))
        if observed == 8:
            if mutation == "last_slot":
                rows[0] = (1, x)
            elif mutation == "past":
                rows[-1] = (1535, _pcm(109439))
        return value

    monkeypatch.setattr(spanish.SpanishReader, "compare", change)
    with pytest.raises(Invalid):
        lab.compute(trial.directory, rows)


@pytest.mark.parametrize(
    "bad",
    [
        ("not-a-pair",),
        spanish.Pair(5121, spanish.Marks(2, 0, 1, 2), spanish.Marks(0, 0, 0, 0)),
        spanish.Pair(5120, spanish.Marks(0, 0, 0, 0), spanish.Marks(2, 1, 1, 2)),
        spanish.Pair(5120, spanish.Marks(1, 0, 1, 2), spanish.Marks(0, 0, 0, 0)),
    ],
)
def test_malformed_or_misbound_pair_is_not_an_ordinary_miss(trial, monkeypatch, bad):
    monkeypatch.setattr(
        spanish.SpanishReader, "compare", lambda self, pcm, *, stop: bad
    )
    with pytest.raises(Invalid, match="rt101b_pair"):
        lab.compute(trial.directory, trial.rows)


@pytest.mark.parametrize("method", ["perf_counter_ns", "process_time_ns"])
@pytest.mark.parametrize("duration", [0, -1, 1 << 63])
def test_bad_observed_clocks_abort(trial, method, duration):
    setattr(trial.clocks, method, _ticks([1, duration]).__next__)
    with pytest.raises(Invalid, match="rt101b_clock"):
        lab.compute(trial.directory, trial.rows)


@pytest.mark.parametrize("stage", ["__init__", "prepare", "compare"])
def test_no_diagnostics_or_partial_result_from_raised_native_exception(
    trial, monkeypatch, capsys, stage
):
    def error(*args, **kwargs):
        raise RuntimeError("fixture-private-error")

    monkeypatch.setattr(spanish.SpanishReader, stage, error)
    with pytest.raises(Invalid, match="^rt101b_native$"):
        lab.compute(trial.directory, trial.rows)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "edit",
    [
        lambda data: data.update(schema="previous"),
        lambda data: data.update(n=4.0),
        lambda data: data.update(recipe="another"),
        lambda data: data.update(catalog_sha256="0" * 64),
        lambda data: data.update(synthetic_only=1),
        lambda data: data.update(requires_synthetic_source=1),
        lambda data: data.update(production_authorized_by_report=True),
        lambda data: data.update(rpc_limits_applied=True),
        lambda data: data.update(budget_ns=LIMIT + 1),
        lambda data: data.update(prepare_budget_ns=LIMIT),
        lambda data: data.update(extra="not-a-field"),
        lambda data: data["passes"].pop("reverse"),
        lambda data: data["passes"].update(best={}),
        lambda data: data["passes"]["forward"].update(extra=[]),
        lambda data: data["passes"]["forward"].update(failed=False),
        lambda data: data["passes"]["forward"].update(over_budget=1),
        lambda data: data["passes"]["reverse"].update(at_budget=True),
        lambda data: data["passes"]["forward"]["rows"].pop(),
        lambda data: data["passes"]["reverse"]["rows"].reverse(),
        lambda data: data["passes"]["reverse"]["rows"].append({}),
        lambda data: data["passes"]["reverse"].update(peak_rss_kib=2),
        lambda data: data["passes"]["reverse"]["load"].update(peak_rss_kib=1),
        lambda data: data["passes"]["forward"]["load"].update(cpu_ns=True),
        lambda data: data["passes"]["forward"]["load"].update(wall_ns=-1),
        lambda data: data["passes"]["forward"]["load"].update(extra=1),
    ],
)
def test_validate_rebuilds_population_clocks_and_limits(trial, edit):
    data = lab.compute(trial.directory, trial.rows)
    edit(data)
    with pytest.raises(Invalid):
        lab.validate(data, trial.rows)


@pytest.mark.parametrize(
    "field,value",
    [
        ("position", False),
        ("position", 17),
        ("samples", 5120.0),
        ("samples", 5119),
        ("status", "failed"),
        ("status", "unknown"),
        ("extra", None),
        ("wall_ns", 0),
        ("wall_ns", True),
        ("wall_ns", LIMIT),
        ("cpu_ns", 1 << 63),
        ("cpu_ns", float("nan")),
        ("cpu_ns", 1.0),
        ("codes", None),
        ("codes", tuple(CODES)),
        ("codes", [0] * 7),
        ("codes", [0] * 9),
        ("codes", [2, 0, 1, 2, 2, True, 1, 0]),
        ("codes", [2.0, 0, 1, 2, 2, 0, 1, 0]),
        ("codes", ["2", 0, 1, 2, 2, 0, 1, 0]),
        ("codes", [None, 0, 1, 2, 2, 0, 1, 0]),
        ("codes", [2, 0, 1, 2, 0, 1, 0, 0]),
        ("codes", [2, 1, 1, 2, 0, 0, 0, 0]),
        ("codes", [2, 0, 1, 2, 1, 0, 1, 1]),
        ("codes", [2, 0, 1, 2, 2, 0, 0, 1]),
        ("codes", [2, 0, 4, 1, 2, 0, 2, 1]),
    ],
)
def test_validate_each_observation_and_both_marks(trial, field, value):
    data = lab.compute(trial.directory, trial.rows)
    data["passes"]["forward"]["rows"][0][field] = value
    with pytest.raises(Invalid):
        lab.validate(data, trial.rows)


def test_failure_cannot_carry_empty_marks_and_changed_pcm_cannot_rebind(trial):
    data = lab.compute(trial.directory, trial.rows)
    altered = trial.rows.copy()
    altered[0] = (0, altered[0][1].copy())
    y = altered[0][1]
    y[0] = 0.25
    y.setflags(write=False)
    with pytest.raises(Invalid, match="^rt101b_receipt$"):
        lab.validate(data, altered)
    data["passes"]["forward"]["rows"][2]["codes"] = [0] * 8
    with pytest.raises(Invalid, match="^rt101b_unavailable$"):
        lab.validate(data, trial.rows)


@pytest.mark.parametrize("attr", ["_SPANISH_MAX_S", "_SPANISH_PREPARE_MAX_S"])
def test_refuse_budget_drift_without_changing_service(trial, monkeypatch, attr):
    monkeypatch.setattr(lab.review, attr, 2.0)
    with pytest.raises(Invalid, match="rt101b_recipe"):
        lab.compute(trial.directory, trial.rows)
    assert not trial.loads


def test_full_grid_preserves_every_occurrence_of_identical_pcm(trial):
    x = _pcm(5120)
    rows = [(i, x) for i in range(1536)]
    durations = [LIMIT] * (2 * (1 + len(rows)))
    trial.clocks.perf_counter_ns = _ticks(durations).__next__
    trial.clocks.process_time_ns = _ticks(durations).__next__
    data = lab.compute(trial.directory, rows)
    key = sha(x)
    assert data["catalog_sha256"] == sha(encode([(i, 5120, key) for i in range(1536)]))
    for order, step in (("forward", 1), ("reverse", -1)):
        run = data["passes"][order]
        assert run["at_budget"] == 1536 and run["over_budget"] == run["failed"] == 0
        assert [r["position"] for r in run["rows"]] == list(range(1536))[::step]
    assert [len(calls) for calls in trial.calls] == [1536, 1536]
