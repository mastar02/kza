"""FT69-P. Synthetic immutable waves, a fake decoder and a local Unix socket."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import delivery_phase as phase
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_signal_probe as synthetic
import test_delivery_signal_runs as fixture
import test_delivery_signal_verify as verifier

book = fixture.book
lab = fixture.lab
harness = fixture.harness
ROOT = Path("/synthetic")
NAMES = ("native", "left5", "left160", "left165")
EXTRA = (0, 80, 2560, 2640)
FT64 = fixture.run


def _jobs(views):
    jobs = []
    for i, (key, group) in enumerate(views.items()):
        pivot = i % 4
        jobs.extend((key, name, group[name]) for name in NAMES[pivot:] + NAMES[:pivot])
    return jobs


def _quartet(native, key="guard-0-001-0"):
    return [
        (key, name, np.frombuffer(bytes(4 * n) + native.base, "<f4"))
        for name, n in zip(NAMES, EXTRA, strict=True)
    ]


def _frozen(x):
    return np.frombuffer(x.tobytes(), "<f4")


def test_full_source_seals_axes_and_both_directions(book):
    original = book[-1]
    data = phase.load(ROOT)
    assert all(a is b for a, b in zip(data[:4], book[:4], strict=True))
    views = data[-1]
    assert phase.NAMES == NAMES
    assert list(views) == list(original) and len(views) == 312
    for key, group in views.items():
        assert tuple(group) == NAMES
        native = original[key]["native"]
        assert (
            group["native"] is native and group["left160"] is original[key]["left160"]
        )
        assert sha(native) == data[1][key]["key"]
        for name, n in zip(NAMES, EXTRA, strict=True):
            x = group[name]
            assert x.base == bytes(4 * n) + native.base
            assert x.size % 160 == n % 160
            assert (
                x.flags.c_contiguous and not x.flags.writeable and type(x.base) is bytes
            )
            with pytest.raises(ValueError):
                x.flags.writeable = True
    FT64._waves(book)
    with pytest.raises(Invalid):
        FT64._waves(data)
    identity = verifier._record()[2]
    jobs = _jobs(views)
    assert len(jobs) == 1248
    for order in (jobs, jobs[::-1]):
        record = fixture._mock(order, identity)
        before = encode(record)
        readings, metrics = phase.verify(order, record, identity)
        assert encode(record) == before
        assert list(readings) == list(dict.fromkeys(k for k, _, _ in order))
        assert all(len(r) == 4 for r in readings.values())
        assert [readings[k][name] for k, name, _ in order] == [
            r["read"] for r in record["client"]
        ]
        assert metrics["all"]["n"] == 1248 and metrics["gpu"]["checks"] == 40
        assert all(metrics["by_view"][name]["n"] == 312 for name in NAMES)
        with pytest.raises(Invalid):
            phase.verify(order[::-1], record, identity)


@pytest.mark.parametrize(
    "part", ("cases", "ledger", "baseline", "items", "native", "other", "order")
)
def test_source_drift_even_in_a_discarded_ft64_view_rejects_load(book, part):
    cases, ledger, baseline, items, views = book
    key, other = list(views)[:2]
    if part == "cases":
        cases[key]["split"] = "holdout"
    elif part == "ledger":
        ledger[key]["key"] = ledger[other]["key"]
    elif part == "baseline":
        baseline[key]["i"] += 1
    elif part == "items":
        items[key]["kind"] = 5
    elif part == "order":
        views[key] = views.pop(key)
    else:
        view = "native" if part == "native" else "both320"
        views[key][view] = views[other][view]
    with pytest.raises(Invalid):
        phase.load(ROOT)


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", (False, True))
async def test_serial_transport_and_verification_keep_the_same_rpc_options(
    lab, reverse
):
    x = np.zeros(87 * 1280, dtype="<f4")
    x[0], x[-1] = -1, 32767 / 32768
    jobs = _quartet(_frozen(x)) + _quartet(synthetic._pcm(), "holdout-1-037-0")
    if reverse:
        jobs.reverse()
    original = jobs.copy()
    # Mutating the caller's schedule during warmup must not affect the pass.
    lab.after = lambda n: jobs.clear()
    record = await phase.capture(lab.root, jobs)
    assert not jobs and lab.loads == lab.unloads == 1
    assert len(lab.channels) == 1 and not lab.channels[0].parent.exists()
    assert len(lab.decodes) == len(original) + 1
    assert [d for d, _ in lab.decodes[1:]] == [sha(x) for _, _, x in original]
    assert max(row["samples"] for row in record["client"]) == 114000
    readings, metrics = phase.verify(original, record, record["server"]["identity"])
    assert metrics["all"]["empty"] == 4
    assert all(len(values) == 4 for values in readings.values())
    assert all(
        call["beam_size"] == 5 and call["sample_rate"] == 16000
        for call in record["server"]["calls"]
    )
    assert synthetic.source.SECRET.encode() not in encode(metrics)


@pytest.mark.asyncio
async def test_protocols_never_select_or_widen_each_other(lab):
    legacy = synthetic._jobs(1)
    shared = legacy[:2]
    assert [name for _, name, _ in shared] == ["native", "left160"]
    current = _quartet(legacy[0][2], legacy[0][0])
    identity = verifier._record()[2]
    for jobs in (
        legacy,
        shared,
        current[:3],
        current + [legacy[-1]],
        [*current[:3], current[0]],
    ):
        record = fixture._mock(jobs, identity)
        with pytest.raises(Invalid):
            await phase.capture(lab.root, jobs)
        with pytest.raises(Invalid):
            phase.verify(jobs, record, identity)
    with pytest.raises(Invalid):
        await FT64.probe.capture(lab.root, current)
    with pytest.raises(Invalid):
        FT64.judge.verify(current, fixture._mock(current, identity), identity)
    with pytest.raises(TypeError):
        await FT64.probe.capture(lab.root, current, names=phase.NAMES)
    with pytest.raises(TypeError):
        FT64.judge.verify(current, {}, identity, names=phase.NAMES)
    assert not lab.loads and not lab.checks and not lab.channels
    # Neither validator mutates the original allowlist or sampling budget.
    for jobs in (legacy, shared):
        record = fixture._mock(jobs, identity)
        assert len(FT64.probe._plan(jobs)) == len(jobs)
        assert FT64.judge.verify(jobs, record, identity)[1]["all"]["n"] == len(jobs)
    assert len(FT64.signals.NAMES) == 11 and phase.NAMES == NAMES


@pytest.mark.asyncio
async def test_malformed_jobs_never_start_a_load_even_with_consistent_rpc_hashes(lab):
    identity = verifier._record()[2]
    pcm = synthetic._pcm
    good = _quartet(pcm(level=0.25))
    bad = [_quartet(pcm(n)) for n in (0, 1279, 112000, 88 * 1280)] + [
        _quartet(pcm(level=x)) for x in (-0.0, 1.0, 0.1, np.inf)
    ]
    # Keep geometry and client/server RPC hashes self-consistent. Only the
    # quartet-level checks can detect a different suffix or a nonzero prefix.
    for view, index, value in (
        (1, 0, -0.0),
        (2, 2559, 1 / 32768),
        (3, 2639, -1),
        (1, 80, -0.5),
        (3, -1, 0.0),
    ):
        altered = good.copy()
        k, name, x = altered[view]
        y = x.copy()
        y[index] = value
        altered[view] = (k, name, _frozen(y))
        bad.append(altered)
    for transform in (lambda x: x.copy(), lambda x: x.reshape(-1, 1), lambda x: x[:-1]):
        k, name, x = good[1]
        bad.append([good[0], (k, name, transform(x)), *good[2:]])
    for jobs in bad:
        with pytest.raises(Invalid):
            await phase.capture(lab.root, jobs)
        with pytest.raises(Invalid):
            phase.verify(jobs, fixture._mock(jobs, identity), identity)
    assert not lab.loads and not lab.checks and not lab.channels


def test_calls_cannot_be_reassigned_even_if_the_native_audio_is_identical():
    identity = verifier._record()[2]
    same = synthetic._pcm()
    jobs = _quartet(same) + _quartet(same, "tune-0-121-1")
    record = fixture._mock(jobs, identity)
    readings, metrics = phase.verify(jobs, record, identity)
    assert len(readings) == 2 and metrics["all"]["n"] == 8
    for (key, name, _), r in zip(jobs, record["client"], strict=True):
        assert readings[key][name] == r["read"]
    for section, patch in (
        ("client", dict(id=jobs[-1][0])),
        ("client", dict(view="left5")),
        ("client", dict(samples=1281)),
        ("client", dict(pcm_sha256="a" * 64)),
        ("server", dict(beam_size=1)),
        ("server", dict(index=4)),
        ("server", dict(include_trial_voice=True)),
        ("server", dict(pcm_bytes=1)),
        ("server", dict(avg_logprob=0.0)),
    ):
        changed = deepcopy(record)
        rows = changed["client"] if section == "client" else changed["server"]["calls"]
        rows[0].update(patch)
        with pytest.raises(Invalid):
            phase.verify(jobs, changed, identity)
    with pytest.raises(Invalid):
        phase.verify(jobs, record, identity | {"max_pending": 1})
    with pytest.raises(Invalid):
        phase.verify(
            jobs, record | {"resources": record["resources"] | {"calls": 7}}, identity
        )


def test_protocol_limit_counts_all_cases_and_keeps_ft64_budget():
    zeros = synthetic._pcm()
    phase_jobs = [
        job for i in range(312) for job in _quartet(zeros, f"tune-0-{i:03}-0")
    ]
    assert len(phase._plan(phase_jobs)) == 1248
    with pytest.raises(Invalid):
        phase._plan(phase_jobs + _quartet(zeros))
    assert len(FT64.probe._plan(synthetic._jobs(312))) == 3432


@pytest.mark.asyncio
async def test_failure_after_warmup_returns_no_partial_quartet(lab):
    lab.after = lambda n: setattr(lab, "fail", "decode")
    with pytest.raises(Invalid) as exc:
        await phase.capture(lab.root, _quartet(synthetic._pcm()))
    assert lab.loads == lab.unloads == 1 and len(lab.decodes) == 2
    assert not lab.channels[0].parent.exists()
    assert synthetic.source.SECRET not in str(exc.value)
