"""WN15-R. Synthetic memory-only publications and the actual WN13 loop with a double."""

from dataclasses import dataclass, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from literal_complement import Bank, Wave
import literal_complement_run as lab
import private_literal_run as direct

F = 1280
MARKER = "synthetic marker that must never reach a receipt"
DURATIONS = (900_000_000, 1_600_000_000, 1_600_000_001)


@dataclass(frozen=True)
class Reading:
    samples: int
    label: int
    band: int


def _samples(n, value):
    x = np.full(n, value, dtype="<f4")
    return np.frombuffer(x.tobytes(), "<f4")


def _bank():
    # Two different windows of 4F. Others are above/below the duration
    # range or the longest aligned size in range. One occurs only in reverse.
    parts = [_samples(n * F, j / 32768) for j, n in enumerate((3, 4, 4, 87, 88))]
    parts.sort(key=sha)
    slots = [(sha(x), len(x)) for x in parts]
    forward = [
        Wave(
            3 * k,
            None,
            False,
            True,
            "partial" if k == 1 else "complete",
            k == 2,
            n,
            pin,
            MARKER if k else "",
            k,
        )
        for k, (pin, n) in enumerate(slots)
    ]
    absent = Wave(18, None, False, True, "unpublished", False, 0, None, None, None)
    forward.append(absent)
    reverse = forward.copy()
    reverse[-1] = replace(reverse[0], index=18)
    forward[-2] = replace(
        absent, index=12, samples=4301, status="unlocated", pcm_sha256="a" * 64
    )
    return Bank(forward, reverse, slots, parts, "b" * 64)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank = _bank()
    labreader = lab.reader
    eligible = [k for k, (_, n) in enumerate(bank.slots) if 5120 <= n <= 112000]
    s = SimpleNamespace(
        root=root,
        bank=bank,
        runs=[],
        eligible=eligible,
        runtime=dict(labreader.RUNTIME),
        answers=dict(zip(eligible, [(0, 0), (1, 3), (4, 1)], strict=True)),
        paths=[root / f"wn15-reads6-{i}.json" for i in (1, 2)],
    )

    class Probe:
        def __init__(self, folder):
            assert folder == root / "assets" / "char"
            s.runs.append([])

        def evaluate(self, x, *, stop):
            assert stop() is False and not x.flags.writeable
            k = bank.slots.index((sha(x), len(x)))
            s.runs[-1].append(k)
            return Reading(len(x), *s.answers[k])

    s.ml = SimpleNamespace(
        LiteralProbe=Probe,
        LiteralReading=Reading,
        _MIN=5120,
        _MAX=112000,
        _MODEL=labreader.CHAR["model_int8.onnx"],
        _TOKENS=labreader.CHAR["vocab.json"],
    )
    monkeypatch.setattr(direct, "_worker", lambda: (s.ml, s.runtime))
    wall = iter([n for d in DURATIONS for n in (0, d)] * 3)
    cpu = iter([n for d in DURATIONS for n in (0, d + 1)] * 3)
    monkeypatch.setattr(
        labreader,
        "time",
        SimpleNamespace(
            perf_counter_ns=lambda: next(wall), process_time_ns=lambda: next(cpu)
        ),
    )
    cost = iter([(1, 1, 8300), (5_000_000_001, 5_000_000_001, 9200)] * 3)
    monkeypatch.setattr(lab, "_clock", lambda: next(cost))
    return s


def _pair(s):
    return [lab.produce(s.root, s.bank, i) for i in (1, 2)]


def _verify(s, pins):
    return lab.verified(s.root, s.bank, pins, producer=lab.source())


def _forbid(*args, **kwargs):
    pytest.fail("receipt validation must not launch the worker, Git or extraction")


def test_pins_of_the_unchanged_reader():
    # Plan at 9e20afe7, worker and CPU runtime from the frozen WN13-R reader.
    assert (
        lab.PLAN == "2e2c82f6b14f79b5e2e3c14ce127108eb8cbfb11ebfaa46d5890e30b24df0366"
    )
    assert (
        lab.exp.digest(lab.reader.LAB / "literal_delivery_run.py")
        == "ddda60c8fa4ee8a10f7eb389eaffbdecc9a42b08c0d75ba29b39041157dc818a"
    )
    assert (
        lab.reader.DIRECT
        == sha(encode(direct._source()))
        == "90c2b40115a3e119009b4307527fcce63fce377ca4b392857381373ae817386b"
    )
    assert lab.reader.RUNTIME == dict(
        ort="1.32.0",
        numpy="2.5.5",
        python="3.13.18",
        provider="CPUExecutionProvider",
        intra=2,
        inter=1,
    )
    assert lab.reader.CHAR == {
        "model_int8.onnx": (
            355016210,
            "1eb8a34dd7373b48b57c924db5c5a54c3bbf58f5cc8e9cf2631820e01e393244",
        ),
        "vocab.json": (
            465,
            "f73651195659898d08dbeda085d13b249701b83a6731a96213597457cf6cf53f",
        ),
    }
    assert len(lab.source()) == 64


def test_two_passes_exact_budget_and_no_speech_on_disk(sample, monkeypatch):
    s = sample
    pins = _pair(s)
    assert s.runs == [s.eligible, s.eligible[::-1]]
    assert set(s.root.iterdir()) == set(s.paths)
    for path, pin, order in zip(s.paths, pins, s.runs, strict=True):
        raw = path.read_bytes()
        r = json.loads(raw)
        assert (
            sha(raw) == pin
            and encode(r) == raw
            and path.stat().st_mode & 0o777 == 0o600
        )
        assert MARKER.encode() not in raw
        assert r["identity"]["producer"] == lab.source()
        assert r["identity"]["bank"] == s.bank.seal
        assert r["counts"] == dict(
            slots=5,
            eligible=3,
            too_short=1,
            too_long=1,
            by_label=[1, 1, 0, 0, 1],
            by_band=[1, 1, 0, 1],
        )
        assert r["cold_slot"] == order[0] and r["cold_ns"] == DURATIONS[0]
        assert (
            r["cold_cpu_ns"] == DURATIONS[0] + 1
            and r["cold_includes_preparation"] is True
        )
        assert r["total"] == dict(
            ms=dict(n=3, p50=1600.0, p95=1600.0, p99=1600.0),
            maximum_ns=DURATIONS[2],
            over_900=2,
            at_least_900=3,
            over_1600=1,
            at_least_1600=2,
        )
        assert r["warm"]["ms"]["n"] == 2 and r["warm"]["at_least_900"] == 2
        assert r["process"] == dict(
            elapsed_ns=5_000_000_000,
            cpu_ns=5_000_000_000,
            rss_before_kib=8300,
            rss_kib=9200,
        )
        for k, key, n, vote, elapsed, cpu in r["rows"]:
            assert (key, n) == s.bank.slots[k]
            if k not in order:
                assert vote is elapsed is cpu is None
            else:
                assert (
                    vote == list(s.answers[k])
                    and elapsed == DURATIONS[order.index(k)]
                    and cpu == elapsed + 1
                )
    monkeypatch.setattr(lab.exp, "source", _forbid)
    monkeypatch.setattr(direct, "_worker", _forbid)
    monkeypatch.setattr(direct, "_source", _forbid)
    monkeypatch.setattr(lab.reader, "_run", _forbid)
    expected = [s.answers.get(k) for k in range(len(s.bank.slots))]
    assert _verify(s, tuple(pins)) == (expected, expected)
    with pytest.raises(Invalid, match="wn15r_new"):
        lab.produce(s.root, s.bank, 1)


def test_keep_two_different_votes_including_abstention(sample):
    s = sample
    p1 = lab.produce(s.root, s.bank, 1)
    s.answers[s.eligible[0]] = (3, 2)
    p2 = lab.produce(s.root, s.bank, 2)
    a, b = _verify(s, [p1, p2])
    assert [(x, y) for x, y in zip(a, b, strict=True) if x != y] == [((0, 0), (3, 2))]


def test_no_unique_windows_has_no_reader_calls(sample):
    s = sample
    s.bank = Bank([s.bank.forward[-1]], [s.bank.forward[-1]], [], [], "c" * 64)
    assert _verify(s, _pair(s)) == ([], [])
    assert s.runs == [[], []]
    report = json.loads((s.root / "wn15-reads1-1.json").read_bytes())
    assert report["cold_slot"] is report["cold_ns"] is None
    assert report["total"]["ms"]["n"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        "swap",
        "same_length",
        "orphan",
        "unlocated",
        "unpublished",
        "negative",
        "boolean",
        "asymmetric",
        "out_of_bank",
        "invalid_expected",
        "reorder",
        "mutable",
        "nan",
        "negative_zero",
        "half_lsb",
    ],
)
def test_bad_windows_never_reach_worker(sample, bad):
    s = sample
    bank = s.bank
    a, b = [i for i, (_, n) in enumerate(bank.slots) if n == 4 * F]
    if bad == "swap":
        bank.slots.reverse()
        bank.pcm.reverse()
    elif bad == "same_length":
        bank.pcm[a], bank.pcm[b] = bank.pcm[b], bank.pcm[a]
    elif bad == "orphan":
        bank.reverse[-2] = bank.forward[-2]
    elif bad == "unlocated":
        bank.forward[-2] = replace(bank.forward[-2], slot=0)
    elif bad == "unpublished":
        bank.forward[-1] = replace(bank.forward[-1], first="")
    elif bad in ("negative", "boolean"):
        bank.reverse[0] = replace(
            bank.reverse[0], slot=-1 if bad == "negative" else False
        )
    elif bad == "asymmetric":
        bank.reverse[0] = replace(bank.reverse[0], index=1)
    elif bad == "out_of_bank":
        for order in (bank.forward, bank.reverse):
            order[-1] = replace(order[-1], index=1204)
    elif bad == "invalid_expected":
        for order in (bank.forward, bank.reverse):
            order[0] = replace(order[0], expected="other")
    elif bad == "reorder":
        bank.forward.reverse()
        bank.reverse.reverse()
    elif bad == "mutable":
        bank.pcm[a] = bank.pcm[a].copy()
    else:
        x = _samples(
            4 * F, dict(nan=np.nan, negative_zero=-0.0, half_lsb=0.5 / 32768)[bad]
        )
        w = replace(bank.reverse[0], samples=len(x), pcm_sha256=sha(x), slot=0)
        s.bank = Bank([w], [w], [(sha(x), len(x))], [x], "d" * 64)
    with pytest.raises(Invalid):
        lab.produce(s.root, s.bank, 1)
    assert not s.runs and not any(s.root.iterdir())


@pytest.mark.parametrize(
    "bad",
    [
        "weights",
        "runtime",
        "bad_vote",
        "changed_slot",
        "late_source",
        "size",
        "root",
        "replica",
    ],
)
def test_production_fails_closed(sample, bad, monkeypatch):
    s = sample
    if bad == "weights":
        s.ml._MODEL = (1, "f" * 64)
    elif bad == "runtime":
        s.runtime["intra"] = True
    elif bad == "bad_vote":
        s.answers[s.eligible[0]] = (0, 1)
    elif bad in ("changed_slot", "late_source"):
        run = lab.reader._run

        def change(*args):
            result = run(*args)
            if bad == "late_source":
                monkeypatch.setattr(lab, "source", lambda: "e" * 64)
            else:
                s.bank.pcm[0] = s.bank.pcm[1]
            return result

        monkeypatch.setattr(lab.reader, "_run", change)
    elif bad == "size":
        monkeypatch.setattr(lab.store, "LIMIT", 10)
    elif bad == "root":
        s.root.chmod(0o755)
    with pytest.raises(Invalid):
        lab.produce(s.root, s.bank, True if bad == "replica" else 1)
    assert not any(s.root.iterdir())


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ("swap", "wn15r_order"),
        ("rss", "wn15r_measurement"),
        ("timer", "wn15r_timer"),
        ("cpu", "wn15r_time"),
        ("wall", "wn15r_time"),
        ("ineligible", "wn15r_excluded"),
        ("vote", "wn13r_vote"),
        ("duration", "wn15r_order"),
        ("extra", "wn15r_rebuild"),
        ("summary", "wn15r_rebuild"),
        ("runtime", "wn15r_rebuild"),
        ("worker", "wn15r_rebuild"),
        ("missing", "wn15r_record"),
        ("semantic", "wn15r_rebuild"),
    ],
)
def test_rehashed_mutations_rejected_with_specific_cause(sample, bad, reason):
    s = sample
    pins = _pair(s)
    data = json.loads(s.paths[0].read_bytes())
    rows = data["rows"]
    k = s.eligible[0]
    if bad == "swap":
        rows.reverse()
    elif bad == "rss":
        data["process"]["rss_kib"] = 8299
    elif bad == "timer":
        rows[k][4] = True
    elif bad in ("cpu", "wall"):
        data["process"]["cpu_ns" if bad == "cpu" else "elapsed_ns"] = 1
    elif bad == "ineligible":
        next(r for r in rows if r[3] is None)[3] = [0, 0]
    elif bad == "vote":
        rows[k][3] = [False, 0]
    elif bad == "duration":
        rows[k][2] += 1
    elif bad == "extra":
        data["transcript"] = MARKER
    elif bad == "summary":
        data["warm"]["over_1600"] = 0
    elif bad == "runtime":
        data["identity"]["runtime"]["provider"] = "other"
    elif bad == "worker":
        data["identity"]["worker_source"] = "a" * 64
    elif bad == "missing":
        del data["process"]
    elif bad == "semantic":
        data["semantic_sha256"] = "0" * 64
    raw = encode(data)
    s.paths[0].write_bytes(raw)
    pins[0] = sha(raw)
    with pytest.raises(Invalid, match=reason):
        _verify(s, pins)


def test_wrong_seals_wave_drift_and_producer(sample):
    s = sample
    pins = _pair(s)
    for bad in (pins[::-1], pins[:1], pins[:1] * 2, ["z" * 64, pins[1]]):
        with pytest.raises(Invalid):
            _verify(s, bad)
    with pytest.raises(Invalid, match="wn15r_producer"):
        lab.verified(s.root, s.bank, pins, producer="d" * 64)
    original = s.bank
    s.bank = replace(original, seal="c" * 64)
    with pytest.raises(Invalid, match="wn15r_rebuild"):
        _verify(s, pins)
    s.bank = original
    s.bank.forward[0] = replace(s.bank.forward[0], first="alternate")
    with pytest.raises(Invalid, match="wn15r_rebuild"):
        _verify(s, pins)


@pytest.mark.parametrize("target", ["receipt", "observation", "pcm"])
def test_both_receipts_and_bank_remain_bound_until_return(sample, monkeypatch, target):
    s = sample
    pins = _pair(s)
    locked = lab.store.locked
    reads = []

    def racing_read(path, pin):
        raw = locked(path, pin)
        reads.append(path)
        if len(reads) == 2:
            if target == "receipt":
                s.paths[0].write_bytes(b"{}\n")
            elif target == "observation":
                s.bank.reverse[0] = replace(
                    s.bank.reverse[0], cut=not s.bank.reverse[0].cut
                )
            else:
                s.bank.pcm[0] = s.bank.pcm[1]
        return raw

    monkeypatch.setattr(lab.store, "locked", racing_read)
    with pytest.raises(
        Invalid,
        match={
            "receipt": "ac7_seal",
            "observation": "wn15r_replaced",
            "pcm": "wn15r_pcm",
        }[target],
    ):
        _verify(s, pins)
    assert reads[:2] == s.paths


def test_reject_a_forged_slot_map_even_when_each_signal_and_vote_is_valid(sample):
    s = sample
    pins = _pair(s)
    a, b = [i for i, (_, n) in enumerate(s.bank.slots) if n == 4 * F]
    for k, other in ((a, b), (b, a)):
        s.bank.reverse[k] = replace(
            s.bank.reverse[k], slot=other, pcm_sha256=s.bank.slots[other][0]
        )
    with pytest.raises(Invalid, match="wn15r_rebuild"):
        _verify(s, pins)
