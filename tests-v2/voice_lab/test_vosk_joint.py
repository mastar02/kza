"""Synthetic VK664 checks, including vetoes before publication of a report."""

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import vosk_prefix as vk


@contextmanager
def _closed(code, *hidden):
    """Check the public exception and the chain Python actually displays."""
    with pytest.raises(Invalid) as caught:
        yield
    error = caught.value
    assert error.args == (code,)
    assert error.__cause__ is None
    assert error.__context__ is None or error.__suppress_context__
    shown = "".join(traceback.format_exception(error))
    assert code in shown
    assert all(str(detail) not in shown for detail in ("native-detail", *hidden))


def _wave(n):
    return np.frombuffer(bytes(n * 1280 * 4), "<f4")


class Pair:
    gate = 0.9

    def __init__(self, first):
        self.first = first
        self.ticks = []
        self.matched = 0

    def start(self):
        self.ticks.append(0)

        def step(frame):
            assert frame.size == 1280
            self.ticks[-1] += 1
            return 0.9 if self.ticks[-1] == self.first else 0.1

        return step

    def verify(self, pcm, hit):
        assert self.ticks[-1] * 1280 == len(pcm)
        assert self.first == hit
        self.matched += 1


class Fake:
    def __init__(self, final):
        self.final = final
        self.tick = 0

    def AcceptWaveform(self, raw):
        self.tick += 1
        return self.tick == self.final

    def PartialResult(self):
        assert self.tick != self.final
        return json.dumps({"partial": "ne exa" if self.tick >= 14 else ""})

    def Result(self):
        assert self.tick == self.final
        return json.dumps({"text": "mesa"})


@pytest.mark.parametrize(
    "p12, final, hit, n, joint",
    [
        (None, 1, None, 1, 18),
        (12, 1, None, 1, 12),
        (12, 15, None, 15, 12),
        (None, None, 15, 15, 15),
        (12, None, 15, 15, 12),
        (15, None, 15, 15, 15),
        (18, None, 15, 15, 15),
    ],
)
def test_one_shared_clock_until_first_hit_and_complete_isolated_readers(
    monkeypatch, p12, final, hit, n, joint
):
    # Make creation dominate both first ticks, not every frame.
    now = 0

    def clock():
        nonlocal now
        now += 1
        return now

    def factory():
        nonlocal now
        now += 50_000_000
        return Fake(final)

    monkeypatch.setattr(vk, "perf_counter_ns", clock)
    pair = Pair(p12)
    probe = vk.Observer(factory, "strict", pair)
    for _ in range(2):
        assert probe(_wave(18)) == hit
    assert pair.ticks == [18, 18] and pair.matched == 2
    times = probe.timing(2)
    for label, count in (
        ("p12_after_union_ns", 18 - joint),
        ("vosk_after_union_ns", max(0, n - joint)),
    ):
        if count:
            assert times[label]["n"] == count * 2
            assert times[label]["max"] < 50_000_000
        else:
            assert times[label] is None
    for key, count in [("create_ns", 1), ("advance_ns", n), ("union_ns", joint)]:
        assert times[key]["n"] == count * 2
        assert times[key]["max"] >= 50_000_000
        if count > 1:
            assert times[key]["p50"] < 50_000_000


def test_union_pays_both_steps_through_vosk_hit_and_stops_before_later_p12_hit(
    monkeypatch,
):
    # Time only actual work in the doubles. Tick 15 costs exactly the budget
    # with P12 included. Its three later steps and the control scan are dearer.
    now = 0
    ms = 1_000_000

    def spend(cost):
        nonlocal now
        now += cost * ms

    class TimedDecoder(Fake):
        def AcceptWaveform(self, raw):
            result = super().AcceptWaveform(raw)
            spend(5 if self.tick == 15 else 2)
            return result

    def factory():
        spend(11)
        return TimedDecoder(None)

    class TimedPair(Pair):
        def start(self):
            spend(7)
            step = super().start()

            def timed(frame):
                value = step(frame)
                tick = self.ticks[-1]
                spend(3 if tick < 15 else 75 if tick == 15 else 90)
                return value

            return timed

        def verify(self, pcm, hit):
            spend(900)
            super().verify(pcm, hit)

    monkeypatch.setattr(vk, "perf_counter_ns", lambda: now)
    monkeypatch.setattr(vk, "process_time_ns", lambda: now)
    pair = TimedPair(18)
    probe = vk.Observer(factory, "strict", pair)
    assert probe(_wave(18)) == 15
    assert pair.ticks == [18] and pair.matched == 1
    assert probe.advance_ns == [13 * ms, *([2 * ms] * 13), 5 * ms]
    assert probe.combined_ns == [23 * ms, *([5 * ms] * 13), 80 * ms]
    times = probe.timing(1)
    assert times["first_ns"]["p99"] == 13 * ms
    assert times["first_union_ns"]["p99"] == 23 * ms
    assert times["union_ns"]["overdue"] == 1
    assert times["union_ns"]["p99"] == 80 * ms
    assert times["vosk_after_union_ns"] is None
    assert times["p12_after_union_ns"] == vk._quantiles([90 * ms] * 3)
    assert times["readers_cpu_ns"] == (23 + 13 * 5 + 80 + 3 * 90) * ms


def test_mismatch_against_reference_aborts():
    check = vk._CrossCheck.__new__(vk._CrossCheck)
    check.scan = lambda *_: {"first": 12}
    check.stream = lambda _pcm: []
    check.head = object()
    check.verify(_wave(12), 12)
    with pytest.raises(Invalid, match="vk664_parity"):
        check.verify(_wave(12), None)


def test_time_quantiles_use_nearest_rank_and_keep_rare_stalls():
    assert vk._quantiles(list(range(100, 0, -1))) == dict(
        n=100, p50=50, p95=95, p99=99, max=100, overdue=0
    )
    assert vk._quantiles([5, 6, 7])["p99"] == 7
    with pytest.raises(Invalid):
        vk._quantiles([0])
    with pytest.raises(Invalid):
        vk.Observer(lambda: Fake(None), "broad").timing(1)


def _pass():
    return {
        "groups": {
            name: {"blockers": {"segmental": [], "union": []}} for name in vk.BANKS
        },
        "cost": {
            name: {key: {"p99": 79_999_999} for key in vk.CLOCKS} for name in vk.BANKS
        },
    }


def test_first_frame_overdue_count_does_not_replace_the_p99_veto():
    a, b = _pass(), _pass()
    times = b["cost"]["hf2"]
    samples = [80_000_000] + [79_999_999] * 99
    times["first_union_ns"] = q = vk._quantiles(samples)
    assert q["p99"] == 79_999_999 and q["overdue"] == 1
    assert vk._compare(a, b)["discard_mode"] is False
    samples[-1] += 1
    times["first_union_ns"] = q = vk._quantiles(samples)
    assert q["p99"] == 80_000_000 and q["overdue"] == 2
    report = vk._compare(a, b)
    assert report["discard_mode"] is True
    assert report["discard"] == {"segmental": False, "union": True}


@pytest.mark.parametrize("bank", vk.BANKS)
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("mode", vk.CLOCKS)
def test_either_order_can_block_by_clock_and_union_has_its_own_budget(
    bank, index, mode
):
    pair = [_pass(), _pass()]
    assert not any(vk._compare(*pair)["discard"].values())
    pair[index]["cost"][bank][mode]["p99"] += 1
    score = vk._compare(*pair)
    assert score["identical"] is True and score["slow"][mode] is True
    assert score["discard_mode"] is True
    assert score["discard"] == {
        "segmental": mode in ("advance_ns", "first_ns"),
        "union": True,
    }


@pytest.mark.parametrize("arm", ["segmental", "union"])
def test_disagreement_vetoes_both_and_a_shared_veto_only_its_arm(arm):
    a, b = _pass(), _pass()
    b["groups"]["hf2"]["blockers"][arm].append("new_control")
    assert all(vk._compare(a, b)["discard"].values())
    a["groups"]["hf2"]["blockers"][arm].append("new_control")
    discard = vk._compare(a, b)["discard"]
    assert discard[arm] is True and sum(discard.values()) == 1
    assert vk._compare(a, b)["discard_mode"] is True
    del b["groups"]["wn4"]
    with pytest.raises(Invalid, match="vk658_banks"):
        vk._compare(a, b)


def test_abba_and_unchanged_inputs_required_before_report(monkeypatch):
    calls = []
    source = iter(({}, {"grammar": "changed"}))

    def visit(root, mode, reverse):
        calls.append((mode, reverse))
        return _pass()

    monkeypatch.setattr(vk, "_assets", lambda _: next(source))
    monkeypatch.setattr(vk, "_pass", visit)
    with pytest.raises(Invalid, match="vk658_changed"):
        vk.run(Path("/unused"))
    assert calls == [
        ("strict", False),
        ("broad", False),
        ("broad", True),
        ("strict", True),
    ]


@pytest.mark.parametrize(
    "problem, code, public",
    [
        (Invalid("vk664_parity"), 2, "vk664_parity"),
        (Invalid("vk663_frame"), 2, "vk663_frame"),
        (Invalid("vk663_models"), 2, "vk663_models"),
        (Invalid("vk658_archive"), 2, "vk658_archive"),
        (Invalid("vk658_unknown"), 2, "vk658_invalid"),
        (Invalid("vk658_archive\ninternal-data"), 2, "vk658_invalid"),
        (Invalid(), 2, "vk658_invalid"),
        (Invalid(["not a string"]), 2, "vk658_invalid"),
        (OSError("internal-data"), 3, "vk658_unavailable"),
        (KeyboardInterrupt(), 130, ""),
    ],
)
def test_fixed_diagnostics_only(monkeypatch, capsys, problem, code, public):
    def fail(_):
        raise problem

    monkeypatch.setattr(vk, "run", fail)
    assert vk.main(["/unused"]) == code
    result = capsys.readouterr()
    assert result == ("", public + "\n" if public else "")


@pytest.mark.parametrize(
    "stage,code",
    [
        ("factory", "vk658_decoder"),
        ("Result", "vk658_decoder"),
        ("PartialResult", "vk658_decoder"),
        ("start", "vk663_frame"),
        ("unknown", "vk658_invalid"),
    ],
)
def test_observer_closes_native_failures_and_unlisted_codes(monkeypatch, stage, code):
    pair = Pair(None)
    decoder = Fake(1 if stage == "Result" else None)
    calls = []

    def fail(*args):
        calls.append(stage)
        if stage == "unknown":
            raise Invalid("vk658_unknown")
        raise RuntimeError("native-detail")

    if stage == "unknown":
        monkeypatch.setattr(vk, "_tokens", fail)
    elif stage == "start":
        pair.start = fail
    elif stage != "factory":
        setattr(decoder, stage, fail)
    probe = vk.Observer(fail if stage == "factory" else lambda: decoder, "strict", pair)
    with _closed(code, "vk658_unknown"):
        probe(_wave(12))
    assert calls == [stage] and probe.failure == code
    assert probe.aborted and not pair.matched


@pytest.mark.parametrize(
    "stage", ["SetLogLevel", "Model", "dictionary", "Nexa", "[unk]"]
)
def test_pass_fails_before_opening_readers(monkeypatch, tmp_path, stage):
    calls = []

    def visit(name):
        calls.append(name)
        if stage == name:
            raise RuntimeError("native-detail", tmp_path)

    def lookup(word):
        visit("dictionary")
        if word == stage:
            # Admit a forbidden name or remove a required grammar token.
            return 0 if word == "Nexa" else -1
        return 0 if word in vk.WORDS else -1

    def model(_):
        visit("Model")
        return SimpleNamespace(vosk_model_find_word=lookup)

    vosk = SimpleNamespace(SetLogLevel=lambda _: visit("SetLogLevel"), Model=model)
    monkeypatch.setitem(sys.modules, "vosk", vosk)
    monkeypatch.setattr(vk, "_CrossCheck", lambda _: pytest.fail("unexpected P12 load"))
    order = ["SetLogLevel", "Model", "dictionary"]
    code = "vk658_model" if stage in order[:2] else "vk658_dictionary"
    with _closed(code, tmp_path):
        vk._pass(tmp_path, "strict", False)
    if stage in order:
        assert calls == order[: order.index(stage) + 1]
    else:
        assert calls[:3] == order


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CPU trial")
def test_unbound_trial_rejected_before_model_enumeration(monkeypatch):
    import importlib.metadata
    import importlib.util
    import segmental_transfer

    monkeypatch.setattr(vk.os, "sched_getaffinity", lambda _: {0, 1})
    monkeypatch.setattr(segmental_transfer, "_scope", lambda _: {})
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda _: type("Spec", (), {"origin": "/unused"})
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.3.45")
    with pytest.raises(Invalid, match="vk658_setup"):
        vk._assets(Path("/unused"))


def test_budget_separates_startup_from_steady_frames(monkeypatch):
    # First tick exceeds 80 ms only when both readers are included.
    # A long tail of cheap P12 steps hides it from the pooled p99.
    now = 0

    def spend(n):
        nonlocal now
        now += n

    def factory():
        spend(74_000_000)
        return Fake(final=1)

    class Timed(Pair):
        def start(self):
            spend(5_000_000)
            score = super().start()

            def tick(frame):
                spend(1_000_000)
                return score(frame)

            return tick

        def verify(self, pcm, hit):
            spend(900_000_000)
            return super().verify(pcm, hit)

    def clock():
        spend(100)
        return now

    monkeypatch.setattr(vk, "perf_counter_ns", clock)
    probe = vk.Observer(factory, "strict", Timed(None))
    assert probe(_wave(200)) is None
    times = probe.timing(1)
    assert times["advance_ns"]["n"] == times["first_ns"]["n"] == 1
    assert 74_000_000 <= times["first_ns"]["max"] < 75_000_000
    assert 80_000_000 <= times["first_union_ns"]["p99"] < 81_000_000
    assert times["union_ns"]["n"] == 200 and times["union_ns"]["overdue"] == 1
    assert times["union_ns"]["p99"] < 1_100_000
    assert times["first_union_ns"]["max"] == times["union_ns"]["max"]


def test_a_failed_wave_cannot_contribute_partial_measurements():
    pair = Pair(12)
    probe = vk.Observer(lambda: Fake(1), "broad", pair)
    pcm = _wave(18).copy()
    pcm[-1] = np.nan
    pcm.flags.writeable = False
    with pytest.raises(Invalid, match="vk658_amplitude"):
        probe(pcm)
    with pytest.raises(Invalid, match="vk663_aborted"):
        probe(_wave(18))
    with pytest.raises(Invalid, match="vk658_coverage"):
        probe.timing(1)
    assert not pair.matched
