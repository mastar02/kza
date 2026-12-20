"""Synthetic CPU doubles for the variable-length WLA6 contract."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_whisper_lateral_decode as toy
import whisper_edges_decode as w
import whisper_lateral_decode as prior

KEYS = [sha(encode(i)) for i in range(4280)]
PINS = [sha(encode(["matrix", i])) for i in range(521)]
LEXICON = (SimpleNamespace(decode=toy.text), toy.SKIP, toy.BEGIN)


class Net(toy.Net):
    """Keep WLA3's real greedy loop, with a slot-sized input double."""

    def hidden(self, folder, pins, indices):
        assert folder is None
        (i,) = indices
        self.loaded.append(i)
        self.ns += 10_000
        return np.array([i], np.float32).view(toy.Tensor)


def run(module, n, monkeypatch):
    net = Net()
    clock = SimpleNamespace(
        perf_counter_ns=lambda: net.ns, process_time_ns=lambda: 2 * net.ns
    )
    monkeypatch.setattr(module, "time", clock)
    ledger, resources = module.predict(net, None, PINS[:n], KEYS[:n], toy.ADAPTERS)
    forward = [(i, a) for i in range(n) for a in toy.ARMS]
    assert net.started == forward + forward[::-1]
    assert net.loaded == list(range(n)) + list(reversed(range(n)))
    assert net.restored == [toy.STATES[a] for _, a in net.started] + [b"initial"]
    assert net.raw == b"initial" and net.adapter.active is False
    assert resources["wall_ns"] == net.ns and resources["cpu_ns"] == net.ns * 2
    assert resources.pop("peak_rss_kib") > 0
    assert ledger == b"".join(map(encode, toy.slots(n)))
    return ledger, resources, module.decode(ledger, KEYS[:n], *LEXICON)


def test_identical_521_slot_wla3_tape_costs_and_readings(monkeypatch):
    assert run(w, 521, monkeypatch) == run(prior, 521, monkeypatch)
    assert prior.COUNT == 521


def test_recipe_drift_refused_before_first_read(monkeypatch):
    net = Net()
    monkeypatch.setattr(w.model, "RANK", w.model.RANK + 1)
    with pytest.raises(Invalid, match="wla6_recipe"):
        w.predict(net, None, PINS[:1], KEYS[:1], toy.ADAPTERS)
    assert not net.loaded


def test_cleanup_restores_masks_even_on_failed_tensor_restore(monkeypatch):
    net = Net()
    old = net.begin
    restore = net.adapter.restore

    def fail_last(torch, raw):
        if raw == b"initial" and len(net.started) == 6:
            net.begin = ()
            raise RuntimeError("restore")
        restore(torch, raw)

    monkeypatch.setattr(net.adapter, "restore", fail_last)
    with pytest.raises(RuntimeError, match="restore"):
        w.predict(net, None, PINS[:1], KEYS[:1], toy.ADAPTERS)
    assert net.begin is old


@pytest.mark.parametrize("n", [1, 2, 7, 8])
def test_complete_unshifted_cache_and_exact_reverse(n, monkeypatch):
    body, _, (rows, metrics) = run(w, n, monkeypatch)
    assert rows["forward"] == rows["reverse"]
    assert metrics["rows"] == n * 6 and metrics["signals"] == n
    assert metrics["blocked_by"] == [] and metrics["ledger"] == sha(body)
    assert all(len(v) == n for v in rows["forward"].values())
    assert b"synthetic" not in encode(metrics)


def test_largest_inventory_with_maximum_clocks_and_token_budget():
    keys = KEYS[:4279]
    first = [(i, a) for i in range(len(keys)) for a in toy.ARMS]
    ticks = (1 << 63) - 1
    body = b"".join(
        prior._line(order, i, keys[i], arm, [toy.EOS - 1] * 48, ticks, ticks)
        for order, slots in (("forward", first), ("reverse", reversed(first)))
        for i, arm in slots
    )
    assert len(body) <= 16 << 20
    rows, metrics = w.decode(body, keys, *LEXICON)
    assert rows["reverse"]["base"][-1] == ("synthetic-50256", False)
    assert metrics["blocked_by"] == ["token_limit"]
    assert metrics["rows"] == 25674
    assert metrics["cost"]["reverse"]["wla2"]["limit"] == 4279


@pytest.mark.parametrize(
    "bad",
    [
        dict(keys=[], pins=[]),
        dict(keys=KEYS, pins=[PINS[0]] * 4280),
        dict(keys=tuple(KEYS[:2])),
        dict(keys=[KEYS[0]] * 2),
        dict(keys=[KEYS[0].upper(), KEYS[1]]),
        dict(pins=PINS[:1]),
        dict(pins=(PINS[0], PINS[1])),
        dict(pins=[PINS[0], "x" * 64]),
        dict(adapters=dict(wla1=b"same", wla2=b"same")),
        dict(adapters=dict(wla1=b"a", wla2=b"")),
        dict(adapters=dict(wla1=b"a", wla2=bytearray(b"b"))),
        dict(adapters=toy.STATES),
    ],
)
def test_inventory_is_rejected_before_first_load(bad):
    net = Net()
    args = dict(keys=KEYS[:2], pins=PINS[:2], adapters=toy.ADAPTERS)
    with pytest.raises(Invalid):
        w.predict(net, None, **(args | bad))
    assert not net.loaded and not net.started and not net.restored


@pytest.mark.parametrize("mode", ["order", "pins", "matrix", "load"])
def test_load_faults_including_second_pass_restore_state(mode):
    net = Net()
    net.adapter.active = True
    keys, pins = KEYS[:2], [PINS[0]] * 2
    original = net.hidden

    def hidden(folder, seals, positions):
        matrix = original(folder, seals, positions)
        if len(net.loaded) == 3:
            if mode == "order":
                positions[0] = 0
            elif mode == "pins":
                seals.clear()
            elif mode == "matrix":
                matrix[0] = 0
            else:
                raise Invalid("unavailable")
        return matrix

    net.hidden = hidden
    with pytest.raises(Invalid):
        w.predict(net, None, pins, keys, toy.ADAPTERS)
    assert len(net.started) == 6 and pins == [PINS[0]] * 2
    assert net.raw == b"initial" and net.adapter.active is True


@pytest.mark.parametrize(
    "fault",
    [
        "adapter",
        "activation",
        "begin",
        "suppressed",
        "negative_zero",
        "keys",
        "pins",
        "weights",
        "token",
        "failure",
    ],
)
def test_first_bad_arm_aborts_and_restores_adapter_and_masks(monkeypatch, fault):
    net = Net()
    keys, pins, adapters = KEYS[:2], PINS[:2], toy.ADAPTERS.copy()
    generate = w.greedy.greedy

    def broken(net, matrix, adapted):
        ids = generate(net, matrix, adapted)
        if adapted:
            if fault == "adapter":
                net.raw = b"bad"
            elif fault == "activation":
                net.adapter.active = False
            elif fault == "begin":
                net.begin = ()
            elif fault == "suppressed":
                net.suppressed = ()
            elif fault == "negative_zero":
                matrix[0] = -0.0
            elif fault == "keys":
                keys.reverse()
            elif fault == "pins":
                pins.reverse()
            elif fault == "weights":
                adapters["wla2"] = b"bad"
            elif fault == "token":
                ids[-1] = 1
            else:
                raise RuntimeError("synthetic generation failure")
        return ids

    monkeypatch.setattr(w.greedy, "greedy", broken)
    with pytest.raises(RuntimeError if fault == "failure" else Invalid):
        w.predict(net, None, pins, keys, adapters)
    assert net.started == [(0, "base"), (0, "wla1")]
    assert net.raw == b"initial" and net.adapter.active is False
    assert net.begin == toy.BEGIN and net.suppressed == toy.SKIP


def test_pinned_fp16_cache_is_read_again_in_the_second_pass(tmp_path, monkeypatch):
    folder = tmp_path.resolve()
    target = folder / w.cache._key(0)
    raw = bytes(w.cache.SIZE)
    target.write_bytes(raw)
    target.chmod(0o600)
    net = Net()
    # Decoder.hidden calls the real cache.fetch and stacks the pinned matrix.
    # Only the CPU conversion and greedy logits are replaced by doubles.
    net.torch = SimpleNamespace(
        **vars(net.torch),
        bfloat16="cpu",
        from_numpy=lambda a: SimpleNamespace(to=lambda dtype: a.view(toy.Tensor)),
    )
    net.hidden = w.model.Decoder.hidden.__get__(net)
    calls = []

    def generate(net, matrix, adapted):
        assert matrix.shape == (1, 1500, 1280) and matrix.dtype == np.dtype("<f2")
        calls.append(adapted)
        if len(calls) == 3:
            target.write_bytes(b"\x01" + raw[1:])
        return [1234, toy.EOS]

    monkeypatch.setattr(w.greedy, "greedy", generate)
    with pytest.raises(Invalid, match="ac7_seal"):
        w.predict(net, folder, [sha(raw)], KEYS[:1], toy.ADAPTERS)
    assert calls == [False, True, True]
    assert net.raw == b"initial" and net.adapter.active is False


def test_drift_is_per_arm_and_slot_and_ignores_clock_noise():
    rows = list(toy.slots(3))
    for row in rows[9:]:
        row.update(wall_ns=29, cpu_ns=30)
    reverse = rows[::-1]
    metrics = w.decode(b"".join(map(encode, rows)), KEYS[:3], *LEXICON)[1]
    assert not metrics["blocked_by"]
    reverse[0]["tokens"], reverse[3]["tokens"] = (
        reverse[3]["tokens"],
        reverse[0]["tokens"],
    )
    reverse[1]["tokens"] = [1001] * 48  # Same decoded text, different termination.
    reverse[2]["tokens"] = [998, toy.EOS]
    answers, m = w.decode(b"".join(map(encode, rows)), KEYS[:3], *LEXICON)
    assert answers["forward"]["wla1"][0] == ("synthetic-1001", True)
    assert answers["reverse"]["wla1"][0] == ("synthetic-1001", False)
    assert answers["reverse"]["wla2"][0] == ("", True)
    assert m["blocked_by"] == ["decoder_order", "token_limit"]
    assert m["between_orders"] == {
        "base": dict(tokens=2, text=2, ended=0),
        "wla1": dict(tokens=1, text=0, ended=1),
        "wla2": dict(tokens=1, text=1, ended=0),
    }
    assert m["cost"]["reverse"]["wla2"]["empty"] == 1


@pytest.mark.parametrize(
    "edit",
    [
        dict(cpu_ns=False),
        dict(cpu_ns=1 << 63),
        dict(wall_ns=0),
        dict(wall_ns=1.5),
        dict(index=True),
        dict(arm="base"),
        dict(order="forward"),
        dict(pcm=KEYS[0]),
        dict(tokens=[220, toy.EOS]),
        dict(tokens=[1, toy.EOS]),
        dict(tokens=[999] * 47),
        dict(tokens=[999, toy.EOS, toy.EOS]),
        dict(tokens=[True, toy.EOS]),
        dict(extra=1),
    ],
)
def test_reject_tampering_on_return_flight(edit):
    rows = list(toy.slots(2))
    rows[6].update(edit)
    with pytest.raises(Invalid):
        w.decode(b"".join(map(encode, rows)), KEYS[:2], *LEXICON)


def test_only_complete_canonical_tapes_are_read():
    lines = list(map(encode, toy.slots(2)))
    body = b"".join(lines)
    for bad in [
        body[:-1],
        body + lines[0],
        b"".join(lines[:-1]),
        b"".join(lines[:6] + lines[6:][::-1]),
        json.dumps(json.loads(lines[0])).encode() + b"\n" + b"".join(lines[1:]),
        lines[0].replace(b"{", b'{"index":0,') + b"".join(lines[1:]),
        b"x" * 1024 + b"\n",
        b"\xff\n",
        bytearray(body),
        b" " * (16 << 20) + b"\n",
    ]:
        with pytest.raises(Invalid):
            w.decode(bad, KEYS[:2], *LEXICON)


def test_failed_generation_leaves_the_loaded_source_bytes_intact(monkeypatch):
    source = np.zeros((1,), dtype=np.float32).view(toy.Tensor)
    net = Net()
    net.hidden = lambda *_: source

    def fail(net, matrix, adapted):
        matrix[0] = -0.0
        net.begin = ()
        net.raw = b"broken"
        raise RuntimeError("synthetic generation failure")

    monkeypatch.setattr(w.greedy, "greedy", fail)
    with pytest.raises(RuntimeError):
        w.predict(net, None, PINS[:1], KEYS[:1], toy.ADAPTERS)
    assert source.tobytes() == bytes(4)
    assert net.raw == b"initial" and net.begin == toy.BEGIN


def test_repeat_rejects_same_bytes_with_changed_shape():
    net = Net()
    original = net.hidden

    def reload(*args):
        value = original(*args)
        return value if len(net.loaded) == 1 else value.reshape(1, 1)

    net.hidden = reload
    with pytest.raises(Invalid, match="wla6_repeat_matrix"):
        w.predict(net, None, PINS[:1], KEYS[:1], toy.ADAPTERS)
    assert len(net.started) == 3 and net.raw == b"initial"


def test_bad_clock_rejects_the_whole_tape_and_restores_initial_state(monkeypatch):
    net = Net()
    net.adapter.active = True
    clock = SimpleNamespace(perf_counter_ns=lambda: net.ns, process_time_ns=lambda: 0)
    monkeypatch.setattr(w, "time", clock)
    with pytest.raises(Invalid, match="wla3_time"):
        w.predict(net, None, PINS[:1], KEYS[:1], toy.ADAPTERS)
    assert net.raw == b"initial" and net.adapter.active is True


def test_permuted_layout_is_not_a_valid_round_trip(monkeypatch):
    net = Net()
    layout = w.greedy.layout

    def changed(order, count):
        return layout("forward", count)

    monkeypatch.setattr(w.greedy, "layout", changed)
    with pytest.raises(Invalid, match="wla6_layout"):
        w.predict(net, None, PINS[:3], KEYS[:3], toy.ADAPTERS)
    assert net.loaded == [0, 1, 2] and net.raw == b"initial"
    with pytest.raises(Invalid, match="wla6_layout"):
        w.decode(b"".join(map(encode, toy.slots(3))), KEYS[:3], *LEXICON)


@pytest.mark.parametrize("tokens", [[1000] * 48, [1000, toy.EOS]])
def test_tokenizer_cannot_turn_a_truncated_read_into_a_success(tokens):
    def mutate(ids, **_):
        ids[-1] = toy.EOS
        return "synthetic"

    rows = list(toy.slots(1))
    rows[0]["tokens"] = tokens
    with pytest.raises(Invalid, match="wla6_changed_tokens"):
        w.decode(
            b"".join(map(encode, rows)),
            KEYS[:1],
            SimpleNamespace(decode=mutate),
            toy.SKIP,
            toy.BEGIN,
        )


def test_corrupt_restore_is_detected_before_using_the_adapter():
    net = Net()
    restore = net.adapter.restore

    def bad(torch, raw):
        restore(torch, raw)
        if raw == toy.ADAPTERS["wla1"]:
            net.raw = b"bad"

    net.adapter.restore = bad
    with pytest.raises(Invalid, match="wla6_state"):
        w.predict(net, None, PINS[:1], KEYS[:1], toy.ADAPTERS)
    assert net.started == [(0, "base")]
    assert net.raw == b"initial" and net.adapter.active is False
