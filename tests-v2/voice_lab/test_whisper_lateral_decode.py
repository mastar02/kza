"""WLA3 CPU contract on synthetic slots and tiny stateful decoder doubles."""

from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_lateral_decode as w

EOS = 50257
SKIP, BEGIN = (1, 2), (220, EOS)
KEYS = [sha(encode(i)) for i in range(521)]
PINS = [sha(encode(["matrix", i])) for i in range(2)]
ARMS = ("base", "wla1", "wla2")
ADAPTERS = dict(wla1=b"one", wla2=b"two")
STATES = dict(base=b"initial", **ADAPTERS)


def slots(n):
    # Define the expected schedule independently of the runner.
    first = [(i, a) for i in range(n) for a in ARMS]
    for order, pairs in (("forward", first), ("reverse", first[::-1])):
        for i, arm in pairs:
            code = 1000 + 3 * i + ARMS.index(arm)
            yield dict(
                order=order,
                index=i,
                pcm=KEYS[i],
                arm=arm,
                tokens=[code, EOS],
                wall_ns=code,
                cpu_ns=2 * code,
            )


def text(ids, *, skip_special_tokens, clean_up_tokenization_spaces):
    assert EOS not in ids
    assert skip_special_tokens is clean_up_tokenization_spaces is False
    return f"   synthetic-{ids[0]}  " if ids[0] != 998 else "   "


def decode(body, keys):
    return w.decode(body, keys, SimpleNamespace(decode=text), SKIP, BEGIN)


def test_complete_pairing_reconstitutes_catalog_and_per_arm_cost():
    body = b"".join(map(encode, slots(521)))
    passes, metrics = decode(body, KEYS)
    assert metrics["signals"] == 521 and metrics["rows"] == 3126
    assert metrics["blocked_by"] == [] and metrics["ledger"] == sha(body)
    assert b"synthetic" not in encode(metrics) and KEYS[0].encode() not in encode(
        metrics
    )
    assert set(passes) == {"forward", "reverse"}
    for order, arms in passes.items():
        assert set(arms) == set(ARMS)
        for j, arm in enumerate(ARMS):
            values = list(range(1000 + j, 1000 + j + 3 * 521, 3))
            assert arms[arm] == [(f"synthetic-{x}", True) for x in values]
            assert metrics["between_orders"][arm] == dict(text=0, tokens=0, ended=0)
            cost = metrics["cost"][order][arm]
            assert cost["empty"] == cost["limit"] == 0
            for name, factor in (("wall_ns", 1), ("cpu_ns", 2)):
                assert cost[name] == dict(
                    n=521,
                    total_ns=factor * sum(values),
                    p50_ns=factor * values[260],
                    p95_ns=factor * values[494],
                    p99_ns=factor * values[515],
                    max_ns=factor * values[-1],
                )


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(w, "COUNT", 2)
    return list(slots(2))


class Tensor(np.ndarray):
    def clone(self):
        return self.copy()

    def float(self):
        return self

    def argmax(self, *, dim, keepdim):
        return np.asarray(self).argmax(axis=dim, keepdims=keepdim)


class Net:
    suppressed, begin = SKIP, BEGIN
    torch = SimpleNamespace(
        no_grad=nullcontext,
        equal=np.array_equal,
        tensor=np.array,
        long=np.int64,
        uint8=np.uint8,
        inf=np.inf,
        isfinite=np.isfinite,
    )

    def __init__(self):
        self.ns = 0
        self.raw = STATES["base"]
        self.loaded, self.restored, self.started = [], [], []
        self.adapter = SimpleNamespace(
            active=False, export=lambda: self.raw, restore=self.restore
        )

    def restore(self, torch, raw):
        self.ns += 20_000
        self.raw = raw
        self.restored.append(raw)

    def hidden(self, folder, pins, indices):
        assert folder is None and pins == PINS
        (i,) = indices
        self.loaded.append(i)
        self.ns += 10_000
        return np.array([i], dtype=np.float32).view(Tensor)

    def decoder(self, *, input_ids, encoder_hidden_states, use_cache, cache):
        assert use_cache
        i = int(encoder_hidden_states.item())
        arm = next(k for k, v in STATES.items() if v == self.raw)
        assert self.adapter.active is (arm != "base")
        code = 1000 + 3 * i + ARMS.index(arm)
        scores = np.zeros((1, 1, 51866), dtype=np.float32).view(Tensor)
        if cache is None:
            assert input_ids.tolist() == [[50258, 50262, 50360, 50364]]
            self.started.append((i, arm))
            self.ns += code
            scores[0, 0, code] = 1
        else:
            assert cache == code and input_ids.tolist() == [[code]]
            scores[0, 0, EOS] = 1
        return SimpleNamespace(last_hidden_state=scores, cache=code)

    @staticmethod
    def output(scores):
        return scores


def test_real_greedy_no_cache_reuse_or_adapter_time_in_slots(tiny, monkeypatch):
    net = Net()
    monkeypatch.setattr(
        w,
        "time",
        SimpleNamespace(
            perf_counter_ns=lambda: net.ns, process_time_ns=lambda: 2 * net.ns
        ),
    )
    body, resources = w.predict(net, None, PINS, KEYS[:2], ADAPTERS)
    assert body == b"".join(map(encode, tiny))
    assert net.loaded == [0, 1, 1, 0]
    assert net.started == [(r["index"], r["arm"]) for r in tiny]
    assert net.restored == [STATES[r["arm"]] for r in tiny] + [STATES["base"]]
    assert not net.adapter.active and net.raw == STATES["base"]
    assert (
        resources["wall_ns"]
        == sum(r["wall_ns"] for r in tiny) + 13 * 20_000 + 4 * 10_000
    )
    assert resources["cpu_ns"] == 2 * resources["wall_ns"]
    assert resources["peak_rss_kib"] > 0
    assert decode(body, KEYS[:2])[1]["blocked_by"] == []


@pytest.mark.parametrize(
    "fault", ["matrix", "signed_zero", "tensor", "activation", "bad_token"]
)
def test_mutation_aborts_before_loading_the_next_adapter(tiny, monkeypatch, fault):
    net = Net()
    greedy = w.greedy.greedy

    def corrupt(net, hidden, adapted):
        ids = greedy(net, hidden, adapted)
        if adapted:
            if fault == "matrix":
                hidden[0] += 1
            elif fault == "signed_zero":
                hidden[0] = -0.0
            elif fault == "tensor":
                net.raw = b"changed"
            elif fault == "activation":
                net.adapter.active = False
            else:
                ids[-1] = 1
        return ids

    monkeypatch.setattr(w.greedy, "greedy", corrupt)
    with pytest.raises(Invalid):
        w.predict(net, None, PINS, KEYS[:2], ADAPTERS)
    assert net.started == [(0, "base"), (0, "wla1")]
    assert net.raw == STATES["base"] and net.adapter.active is False


@pytest.mark.parametrize(
    "bad",
    [
        dict(pins=PINS[:1]),
        dict(pins=[PINS[0], "bad"]),
        dict(keys=[KEYS[0]] * 2),
        dict(keys=KEYS),
        dict(keys=[KEYS[0].upper(), KEYS[1]]),
        dict(adapters=dict(wla1=b"a")),
        dict(adapters=STATES),
        dict(adapters=dict(ADAPTERS, wla2=bytearray(b"two"))),
    ],
)
def test_invalid_inputs_precede_inference(tiny, bad):
    net = Net()
    args = dict(pins=PINS, keys=KEYS[:2], adapters=ADAPTERS)
    with pytest.raises(Invalid):
        w.predict(net, None, **(args | bad))
    assert not net.loaded and not net.started


def test_drift_compensated_by_another_slot_is_not_ignored(tiny):
    # Two exchanges cancel aggregate differences. Another pair has the same
    # text with a different token sequence and an incomplete second read.
    tiny[-1]["tokens"], tiny[-4]["tokens"] = tiny[-4]["tokens"], tiny[-1]["tokens"]
    tiny[1]["tokens"] = [1001] * 47 + [EOS]
    tiny[-2]["tokens"] = [1001] * 48
    tiny[-3]["tokens"] = [998, EOS]
    body = b"".join(map(encode, tiny))
    passes, metrics = decode(body, KEYS[:2])
    assert passes["forward"]["base"][0] == ("synthetic-1000", True)
    assert passes["reverse"]["base"][0] == ("synthetic-1003", True)
    assert passes["forward"]["wla1"][0] == ("synthetic-1001", True)
    assert passes["reverse"]["wla1"][0] == ("synthetic-1001", False)
    assert passes["reverse"]["wla2"][0] == ("", True)
    assert metrics["blocked_by"] == ["decoder_order", "token_limit"]
    assert metrics["between_orders"] == dict(
        base=dict(tokens=2, text=2, ended=0),
        wla1=dict(tokens=1, text=0, ended=1),
        wla2=dict(tokens=1, text=1, ended=0),
    )
    assert metrics["cost"]["reverse"]["wla1"]["limit"] == 1
    assert metrics["cost"]["forward"]["wla1"]["limit"] == 0
    assert metrics["cost"]["reverse"]["wla2"]["empty"] == 1


@pytest.mark.parametrize(
    "edit",
    [
        dict(arm="base"),
        dict(order="forward"),
        dict(index=True),
        dict(index=1.0),
        dict(pcm=KEYS[0]),
        dict(text="forged"),
        dict(wall_ns=False),
        dict(cpu_ns=0),
        dict(cpu_ns=-1),
        dict(wall_ns=1 << 63),
        dict(cpu_ns=1.0),
        dict(tokens=[1, EOS]),
        dict(tokens=[220, EOS]),
        dict(tokens=[True, EOS]),
        dict(tokens=[3, EOS, EOS]),
        dict(tokens=[3] * 47),
        dict(tokens=[3] * 48 + [EOS]),
        dict(tokens=[3, EOS + 1, EOS]),
    ],
)
def test_reject_second_pass_corruption(tiny, edit):
    tiny[6].update(edit)
    with pytest.raises(Invalid) as caught:
        decode(b"".join(map(encode, tiny)), KEYS[:2])
    assert "forged" not in str(caught.value)


@pytest.mark.parametrize(
    "damage",
    [
        lambda lines: lines[:-1],
        lambda lines: lines + lines[:1],
        lambda lines: lines[:-1] + [lines[-1][:-1]],
        lambda lines: lines[:6] + lines[6:][::-1],
        lambda lines: [json.dumps(json.loads(lines[0])).encode() + b"\n", *lines[1:]],
        lambda lines: [lines[0].replace(b"{", b'{"index":0,'), *lines[1:]],
        lambda lines: [b"\xff\n", *lines[1:]],
    ],
)
def test_no_partial_noncanonical_or_permuted_tapes(tiny, damage):
    with pytest.raises(Invalid):
        decode(b"".join(damage(list(map(encode, tiny)))), KEYS[:2])


@pytest.mark.parametrize(
    "before,after,blocked",
    [
        ([1000, EOS], [1000, EOS], []),
        ([1000, EOS], [1000, 220, EOS], ["decoder_order"]),
        ([1000] * 48, [1000] * 48, ["token_limit"]),
    ],
)
def test_order_and_budget_are_separate_from_clock_changes(tiny, before, after, blocked):
    tiny[0]["tokens"] = before
    tiny[-1].update(wall_ns=777, cpu_ns=1, tokens=after)
    passes, metrics = decode(b"".join(map(encode, tiny)), KEYS[:2])
    assert passes["forward"] == passes["reverse"]
    assert metrics["cost"]["forward"]["base"] != metrics["cost"]["reverse"]["base"]
    assert metrics["blocked_by"] == blocked
