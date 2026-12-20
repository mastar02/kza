"""OM54. Tests without weights, model imports, network or private data."""

from io import BytesIO
from types import SimpleNamespace
import numpy as np
import pytest

import omni_cpu as cpu
import omni_run as run
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.mark.parametrize("samples", [0, -1280, True, 1, 1280.0, 250 * 1280 + 1280])
def test_invalid_length(samples):
    with pytest.raises(Invalid):
        cpu.frames(samples)


@pytest.mark.parametrize(
    "tokens",
    [
        [],
        [0] * 4,
        [0, 0],
        [True, 1, 2],
        [-1, 1, 2],
        [1, 2, 9812],
        [1, 0, 1.0],
        (1, 0, 1),
    ],
)
def test_bad_tokens(tokens):
    with pytest.raises(Invalid):
        cpu.decode(lambda t: "", tokens, 1280)


def test_reduce_before_blank():
    def decoder(ids):
        return "".join(str(i) for i in ids if i)

    assert cpu.decode(decoder, [1, 0, 1], 1280) == "11"
    assert cpu.decode(decoder, [1, 1, 1], 1280) == "1"
    assert cpu.decode(decoder, [0, 0, 0], 1280) == ""
    assert cpu.frames(37120) == 115 and cpu.frames(83200) == 259
    for text in (b"", "\0", "ñ" * 2049):
        with pytest.raises(Invalid):
            cpu.decode(lambda ids: text, [1, 0, 1], 1280)


def sample(monkeypatch):
    pcm = [np.full(n, 0.005, dtype="<f4") for n in (1280, 2560)]
    keys = list(map(sha, pcm))
    monkeypatch.setattr(cpu.inputs, "COUNT", 2)
    monkeypatch.setattr(
        cpu, "ORDER", sha(encode([[k, len(x)] for k, x in zip(keys, pcm, strict=True)]))
    )
    return SimpleNamespace(keys=keys, pcm=pcm)


def test_stream_binds_each_byte_to_its_signed_position(monkeypatch):
    bank = sample(monkeypatch)
    msg = run.wire(bank)
    stream = BytesIO(msg + b"next")
    restored = cpu.signals(stream)
    assert restored.keys == bank.keys and run.wire(restored) == msg
    assert stream.read() == b"next"
    for other in (
        msg[1:],
        msg[:-1],
        msg[:-1] + bytes([msg[-1] ^ 1]),
        msg.replace(b"1280", b"1281"),
    ):
        with pytest.raises(Invalid):
            cpu.signals(BytesIO(other))
    bank.pcm[0][0] = 0.03
    with pytest.raises(Invalid):
        run.wire(bank)
    bank.keys.reverse()
    with pytest.raises(Invalid):
        run.wire(bank)


def test_silence_counts_but_does_not_hide_an_error(monkeypatch):
    bank = sample(monkeypatch)

    def reader(x):
        if len(x) == 1280:
            raise ValueError("read")
        return [0] * cpu.frames(len(x)), ""

    data = dict(load=cpu.tape.elapsed((0, 0)), records=cpu.tape.collect(bank, reader))
    passes = cpu.paired.validate(bank, data, lambda ids: "", cpu)
    for rows in passes.values():
        assert cpu.paired.costs(rows)["errors"] == 1
        assert cpu.paired.costs(rows)["empty"] == 2
    data["records"][-1]["status"] = "ok"
    with pytest.raises(Invalid):
        cpu.paired.validate(bank, data, lambda ids: "", cpu)


def report():
    def group():
        return dict(
            paired=dict(delivered=dict(exact=dict(lost=0, gained=1))),
            lexical_direction=dict(
                paired=dict(opposite=dict(gained=0), conflict=dict(gained=0))
            ),
        )

    risks = "initial_nexa_without_address lexical_risk lost_no lost_cancela lost_both".split()
    return dict(
        arms=dict(
            current=dict(
                requests=group(),
                off_literal=group(),
                controls=dict(
                    paired=dict(delivered={k: dict(gained=0) for k in risks})
                ),
            )
        )
    )


def test_regressions_even_on_only_second_pass():
    a, b = report(), report()
    assert run.blockers([a, b]) == set()
    groups = b["arms"]["current"]
    groups["off_literal"]["paired"]["delivered"]["exact"]["lost"] = 1
    groups["requests"]["lexical_direction"]["paired"]["opposite"]["gained"] = 1
    groups["controls"]["paired"]["delivered"]["lost_no"]["gained"] = 1
    assert run.blockers([a, b]) == {
        "lost_request",
        "no_gain_off_literal",
        "new_direction_error",
        "new_control_exposure",
    }


def test_no_exported_profile_or_accelerator(tmp_path):
    env = cpu.environment(tmp_path)
    assert env["HF_HUB_OFFLINE"] == env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "1"
    assert (
        env["HOME"] == str(tmp_path / "omni54-home")
        and env["CUDA_VISIBLE_DEVICES"] == ""
    )
    assert not ({"PYTHONPATH", "SSH_AUTH_SOCK", "HF_TOKEN"} & env.keys())
    for name in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        with pytest.raises(RuntimeError):
            cpu.offline(name, ())
