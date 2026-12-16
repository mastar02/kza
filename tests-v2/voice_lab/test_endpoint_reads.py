"""Endpoint matrix tests use generated samples only."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import endpoint_reads as ep
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha


def inputs(folder):
    pcm = np.tile(np.array([-32768, 32767, 0, 1], dtype="<i2"), 6400)
    data = to_wave(pcm.tobytes())
    case = dict(id="holdout-80-000-0", sha256=sha(data), samples=len(pcm))
    (folder / (case["id"] + ".wav")).write_bytes(data)
    c = dict(
        start=0,
        end=17920,
        kind=1,
        rms=0.5,
        score=0.75,
        shadow="",
        shadow_ms=0,
        solo=True,
        leading_speech_cut=False,
        command_tail="continued",
    )
    a = dict(
        id=case["id"], sha256=case["sha256"], clips=[c, dict(c, start=1280, end=19200)]
    )
    b = dict(
        a, clips=[dict(c, kind=5, shadow="texto", solo=False, command_tail="quiet")]
    )
    d = dict(a, clips=[])
    return {case["id"]: case}, dict(a=[a], b=[b], d=[d])


def fake(_name, _index, x):
    assert x.dtype == np.float32 and x[0] == -1 and x[1] == 32767 / 32768
    r = dict(
        model_id=ep.br.fa.nbest.MODEL,
        text="prueba",
        compression_ratio=1.0,
        avg_logprob=-0.3,
        no_speech_prob=0.01,
        latency_ms=4,
    )
    return dict(
        reads=[r, r.copy()],
        latency_ms=4.4,
        cpu_ms=1.2,
        reread_ms=5.1,
        reread_padding_ms=320,
    )


def test_memoize_only_acoustic_result(tmp_path):
    grid, events = inputs(tmp_path)
    calls = []

    def count(k, i, x):
        calls.append((k, i))
        return fake(k, i, x)

    data, counts = ep.compare(grid, events, tmp_path, infer=count)
    assert calls == [("a", 0), ("a", 1)] and counts == dict(
        unique_pairs=2, deliveries=3, signals=1
    )
    a, b = [ep.parse(line) for line in data["a"].splitlines()]
    c = ep.parse(data["b"])
    assert data["d"] == b"" and b["clip"] == 1 and a["clip"] == c["clip"] == 0
    assert a["reads"] == c["reads"] and a["kind"] == 1 and c["kind"] == 5
    assert a["command_tail"] == "continued" and c["command_tail"] == "quiet"
    assert c["shadow"] == "texto" and not c["solo"]
    assert ep.compare(grid, events, tmp_path, inputs=data) == (data, counts)


@pytest.mark.parametrize(
    "case",
    [
        "reorder",
        "missing",
        "extra",
        "column",
        "shared",
        "timing",
        "tail",
        "bool",
        "pad",
        "id",
        "shape",
        "pin",
    ],
)
def test_tamper(tmp_path, case):
    grid, events = inputs(tmp_path)
    data, _ = ep.compare(grid, events, tmp_path, infer=fake)
    r = ep.parse(data["b"])
    if case == "reorder":
        data["a"] = b"".join(reversed(data["a"].splitlines(keepends=True)))
    if case == "missing":
        data["a"] = b""
    if case == "extra":
        data["d"] = data["b"]
    if case == "column":
        del data["d"]
    if case == "shared":
        r["reads"][1]["text"] = "otra"
    if case == "timing":
        r["cpu_ms"] += 1
    if case == "tail":
        r["command_tail"] = "continued"
    if case == "bool":
        r["solo"] = 0
    if case == "pad":
        r["reread_padding_ms"] = 0
    if case == "id":
        r["id"] = "otra"
    if case == "shape":
        r["otra"] = True
    if case == "pin":
        next(tmp_path.glob("*.wav")).write_bytes(b"x")
    data["b"] = encode(r)
    with pytest.raises((Invalid, StopIteration)):
        ep.compare(grid, events, tmp_path, inputs=data)


def test_infer_cannot_change_pcm(tmp_path):
    grid, events = inputs(tmp_path)

    def mutate(k, i, x):
        out = fake(k, i, x)
        x[0] = 0
        return out

    with pytest.raises(Invalid, match="ep_audio_mutation"):
        ep.compare(grid, events, tmp_path, infer=mutate)


def test_overflow(tmp_path):
    grid, events = inputs(tmp_path)
    events["a"][0]["clips"][1]["end"] = 30000
    with pytest.raises(Invalid, match="ep_bounds"):
        ep.compare(grid, events, tmp_path, infer=fake)


def test_telemetry_and_counters_are_bound():
    initial = dict(header="x")
    totals = dict(unique_pairs=12, signals=10, deliveries=17)
    free = [7000, 52, 9]
    ready = [2700, 65, 55]
    data = dict(
        **initial,
        **totals,
        files={},
        load=dict(before=free, ready=ready),
        samples=[[i, ready, 1120] for i in (0, 10, 12)],
    )
    ep.validate(encode(data), initial, totals, {})
    for k in ["deliveries", "unique_pairs", "signals", "header", "files", "samples"]:
        bad = deepcopy(data)
        bad[k] = [] if k == "samples" else False
        with pytest.raises(Invalid):
            ep.validate(encode(bad), initial, totals, {})
    data["samples"][1][1] = [1200, 74, 5]
    with pytest.raises(Invalid):
        ep.validate(encode(data), initial, totals, {})


def test_inventory(tmp_path: Path):
    pin = "a" * 64
    path = tmp_path / "output.pins"

    def check(names):
        blob = "".join(pin + "  " + n + "\n" for n in names).encode()
        path.write_bytes(blob)
        return ep.inventory(tmp_path, sha(blob), ["a", "b"])

    assert check(["a", "b"]) == dict(a=pin, b=pin)
    for names in [["a"], ["a", "a", "b"], ["a", "b", "../c"]]:
        with pytest.raises(Invalid):
            check(names)
    with pytest.raises(Invalid):
        ep.inventory(tmp_path, "b" * 64, ["a", "b"])
