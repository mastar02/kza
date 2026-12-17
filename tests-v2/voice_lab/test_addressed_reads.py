"""BA15-T. Synthetic crops only. No model, microphone or household."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

import addressed_reads as reader
from experiment import Invalid
from hybrid_run import encode
from test_addressed_consistency import GAPS
from test_endpoint_reads import fake, inputs

ARMS = reader.ARMS
PASSES = reader.PASSES


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank = root / reader.inputs.BANK
    bank.mkdir(mode=0o700)
    source, columns = inputs(bank)
    first = next(iter(source.values()))
    data = (bank / (first["id"] + ".wav")).read_bytes()
    cases = {key: first | dict(id=key) for key in GAPS}
    # All four different wave IDs intentionally have the same bytes. The
    # last one produces no delivery in any arm. Wave 2 has two distinct
    # same-length intervals and wave 3 has no primary.
    runs = {a: {} for a in ARMS}
    for index, key in enumerate(cases):
        (bank / (key + ".wav")).write_bytes(data)
        for a in ARMS:
            clips = deepcopy(columns["b"][0]["clips"])
            if index == 3 or (index == 2 and a == "current"):
                clips.clear()
            elif index == 1 and a == "veto":
                clips[0].update(start=1280, end=19200)
            elif a == "current":
                clips[0].update(kind=1, shadow="", solo=True)
            runs[a][key] = dict(id=key, sha256=first["sha256"], clips=clips)
    capture = dict(
        comparison=dict(vetoes=["internal_control"]),
        seals=dict(manifest="1" * 64),
        native_observe={d: dict(different_waves=0) for d in PASSES},
    )
    calls = []
    directions = []
    stamps = dict(digest=0)
    edit = {}
    checkout = {"git": "a" * 40}
    monkeypatch.setattr(reader.stage.tape, "source", lambda: checkout.copy())
    monkeypatch.setattr(reader.ep.br.fa, "_source", lambda: checkout.copy())
    monkeypatch.setattr(reader.ep.br.fa, "_packages", lambda: {"test": "ok"})
    monkeypatch.setattr(reader.ep.br.si, "weights", lambda path: stamps.copy())
    monkeypatch.setattr(reader.inputs, "CASES", len(cases))
    monkeypatch.setattr(
        reader.inputs, "load", lambda *args: deepcopy((cases, runs, capture))
    )

    def decoder(_root, path, waves, deliveries):
        assert _root == root and path == bank
        directions.append((tuple(waves), tuple(deliveries)))

        def decode(a, i, x):
            calls.append((a, i))
            pair = fake(a, i, x)
            pair["reads"][0].update(edit)
            pair["latency_ms"] += len(directions)
            return pair

        columns, counts = reader.ep.compare(waves, deliveries, path, infer=decode)
        ready = [3400, 54, 19]
        return columns, dict(
            **counts,
            load=dict(before=[6580, 50, 1], ready=ready, load_ms=62.2),
            samples=[[i, ready, 2780] for i in (0, counts["unique_pairs"])],
        )

    monkeypatch.setattr(reader.engine, "_decode", decoder)
    return SimpleNamespace(
        root=root,
        args=(root, ("native",), ("replay",)),
        calls=calls,
        directions=directions,
        edit=edit,
        decoder=decoder,
        capture=capture,
        runs=runs,
        stamps=stamps,
        checkout=checkout,
    )


def _both(lab):
    return {d: reader.run(*lab.args, d) for d in PASSES}


def test_complete_mirror_reopens_without_inference_and_binds_each_delivery(
    lab, monkeypatch
):
    assert len({reader.run(*lab.args, d, preflight=True) for d in PASSES}) == 1
    assert not lab.calls and not lab.directions
    pins = _both(lab)
    assert len(set(pins.values())) == 2
    assert lab.directions == [(GAPS, ARMS), (GAPS[::-1], ARMS[::-1])]
    assert lab.calls == [
        (a, 0)
        for a in (
            "current",
            "current",
            "veto",
            "observe",
            "veto",
            "veto",
            "observe",
            "veto",
        )
    ]
    monkeypatch.setattr(reader.engine, "_decode", None)
    for d in PASSES:
        assert reader.run(*lab.args, d, verify=pins[d]) == pins[d]
    (cases, events, cols), cap, source, blockers = reader.paired(*lab.args, pins)
    assert tuple(cases) == GAPS and events == lab.runs and cap == lab.capture
    assert tuple(cols) == ARMS and [len(cols[a]) for a in ARMS] == [2, 3, 3]
    assert cols["current"][0]["reads"] == cols["veto"][0]["reads"]
    assert cols["current"][0]["kind"] == 1 and cols["veto"][0]["kind"] == 5
    assert blockers == ["internal_control"]
    assert source["divergent"] == dict.fromkeys(ARMS, 0)
    assert source["passes"] == pins
    assert source["identity"]["production_authorized_by_report"] is False
    assert all(
        x["deliveries"] == 8 and x["unique_pairs"] == 4
        for x in source["usage"].values()
    )
    assert b"prueba" not in encode(source)
    assert all(k.encode() not in encode(source) for k in GAPS)


def test_reading_drift_blocks_even_if_every_wave_is_still_present(lab):
    a = reader.run(*lab.args, "forward")
    lab.edit["text"] = "otra lectura de prueba"
    b = reader.run(*lab.args, "reverse")
    _, _, meta, prior = reader.paired(*lab.args, dict(forward=a, reverse=b))
    assert meta["divergent"] == dict(current=2, observe=3, veto=3)
    assert prior == ["asr_repeat", "internal_control"]


def test_another_preflight_is_rejected_before_inference(lab):
    header = reader.run(*lab.args, "forward", preflight=True)
    lab.checkout["git"] = "8" * 40
    with pytest.raises(Invalid, match="ba15_header"):
        reader.run(*lab.args, "forward", header=header)
    assert not lab.calls and not lab.directions


def test_native_capture_mismatch_is_preserved(lab):
    lab.capture["native_observe"]["reverse"]["different_waves"] = 1
    *_, prior = reader.paired(*lab.args, _both(lab))
    assert prior == ["internal_control", "native_observe"]


@pytest.mark.parametrize(
    "reason", ["mirrored", "repeated", "absent", "suffix", "changed", "extra", "mode"]
)
def test_bad_inventory_or_pass_binding(lab, reason):
    pins = _both(lab)
    folder = reader._target(lab.root, "reverse")
    column = folder / reader.FILES["current"]
    if reason == "mirrored":
        pins = dict(zip(PASSES, reversed(list(pins.values())), strict=True))
    elif reason == "repeated":
        pins["forward"] = pins["reverse"]
    elif reason == "absent":
        pins.pop("forward")
    elif reason == "suffix":
        pins["forward"] += "\n"
    elif reason == "changed":
        column.write_bytes(b"new\n")
    elif reason == "extra":
        (folder / "extra").write_bytes(b"")
    else:
        column.chmod(0o644)
    with pytest.raises(Invalid):
        reader.paired(*lab.args, pins)


def test_existing_pass_cannot_be_changed(lab):
    first = reader.run(*lab.args, "forward")
    for mode in ({}, dict(preflight=True), dict(preflight=True, verify=first)):
        with pytest.raises(Invalid):
            reader.run(*lab.args, "forward", **mode)
    assert reader.run(*lab.args, "forward", verify=first) == first
    assert len(lab.directions) == 1


@pytest.mark.parametrize("which", ["weights", "checkout", "capture", "duration"])
def test_drift_during_acquisition_leaves_no_partial_folder(lab, monkeypatch, which):
    def changed(*args):
        cols, timing = lab.decoder(*args)
        if which == "weights":
            lab.stamps["digest"] = 1
        elif which == "checkout":
            lab.checkout["git"] = "f" * 40
        elif which == "capture":
            # Same PCM, same length, different absolute offset.
            c = lab.runs["current"][GAPS[0]]["clips"][0]
            c.update(start=1280, end=19200)
        else:
            timing["load"]["load_ms"] = True
        return cols, timing

    monkeypatch.setattr(reader.engine, "_decode", changed)
    with pytest.raises(Invalid):
        reader.run(*lab.args, "forward")
    assert not reader._target(lab.root, "forward").exists()


@pytest.mark.parametrize(
    "what",
    [
        "length",
        "slot",
        "shadow",
        "duplicate",
        "collapse",
        "order",
        "samples",
        "timing",
        "position",
        "shared",
    ],
)
def test_reencoded_read_cannot_move_or_forge_an_interval(lab, what):
    data, identity, _ = reader.origin(*lab.args)
    cols, timing = reader._infer(lab.root, *data[:2], "forward")
    rows = reader.receipts._column(cols["observe"])
    if what == "length":
        rows[1]["samples"] -= 1
    elif what == "slot":
        rows[0]["clip"] = True
    elif what == "shadow":
        rows[0]["shadow_ms"] += 1
    elif what == "duplicate":
        rows.append(rows[-1])
    elif what == "collapse":
        rows.pop()
    elif what == "order":
        rows.reverse()
    elif what == "samples":
        timing["samples"][0][0] = False
    elif what == "timing":
        timing["samples"][-1][1][1] = 80
    elif what == "position":
        data[1]["veto"][GAPS[1]]["clips"][0].update(start=0, end=17920)
    else:
        rows[0]["reads"][0]["text"] = "conflicto"
    cols["observe"] = b"".join(map(encode, rows))
    proof = reader._proof(identity, "forward", cols, timing)
    with pytest.raises(Invalid):
        reader._check(lab.root, data, identity, "forward", cols, proof)
