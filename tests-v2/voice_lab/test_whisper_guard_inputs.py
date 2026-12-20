"""WLA7-I. Two synthetic PCM slots, real WLA6 tape and cache validators."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_guard_inputs as w

enc, read, score = w.enc, w.read, w.score
EOS = w.decoder.model.END
COST = dict(wall_ns=100, cpu_ns=200, peak_rss_kib=40)


def _text(ids, **kwargs):
    return "" if ids[0] == 999 else f"synthetic-{ids[0]}"


def _tape(keys):
    rows = []
    for order, step in (("forward", 1), ("reverse", -1)):
        for i in range(2)[::step]:
            ids = ([1000 + i, EOS], [999, EOS], [1010 + i] * 48)
            for arm, tokens in list(zip(("base", "wla1", "wla2"), ids, strict=True))[
                ::step
            ]:
                rows.append(w.decoder.prior._line(order, i, keys[i], arm, tokens, 5, 7))
    return b"".join(rows)


@pytest.fixture(scope="module")
def source():
    files = {
        p.name: w.exp.digest(p)
        for p in w.exp.LAB.glob("*.py")
        if not p.name.startswith("test_")
    }
    # The historical evaluator was replaced before the score was computed.
    files["whisper_edges_score.py"] = "0" * 64
    return dict(reader=dict(reader=dict(git=w.PRODUCER)), files=files)


def _encoder(root, source, overlap):
    folder = root / enc.ASSETS
    folder.mkdir(mode=0o700)
    for i in range(2):
        path = folder / enc.cache._key(i)
        with path.open("xb") as out:
            out.truncate(enc.cache.SIZE)
        path.chmod(0o600)
    sample = [5000, 40, 0]
    header = dict(
        schema="wla6-encoder-v1",
        **enc.project.POLICY,
        source=source,
        plan=enc.PLAN,
        order=enc.ORDER,
        layout=enc.LAYOUT,
        overlap=overlap,
        unique=2,
        size=enc.cache.SIZE,
        shape=enc.cache.SHAPE,
        dtype="<f2",
        weights=enc.gpu.si.TURBO,
        packages=dict(versions=enc.gpu.VERSIONS, vad_sha256=enc.gpu.VAD),
        pins=[sha(bytes(enc.cache.SIZE))] * 2,
        latency_ns=[1, 2],
        samples=[[0, sample], [2, sample]],
        resources=COST,
        load=dict(before=sample, ready=sample, load_ms=12),
    )
    enc.publish(folder / enc.cache.HEADER, encode(header))
    return sha(encode(header))


@pytest.fixture
def lab(tmp_path, source, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pcm, cases, layout, overlap = {}, {}, {}, {}
    for i, bank in enumerate(("ba1", "vd54")):
        wave = np.full(1280, (i + 1) / 32768, dtype="<f4")
        wave.flags.writeable = False
        pcm[sha(wave)] = wave
        part = dict(start=0, end=1280, closed=True, key=sha(wave))
        layout[bank] = [dict(native=None, short=part, pause=part)]
        cases[bank] = [dict(position=i)]
        overlap[bank] = dict(matched=0)
    keys = list(pcm)
    monkeypatch.setattr(enc, "N", 2)
    monkeypatch.setattr(enc, "ORDER", sha(encode(keys)))
    monkeypatch.setattr(enc, "LAYOUT", sha(encode(layout)))
    monkeypatch.setattr(enc, "OVERLAP", sha(encode(overlap)))
    monkeypatch.setattr(w, "SOURCE", sha(encode(source)))
    monkeypatch.setattr(w, "ENCODER", _encoder(root, source, overlap))
    monkeypatch.setattr(enc.inputs, "load", Mock(return_value=(pcm, layout, overlap)))
    monkeypatch.setattr(score, "SCRIPTS", sha(encode(cases)))
    monkeypatch.setattr(score.words, "cases", Mock(return_value=cases))
    monkeypatch.setattr(score.words, "check_order", Mock())
    monkeypatch.setattr(score.words, "_catalog", Mock(return_value=({}, keys)))
    lexicon = (SimpleNamespace(decode=_text), (1,), (220, EOS))
    monkeypatch.setattr(read.greedy, "_lexicon", Mock(return_value=lexicon))
    tape = _tape(keys)
    passes, metrics = w.decoder.decode(tape, keys, *lexicon)
    training = {a: dict(seed=i) for i, a in enumerate(("wla1", "wla2"))}
    monkeypatch.setattr(read, "RECEIPTS", sha(encode(training)))
    monkeypatch.setattr(w, "LEDGER", sha(tape))
    common = dict(
        **enc.project.POLICY,
        source=source,
        plan=enc.PLAN,
        overlap=enc.OVERLAP,
        encoder=w.ENCODER,
    )
    raw = encode(
        dict(
            **common,
            schema="wla6-reads-v1",
            order=enc.ORDER,
            layout=enc.LAYOUT,
            training=training,
            recipe=w.decoder.RECIPE,
            config=w.decoder.model.CONFIG,
            batch=1,
            load=COST,
            resources=COST,
            ledger=w.LEDGER,
            metrics=metrics,
        )
    )
    w.stage.store_new(
        root, root / read.TRIAL, {read.prior.INDEX: raw, read.prior.TAPE: tape}
    )
    monkeypatch.setattr(w, "READ", sha(raw))
    payloads = {"words.json": b"{}\n", "routes.json": b"[]\n"}
    header = encode(
        dict(
            **common,
            schema="wla6-comparison-v1",
            repeats_are_independent=False,
            evaluator=w.EVALUATOR,
            reads=w.READ,
            binary=score.BINARY,
            references=score.SCRIPTS,
            inputs=sha(encode((keys, passes, cases, layout, overlap))),
            outcomes="f" * 64,
            distinct_texts=3,
            decoder=metrics,
            files={name: sha(value) for name, value in payloads.items()},
        )
    )
    w.stage.store_new(root, root / score.REPORT, {score.INDEX: header, **payloads})
    monkeypatch.setattr(w, "SCORE", sha(header))
    for module, name in (
        (enc, "_source"),
        (enc.gpu, "_packages"),
        (enc.gpu, "_model"),
        (read, "_flight"),
        (read, "_predict"),
        (read, "_adapters"),
        (w.decoder, "predict"),
        (score.route, "inspect"),
        (w.decoder.model, "runtime"),
    ):
        monkeypatch.setattr(module, name, Mock(side_effect=AssertionError(name)))
    return root


def test_physical_receipts_preserve_all_six_columns_and_truncations(lab):
    cases, layout, overlap, keys, passes = w.load(lab)
    assert (layout, overlap) == enc.inputs.load.return_value[1:]
    assert keys == list(enc.inputs.load.return_value[0])
    score.words.check_order.assert_called_once_with(lab, cases)
    assert list(passes) == ["forward", "reverse"]
    for arms in passes.values():
        assert list(arms) == ["base", "wla1", "wla2"]
        assert arms["base"] == [("synthetic-1000", True), ("synthetic-1001", True)]
        assert arms["wla1"] == [("", True)] * 2
        assert arms["wla2"] == [("synthetic-1010", False), ("synthetic-1011", False)]
    assert len(score.route._texts(keys, passes)) == 3


@pytest.mark.parametrize(
    "folder, name",
    [
        (enc.ASSETS, enc.cache.HEADER),
        (enc.ASSETS, enc.cache._key(1)),
        (read.TRIAL, read.prior.INDEX),
        (read.TRIAL, read.prior.TAPE),
        (score.REPORT, score.INDEX),
        (score.REPORT, "words.json"),
        (score.REPORT, "routes.json"),
    ],
)
def test_changed_file_is_fatal_before_decoding(lab, folder, name):
    path = lab / folder / name
    with path.open("r+b") as out:
        out.write(b"changed")
    with pytest.raises(Invalid):
        w.load(lab)
    read.greedy._lexicon.assert_not_called()


@pytest.mark.parametrize("folder", [enc.ASSETS, read.TRIAL, score.REPORT])
def test_no_surplus_file(lab, folder):
    enc.publish(lab / folder / "extra", b"extra")
    with pytest.raises(Invalid):
        w.load(lab)


@pytest.mark.parametrize(
    "fault",
    [
        "keys",
        "pcm",
        "layout",
        "overlap",
        "cases",
        "catalog",
        "order",
        "module",
        "evaluator",
    ],
)
def test_reconstruct_inventory_and_verify_essential_sources(lab, monkeypatch, fault):
    pcm, layout, overlap = enc.inputs.load.return_value
    if fault == "keys":
        first = next(iter(pcm))
        pcm[first] = pcm.pop(first)
    elif fault == "pcm":
        pcm[next(iter(pcm))].flags.writeable = True
    elif fault == "layout":
        layout["ba1"][0]["short"]["end"] += 1
    elif fault == "overlap":
        overlap["ba1"]["matched"] = False
    elif fault == "cases":
        score.words.cases.return_value["ba1"][0]["position"] += 1
    elif fault == "catalog":
        score.words._catalog.return_value[1].reverse()
    elif fault == "order":
        score.words.check_order.side_effect = Invalid("schedule")
    else:
        name = (
            "whisper_edges_decode.py" if fault == "module" else "whisper_edges_score.py"
        )
        real = w.exp.digest
        monkeypatch.setattr(
            w.exp, "digest", lambda p: "b" * 64 if p.name == name else real(p)
        )
    with pytest.raises(Invalid):
        w.load(lab)


@pytest.mark.parametrize(
    "fault",
    [
        "inputs",
        "synthetic_only",
        "evaluator",
        "references",
        "distinct_texts",
        "decoder",
        "extra",
    ],
)
def test_a_different_score_header_cannot_describe_this_replay(lab, monkeypatch, fault):
    path = lab / score.REPORT / score.INDEX
    obj = json.loads(path.read_bytes())
    if fault == "decoder":
        obj[fault]["rows"] = 13
    else:
        obj[fault] = 1 if fault == "synthetic_only" else "e" * 64
    path.write_bytes(encode(obj))
    monkeypatch.setattr(w, "SCORE", sha(encode(obj)))
    with pytest.raises(Invalid):
        w.load(lab)


@pytest.mark.parametrize(
    "fault",
    [
        "batch",
        "load",
        "ledger",
        "recipe",
        "source",
        "training",
        "metrics",
        "arm_order",
        "slot_order",
        "reverse_truncated",
        "extra",
    ],
)
def test_even_resealed_readings_must_match_the_recipe(lab, monkeypatch, fault):
    path = lab / read.TRIAL / read.prior.INDEX
    doc = json.loads(path.read_bytes())
    if fault in ("arm_order", "slot_order", "reverse_truncated"):
        tape = path.with_name(read.prior.TAPE)
        lines = tape.read_bytes().splitlines(keepends=True)
        if fault == "arm_order":
            lines[6], lines[7] = lines[7], lines[6]
        elif fault == "slot_order":
            lines[6:] = lines[9:] + lines[6:9]
        else:
            lines.pop()
        tape.write_bytes(b"".join(lines))
        doc["ledger"] = doc["metrics"]["ledger"] = sha(tape.read_bytes())
        monkeypatch.setattr(w, "LEDGER", doc["ledger"])
    elif fault == "source":
        doc["source"]["reader"]["reader"]["git"] = "1" * 40
    elif fault == "metrics":
        doc["metrics"]["between_orders"]["base"]["text"] = False
    elif fault == "load":
        doc["load"]["peak_rss_kib"] += 1
    else:
        doc[fault] = True
    path.write_bytes(encode(doc))
    monkeypatch.setattr(w, "READ", sha(encode(doc)))
    index = lab / score.REPORT / score.INDEX
    header = json.loads(index.read_bytes())
    header.update(reads=w.READ, decoder=doc["metrics"])
    index.write_bytes(encode(header))
    monkeypatch.setattr(w, "SCORE", sha(encode(header)))
    with pytest.raises(Invalid):
        w.load(lab)


@pytest.mark.parametrize("fault", ["lexicon", "orders", "arms", "late", "late_matrix"])
def test_hidden_drift_even_if_canonical_json_or_counts_match(lab, monkeypatch, fault):
    decode = w.decoder.decode

    def mutated(*args):
        passes, metrics = decode(*args)
        if fault == "lexicon":
            for arms in passes.values():
                arms["base"][0] = ("other", True)
        elif fault == "orders":
            passes = dict(reversed(passes.items()))
        elif fault == "arms":
            passes["reverse"] = dict(reversed(passes["reverse"].items()))
        elif fault == "late_matrix":
            (lab / enc.ASSETS / enc.cache._key(0)).unlink()
        else:
            (lab / read.TRIAL / read.prior.TAPE).unlink()
        return passes, metrics

    monkeypatch.setattr(w.decoder, "decode", mutated)
    with pytest.raises(Invalid):
        w.load(lab)
