"""A full synthetic ledger with toy PCM and declared observations only."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import lost_replay
import switch_contrast_run as lab
import switch_contrast_sherpa as witness
import test_switch_contrast_score as score_case

data = score_case.data
a = lab.a


def _signals():
    result = {}
    for i in range(521):
        x = np.arange(i, i + 1280, dtype="<f4") / np.float32(32768)
        x.flags.writeable = False
        result[sha(x)] = x
    assert len(result) == 521
    return result


def _ctx(name):
    return dict(name=name, policy=1)


def _witness(name, pcm):
    def rows(keys):
        return [
            dict(
                key=k,
                samples=pcm[k].size,
                wall_ns=7,
                cpu_ns=2,
                read=dict(
                    status="ok",
                    tokens=None,
                    text=score_case.OFF if k == next(iter(pcm)) else "simulación",
                ),
            )
            for k in keys
        ]

    run = dict(
        passes=[rows(pcm), rows(reversed(pcm))],
        load_ns=2,
        rss_kib=8,
        diagnostics=dict(errors=0, non_eos_fallbacks=0),
    )
    return dict(
        schema="nexa-synthetic-wk356-sherpa-v1",
        name=name,
        context=_ctx(name),
        rows_sha256=a.ROWS,
        run=run,
        run_sha256=sha(encode(run)),
    )


def _ct2(pcm, spec, order, arm):
    rows = [
        dict(
            samples=x.size,
            key=k,
            text=score_case.OFF if not i else "simulación",
            wall_ns=2000000,
            # Two low clocks allow a compensating mutation below the median.
            cpu_ns=0 if i in (10, 11) else 1500000,
            worker_ms=1,
            avg_logprob=-0.5,
            compression_ratio=1.0,
            no_speech_prob=0.0,
        )
        for i, (k, x) in enumerate(pcm.items())
    ]
    if order == "reverse":
        rows.reverse()
    return a._receipt(
        dict(
            driver=lab.ACQUISITION,
            code=lab.FILES["switch_contrast_audio.py"],
            plan=a.PLAN,
            pcm=a.MANIFEST,
        ),
        spec,
        pcm,
        order,
        arm,
        dict(rows=rows, rss_kib=55, load_ns=1),
    )


@pytest.fixture
def bank(data, monkeypatch):
    pcm = _signals()
    source = dict(driver="c" * 40)
    spec = dict(
        reader=a.READER, binaries={k: sha(k.encode()) for k in ("base", "wla1", "wla2")}
    )
    raw = {lab.CATALOG: lab._catalog_doc(source, data[0])}
    for order, arm in a.STEPS:
        raw[a.PAGES + order + "-" + arm] = _ct2(pcm, spec, order, arm)
    for name in lab.NAMES:
        monkeypatch.setitem(witness.CONTEXT, name, sha(encode(_ctx(name))))
        raw[lab.SHERPA + name] = lab._witness_doc(
            source, name, pcm, _witness(name, pcm)
        )[0]
    return source, pcm, spec, raw


@pytest.fixture
def cpu(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pcm = _signals()
    calls = []

    # Keep the real manifest, Sherpa acquisition, verification and disk round trip.
    # The fabricated inventory has one frame per unique clip.
    monkeypatch.setattr(witness.inputs, "FRAMES", len(pcm))
    rows = sha(encode([[k, x.size] for k, x in pcm.items()]))
    monkeypatch.setattr(a, "ROWS", rows)
    monkeypatch.setattr(witness, "_ROWS", rows)
    for name in lab.NAMES:
        monkeypatch.setitem(witness.CONTEXT, name, sha(encode(_ctx(name))))

    def infer(folder, engine, signals):
        assert folder == root and signals is pcm
        calls.append(engine)
        run = _witness(engine, pcm)["run"]
        # The first reverse delivery belongs to the last canonical position.
        run["passes"][1][0]["read"]["text"] = "otra lectura"
        return run

    monkeypatch.setattr(lab, "_start", lambda r: dict(driver="c" * 40))
    monkeypatch.setattr(a, "load", lambda r: pcm)
    monkeypatch.setattr(witness.vd, "_runtime", lambda r, k: _ctx(k))
    monkeypatch.setattr(witness.vd, "_infer", infer)
    return root, calls


@pytest.mark.parametrize("name", lab.NAMES)
def test_sherpa_acquires_then_rebuilds_without_inference(cpu, monkeypatch, name):
    root, calls = cpu
    out = root / (lab.SHERPA + name)
    pin = lab.sherpa(root, name)
    raw = a._open(out, pin)
    doc = json.loads(raw)
    assert doc["payload"]["name"] == name and calls == [name]
    assert doc["texts"]["forward"] == [score_case.OFF] + ["simulación"] * 520
    assert doc["texts"]["reverse"] == doc["texts"]["forward"][:-1] + ["otra lectura"]
    assert doc["metrics"]["divergent"] == 1

    def blocked(*args):
        pytest.fail("unexpected inference")

    monkeypatch.setattr(witness.vd, "_infer", blocked)
    assert lab.sherpa(root, name, pin) == pin
    with pytest.raises(Invalid, match="^wk356_existing$"):
        lab.sherpa(root, name)
    assert a._open(out, pin) == raw


@pytest.mark.parametrize("saved", (False, True))
@pytest.mark.parametrize("field", ("texts", "metrics"))
def test_sherpa_requires_both_projections_before_publish_or_replay(
    cpu, monkeypatch, saved, field
):
    root, calls = cpu
    out = root / (lab.SHERPA + "nano")
    pin = lab.sherpa(root, "nano") if saved else None
    verify = witness.verify

    def disagree(*args):
        texts, metrics = verify(*args)
        if field == "texts":
            texts["reverse"][-1] = texts["forward"][-1]
        else:
            metrics["reverse"]["cpu_ns"] += 1
        return texts, metrics

    monkeypatch.setattr(witness, "verify", disagree)
    with pytest.raises(Invalid, match="^wk356_projection$"):
        lab.sherpa(root, "nano", pin)
    assert calls == ["nano"]
    if saved:
        assert sha(a._open(out, pin)) == pin
    else:
        assert not out.exists()


def test_sherpa_rejects_unknown_name_and_sealed_page_from_another_witness(cpu):
    root, calls = cpu
    with pytest.raises(Invalid, match="^wk356_name$"):
        lab.sherpa(root, "base")
    assert not calls and not list(root.iterdir())
    pin = lab.sherpa(root, "cohere")
    raw = a._open(root / (lab.SHERPA + "cohere"), pin)
    out = root / (lab.SHERPA + "nano")
    lab.stage.store_new(root, out, {a.DOCUMENT: raw})
    with pytest.raises(Invalid, match="^wk356w_payload$"):
        lab.sherpa(root, "nano", pin)
    assert calls == ["cohere"] and a._open(out, pin) == raw


def test_sherpa_driver_change_after_acquisition_prevents_publication(cpu, monkeypatch):
    root, calls = cpu
    drivers = iter(["c" * 40, "d" * 40])
    monkeypatch.setattr(lab, "_start", lambda r: dict(driver=next(drivers)))
    with pytest.raises(Invalid, match="^wk356_driver$"):
        lab.sherpa(root, "cohere")
    assert calls == ["cohere"] and not list(root.iterdir())


def test_nine_verified_receipts_replay_with_no_decoders(bank, tmp_path, monkeypatch):
    source, pcm, spec, raw = bank
    root = tmp_path.resolve()
    root.chmod(0o700)
    for title, b in raw.items():
        lab.stage.store_new(root, root / title, {a.DOCUMENT: b})
    pins = [sha(v) for v in raw.values()]
    monkeypatch.setattr(lab, "_start", lambda r: deepcopy(source))
    monkeypatch.setattr(a, "load", lambda r: pcm)
    monkeypatch.setattr(lost_replay, "_source", lambda r, b: ({}, deepcopy(spec)))

    def blocked(*args):
        raise AssertionError("inference")

    monkeypatch.setattr(witness, "acquire", blocked)
    monkeypatch.setattr(witness, "verify", blocked)
    result = lab.evaluate(root, None, pins)
    assert result == lab.evaluate(root, None, pins, result)
    verified = a._open(root / lab.OUT, result)
    assert b"simulaci" not in verified and b"apag" not in verified
    doc = json.loads(verified)
    assert doc["synthetic_only"] and not doc["production_authorized_by_report"]
    assert doc["seals"] == lab._pins(pins)
    for arm in ("base", "wla1", "wla2"):
        for order in ("forward", "reverse"):
            group = doc["costs"][arm][order]
            assert group["all"]["n"] == 521 and group["rss_kib"] == 55
    for label in lab.NAMES:
        assert doc["costs"][label]["reverse"]["latency_ns"]["99"] == 7
    assert (
        doc["contrast"]["arms"]["current"]["groups"]["all"]["methods"][doc["primary"]][
            "hit"
        ]
        == 1
    )
    with pytest.raises(Invalid):
        lab.evaluate(root, None, pins)
    with pytest.raises(Invalid):
        lab.evaluate(root, None, pins[::-1], result)
    assert a._open(root / lab.OUT, result) == verified


@pytest.mark.parametrize("index", range(9))
def test_each_receipt_rebuilt_even_if_resigned(bank, index):
    source, pcm, spec, pages = bank
    name = lab.TITLES[index]
    d = json.loads(pages[name])
    if index == 0:
        d["calendar"] = "a" * 64
    elif index <= 6:
        d["all"]["wall_ns"]["total"] += 1
    else:
        d["texts"]["reverse"][-1] = "nexa"
    pages[name] = encode(d)
    with pytest.raises(Invalid):
        lab._contrast(
            source,
            pcm,
            pages.__getitem__,
            spec,
            lab._pins([sha(v) for v in pages.values()]),
        )


MISBOUND = {
    "swapped": "wk356_rebuilt",
    "weights": "wk356_rebuilt",
    "driver": "wk356_rebuilt",
    "clock": "wt102_clock",
    "order": "wt102_row",
    "samples": "wt102_row",
    "head": "wk356_witness",
    "diagnostic": "vd54i_diagnostics",
    "context": "wk356_witness",
    "payload": "wk356_witness",
}


@pytest.mark.parametrize("case", tuple(MISBOUND))
def test_rejects_misbound_columns(bank, case):
    source, pcm, spec, pages = bank
    key = (
        lab.TITLES[2]
        if case in ("swapped", "weights", "driver", "clock", "order", "samples")
        else lab.TITLES[-1]
    )
    d = json.loads(pages[key])
    if case == "swapped":
        # Exchange both receipts so the nine pins remain distinct.
        d = json.loads(pages[lab.TITLES[1]])
        pages[lab.TITLES[1]] = pages[key]
    if case == "weights":
        spec["binaries"]["base"] = "3" * 64
    if case == "driver":
        d["source"]["driver"] = source["driver"]
    if case == "clock":
        # Preserve all/first/rest totals, quantiles, maxima and derived ratios.
        d["payload"]["rows"][10]["cpu_ns"] = -1
        d["payload"]["rows"][11]["cpu_ns"] = 1
    if case == "order":
        d["payload"]["rows"].reverse()
    if case == "samples":
        d["payload"]["rows"][-1]["samples"] -= 1
    if case == "head":
        d["payload"]["rows_sha256"] = "f" * 64
    if case == "diagnostic":
        # Rebind both the outer metrics and the internal seal to the same fault.
        d["metrics"]["diagnostics"]["errors"] = 1
        d["payload"]["run"]["diagnostics"]["errors"] = 1
        d["payload"]["run_sha256"] = sha(encode(d["payload"]["run"]))
    if case == "context":
        d["payload"]["context"] = _ctx("cohere")
    if case == "payload":
        d["payload"]["run_sha256"] = None
    pages[key] = encode(d)
    with pytest.raises(Invalid, match=f"^{MISBOUND[case]}$"):
        lab._contrast(
            source,
            pcm,
            pages.__getitem__,
            spec,
            lab._pins([sha(v) for v in pages.values()]),
        )


@pytest.mark.parametrize(
    "bad", (None, "", False, 1, "a" * 63, "b" * 65, "F" * 64, "g" * 64)
)
def test_nine_separate_lowercase_digests(bad):
    pins = [sha(k.encode()) for k in lab.TITLES]
    assert list(lab._pins(pins)) == list(lab.TITLES)
    for mixture in (
        pins[1:],
        pins + [pins[0]],
        pins[1:] + [pins[1]],
        pins[:-1] + [bad],
    ):
        with pytest.raises(Invalid):
            lab._pins(mixture)


def test_invalid_paths_and_repeated_flags_are_opaque(tmp_path, capsys):
    path = tmp_path / "synthetic_canary"
    for args in (
        ["sherpa", "cohere"],
        ["--verify", "a" * 64, "--verify", "b" * 64, "catalog"],
    ):
        assert lab.main([str(path), *args]) == 2
        out = capsys.readouterr()
        assert not out.out and out.err == "WK356 contrast failed\n"
        assert not path.exists()


@pytest.mark.parametrize(
    ("index", "reason"), [(0, "wk356_rows"), (1, "wk356_ct2"), (7, "wk356_sherpa")]
)
@pytest.mark.parametrize("bad", [None, [], {}, {"payload": None, "rows": False}])
def test_missing_receipt_sections_are_invalid(bank, index, reason, bad):
    source, pcm, spec, pages = bank
    pages[lab.TITLES[index]] = encode(bad)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab._contrast(
            source,
            pcm,
            pages.__getitem__,
            spec,
            lab._pins([sha(v) for v in pages.values()]),
        )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {},
        {"context": {}},
        {"context": None, "run": {}},
        {"context": {}, "run": None},
    ],
)
def test_missing_witness_fields_are_invalid(bad):
    with pytest.raises(Invalid, match="^wk356_witness$"):
        lab._witness_doc({}, "cohere", {}, bad)
