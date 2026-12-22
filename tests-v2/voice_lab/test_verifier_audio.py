"""WT453. Sealed synthetic inputs only, no model or device access."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_verifier_pass as synthetic
import verifier_audio as audio

root, sherpa, data = synthetic.root, synthetic.sherpa, synthetic.data
PIN = "6" * 64
OLD = "7375a4b55c5be698d68306faa50a18e13ace2de6f2dee224bc5164cc3f94e061"


def _fixture():
    cases = {}
    positions = []
    for i in range(222):
        k = str(i)
        cases[k] = dict(
            id=k,
            room="escritorio",
            cohort="reference" if i < 80 else "variant",
            onset=1380,
            end=2460,
            samples=3840,
        )
        kind = "secondary" if i < 35 else "primary" if i < 132 else "absent"

        def example(n, identifier):
            if n == "absent":
                return None
            return dict(
                entry=dict(
                    key=identifier,
                    kind=5 if n == "secondary" else 1,
                    complete=True,
                    leading_cut=False,
                    ambiguous=False,
                    begin=1280,
                    end=2560,
                ),
                item=dict(trace=dict(unrepresentable=[])),
                shadow_ms=211,
            )

        signal = np.full(1280, (i % 30) / 32768, dtype="<f4")
        reads = {
            e: {
                o: dict(
                    condition={"id": k},
                    bits=dict(command=i < 132),
                    clip=example(kind, sha(signal)),
                )
                for o in audio.source.ORDERS
            }
            for e in audio.source.ENGINES
        }
        positions.append(dict(id=k, kind=kind, representable=True, readings=reads))
    doc = dict(
        schema=audio.source.SCHEMA,
        source=audio.source.ORIGINAL,
        plan=audio.source.PLAN,
        reports=audio.source.REPORTS,
        matrix=audio.inputs.MATRIX,
        driver={"verifier_source.py": "1" * 64, "verifier_clip.py": "2" * 64},
        **audio.source.wt.score._SCOPES,
        positions=positions,
        counts=dict(absent=90, primary=97, secondary=35),
    )
    return cases, doc


def test_first_use_keeps_the_exact_cut_not_the_full_wave(tmp_path, monkeypatch):
    cases, doc = _fixture()
    tmp_path.chmod(0o700)
    raw = encode(doc)
    audio.stage.store_new(
        tmp_path, tmp_path / audio.source.OUT, {audio.source.FILE: raw}
    )
    monkeypatch.setattr(audio.inputs, "bank", lambda _: cases)

    def tracks(_, c, scene):
        assert scene == "solo"
        x = np.zeros(3840, dtype="<f4")
        x[1280:2560] = (int(c["id"]) % 30) / 32768
        return {"escritorio": (x, 0)}

    monkeypatch.setattr(audio.crops, "_tracks", tracks)
    subset, slots, pcm, counts = audio.inventory(tmp_path, sha(raw))
    assert list(subset) == list(slots) == [str(i) for i in range(35)]
    assert counts == doc["counts"] and len(pcm) == 30
    for i, (key, signal) in enumerate(pcm.items()):
        assert sha(signal) == key and type(signal.base) is bytes
        assert not signal.flags.writeable and signal.shape == (1280,)
        assert (signal == i / 32768).all()
    slots["0"]["readings"]["base"]["forward"]["clip"]["entry"]["begin"] = 0
    with pytest.raises(Invalid, match="wt453_audio"):
        audio._pcm(tmp_path, subset, slots)
    subset["0"]["onset"] = -1
    with pytest.raises(Invalid, match="wt453_limits"):
        audio._pcm(tmp_path, subset, slots)


@pytest.mark.parametrize(
    "bad",
    [
        "count",
        "order",
        "kind",
        "replace",
        "missing",
        "confidence",
        "protocol",
        "scope",
        "duplicate",
        "extra",
        "no_driver",
        "extra_driver",
        "malformed_driver",
        "extra_reading",
        "extra_clip",
        "extra_entry",
        "missing_reading",
        "not_a_row",
    ],
)
def test_nominally_intact_rows_do_not_excuse_a_different_inventory(bad):
    cases, doc = _fixture()
    slots = doc["positions"]
    if bad == "count":
        doc["counts"]["secondary"] = 45
    elif bad == "order":
        slots.reverse()
    elif bad == "kind":
        slots[0]["kind"] = "primary"
    elif bad == "replace":
        slots[0]["readings"]["base"]["reverse"]["clip"]["entry"]["key"] = "A" * 64
    elif bad == "missing":
        slots.pop()
    elif bad == "confidence":
        slots[0]["representable"] = 1
    elif bad == "protocol":
        doc["plan"] = "f" * 64
    elif bad == "scope":
        doc["physical_actions_measured"] = 0
    elif bad == "duplicate":
        slots[-1] = deepcopy(slots[0])
    elif bad == "extra":
        doc["canary"] = True
    elif bad == "no_driver":
        del doc["driver"]
    elif bad == "extra_driver":
        doc["driver"]["other.py"] = "1" * 64
    elif bad == "malformed_driver":
        doc["driver"]["verifier_source.py"] = "A" * 64
    elif bad == "extra_reading":
        slots[0]["readings"]["base"]["reverse"]["canary"] = True
    elif bad == "extra_clip":
        slots[0]["readings"]["base"]["forward"]["clip"]["canary"] = 1
    elif bad == "extra_entry":
        # Matching extras across all six observations still change the schema.
        for block in slots[0]["readings"].values():
            for reading in block.values():
                reading["clip"]["entry"]["canary"] = 1
    elif bad == "missing_reading":
        del slots[-1]["readings"]["wla2"]["reverse"]
    elif bad == "not_a_row":
        slots[-1] = None
    with pytest.raises(Invalid):
        audio._slots(cases, doc)


@pytest.mark.parametrize("name", ["nano", "cohere"])
def test_independent_cpu_verify_and_subsequent_house_load_never_reopen_the_model(
    data, name, monkeypatch
):
    engine = synthetic.doubles._Reader(
        len(data.pcm), synthetic.sherpa_diagnostics._FALLBACK
    )
    data.factory.return_value = engine
    src = "6" * 64
    monkeypatch.setattr(audio.exp, "source", lambda: dict(git="0" * 40))
    monkeypatch.setattr(audio, "inventory", lambda root, pin: ({}, {}, data.pcm, {}))
    digest = audio.run(data.root, src, name)
    assert engine.calls == [*data.pcm, *reversed(data.pcm)]
    data.factory.side_effect = synthetic.doubles._forbidden
    with pytest.raises(Invalid, match="wt453_exists"):
        audio.run(data.root, src, name)
    assert audio.run(data.root, src, name, digest) == digest
    monkeypatch.setattr(audio.reader.vd, "_runtime", synthetic.doubles._forbidden)
    observed, metrics = audio.load(data.root, src, name, data.pcm, digest)
    assert all(list(rows) == list(data.pcm) for rows in observed.values())
    assert metrics["diagnostics"]["non_eos_fallbacks"] > 0
    with pytest.raises(Invalid, match="wt453_link"):
        audio.load(data.root, "8" * 64, name, data.pcm, digest)
    with pytest.raises(Invalid, match="wt453_name"):
        audio.load(data.root, src, "other", data.pcm, digest)
    with pytest.raises(Invalid, match="wt453q_payload"):
        audio.load(data.root, src, name, dict(reversed(data.pcm.items())), digest)


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_only_finite_readings_belong_to_a_receipt(bad):
    assert not audio.reader._native(dict(row=[dict(ms=bad)]))


@pytest.fixture
def issued(data, monkeypatch):
    data.factory.return_value = synthetic.doubles._Reader(
        len(data.pcm), synthetic.sherpa_diagnostics._FALLBACK
    )
    monkeypatch.setattr(audio.exp, "source", lambda: dict(git="0" * 40))
    monkeypatch.setattr(audio, "inventory", lambda root, pin: ({}, {}, data.pcm, {}))
    data.pin = audio.run(data.root, PIN, "cohere")
    data.path = data.root / "wt453-cohere" / audio.FILE
    data.doc = json.loads(data.path.read_bytes())
    data.factory.side_effect = synthetic.doubles._forbidden
    return data


def test_only_pinned_reopen_allows_the_previous_driver(issued, monkeypatch):
    d = issued
    assert d.doc["driver"] == audio.exp.digest(Path(audio.__file__)) != OLD
    expected = audio.load(d.root, PIN, "cohere", d.pcm, d.pin)
    previous = encode(dict(d.doc, driver=OLD))
    receipt = sha(previous)
    assert receipt != d.pin
    d.path.write_bytes(previous)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        audio.run(d.root, PIN, "cohere", d.pin)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        audio.load(d.root, PIN, "cohere", d.pcm, d.pin)
    assert audio.run(d.root, PIN, "cohere", receipt) == receipt
    monkeypatch.setattr(audio.reader.vd, "_runtime", synthetic.doubles._forbidden)
    assert audio.load(d.root, PIN, "cohere", d.pcm, receipt) == expected
    assert d.path.read_bytes() == previous


@pytest.mark.parametrize(
    "change", ["driver", "reader", "metrics", "scope", "extra", "source", "encoding"]
)
def test_legacy_reopen_still_compares_every_other_byte(issued, change):
    d = issued
    old = dict(d.doc, driver=OLD)
    if change in ("driver", "reader"):
        old[change] = "b" * 64
    elif change == "metrics":
        old["metrics"]["forward"]["wall_ns"] += 1
    elif change == "scope":
        old["synthetic_only"] = 1
    elif change == "extra":
        old["foreign"] = True
    elif change == "source":
        old["source_sha256"] = "7" * 64
    raw = encode(old) + (b" " if change == "encoding" else b"")
    d.path.write_bytes(raw)
    with pytest.raises(Invalid):
        audio.run(d.root, PIN, "cohere", sha(raw))
    with pytest.raises(Invalid):
        audio.load(d.root, PIN, "cohere", d.pcm, sha(raw))


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize("bad", ["private", "plan", "pin", "pcm"])
def test_sealed_load_checks_external_inputs_even_without_sherpa(
    issued, prior, bad, monkeypatch
):
    d = issued
    doc = dict(d.doc, driver=OLD) if prior else d.doc
    if bad == "private":
        d.root.chmod(0o755)
    elif bad == "plan":
        digest = audio.exp.digest
        monkeypatch.setattr(
            audio.exp,
            "digest",
            lambda p: "a" * 64 if p.name == "VERIFIER_REPLAY.md" else digest(p),
        )
    elif bad == "pin":
        doc["source_sha256"] = "A" * 64
    else:
        key = next(iter(d.pcm))
        x = d.pcm[key].copy()
        x[-1] = 0
        x.flags.writeable = False
        assert sha(x) != key
        d.pcm[key] = x
    raw = encode(doc)
    d.path.write_bytes(raw)
    with pytest.raises(Invalid):
        audio.load(d.root, doc["source_sha256"], "cohere", d.pcm, sha(raw))


@pytest.mark.parametrize(
    "bad", ["dtype", "metadata", "shape", "writable", "nan", "fraction", "signed_zero"]
)
def test_document_rejects_even_rebound_noncanonical_pcm(issued, bad):
    d = issued
    key = next(iter(d.pcm))
    x = d.pcm[key].copy()
    if bad == "dtype":
        x = x.view("<i4")
    elif bad == "metadata":
        x = x.view(np.dtype("<f4", metadata={"x": 1}))
    elif bad == "shape":
        x = x.reshape(-1, 1)
    elif bad != "writable":
        x[0] = {"nan": np.nan, "fraction": 0.5 / 32768, "signed_zero": -0.0}[bad]
    x.flags.writeable = bad == "writable"
    pcm = {sha(x) if k == key else k: x if k == key else v for k, v in d.pcm.items()}
    p = d.doc["payload"]
    for rows in p["run"]["passes"]:
        for r in rows:
            if r["key"] == key:
                r["key"] = sha(x)
    header = {k: p[k] for k in ("schema", "name", "context")}
    header["rows_sha256"] = sha(encode([[k, y.size] for k, y in pcm.items()]))
    payload = audio.reader._receipt(header, p["run"])
    with pytest.raises(Invalid):
        audio._document("cohere", PIN, payload, pcm)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"private-canary":1}',
        b'{"payload":null}',
        b'{"payload":{"context":{}}}',
        b'{"bad":"private-canary"',
    ],
)
def test_malformed_envelopes_are_opaque_in_load_and_cli(
    issued, raw, monkeypatch, capsys
):
    d = issued
    d.path.write_bytes(raw)
    with pytest.raises(Invalid) as exc:
        audio.load(d.root, PIN, "cohere", d.pcm, sha(raw))
    assert exc.value.__context__ is None
    assert "private-canary" not in str(exc.value)
    with pytest.raises(Invalid) as exc:
        audio.run(d.root, PIN, "cohere", sha(raw))
    assert exc.value.__context__ is None
    assert "private-canary" not in str(exc.value)
    # Run the CLI boundary with an equally malformed pinned source inventory.
    folder = d.root / audio.source.OUT
    audio.stage.store_new(d.root, folder, {audio.source.FILE: raw})
    monkeypatch.setattr(audio.inputs, "bank", lambda root: {})
    monkeypatch.setattr(sys, "argv", ["verifier_audio", str(d.root), sha(raw), "nano"])
    with pytest.raises(SystemExit) as failure:
        runpy.run_module("verifier_audio", run_name="__main__")
    assert failure.value.code == "WT453 CPU verification failed"
    assert capsys.readouterr() == ("", "")


def test_old_driver_cannot_be_combined_with_a_different_local_reader(
    issued, monkeypatch
):
    d = issued
    other = "4" * 64
    digest = audio.exp.digest
    monkeypatch.setattr(
        audio.exp,
        "digest",
        lambda p: other if p == Path(audio.reader.__file__) else digest(p),
    )
    raw = encode(dict(d.doc, driver=OLD, reader=other))
    d.path.write_bytes(raw)
    with pytest.raises(Invalid, match="^wt453_link$"):
        audio.load(d.root, PIN, "cohere", d.pcm, sha(raw))


@pytest.mark.parametrize(
    "change,code", [("source", "wt453_drift"), ("wave", "wt453_changed")]
)
def test_last_inventory_must_still_agree_before_returning(
    issued, monkeypatch, change, code
):
    d = issued
    count = 0

    def inventory(root, pin):
        nonlocal count
        count += 1
        pcm = dict(d.pcm)
        if count == 2:
            if change == "source":
                monkeypatch.setattr(audio.exp, "source", lambda: dict(git="1" * 40))
            else:
                key = next(iter(pcm))
                pcm[key] = np.frombuffer(bytes(pcm[key].nbytes), dtype="<f4")
        return {}, {}, pcm, {}

    monkeypatch.setattr(audio, "inventory", inventory)
    with pytest.raises(Invalid, match=f"^{code}$"):
        audio.run(d.root, PIN, "cohere", d.pin)
    assert count == 2
    assert sha(d.path.read_bytes()) == d.pin
