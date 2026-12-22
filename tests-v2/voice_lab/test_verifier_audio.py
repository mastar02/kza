"""WT453. Sealed synthetic inputs only, no model or device access."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_verifier_pass as synthetic
import verifier_audio as audio

root, sherpa, data = synthetic.root, synthetic.sherpa, synthetic.data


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
