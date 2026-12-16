from types import SimpleNamespace as NS

import numpy as np
import pytest

import experiment as exp
import followup_duration as d


def test_duration_path_must_be_unambiguous():
    ceil = NS(op_type="Ceil", output=["a"])
    cumsum = NS(op_type="CumSum", input=["a"])
    graph = NS(
        output=["audio"], node=[NS(op_type="CumSum", input=["earlier"]), ceil, cumsum]
    )
    assert d._tap(graph) == "a"
    for nodes in ([ceil], [cumsum], [ceil, cumsum, ceil]):
        graph.node = nodes
        with pytest.raises(exp.Invalid, match="of9_topology"):
            d._tap(graph)


def test_exact_extent_and_signed_zero():
    wave = np.zeros((1, 1, 3 * d.STEP), dtype="f")
    durations = np.array([[[1, 0, 2]]], dtype="f")
    assert d._frames(durations, wave, wave.copy(), 3) == [1, 0, 2]
    with pytest.raises(exp.Invalid, match="changed_audio"):
        d._frames(durations, wave, -wave, 3)
    for data in [
        durations[0],
        durations.astype("d"),
        durations + 1,
        durations + 0.1,
        np.array([[[4, -1, 0]]], dtype="f"),
        durations * np.nan,
    ]:
        with pytest.raises(exp.Invalid):
            d._frames(data, wave, wave, 3)


def fixture(text):
    mapping = {k: [i] for i, k in enumerate(dict.fromkeys("_^$" + text))}
    ids = [n for k in "^" + text for n in [*mapping[k], 0]] + mapping["$"]
    return dict(ids=ids, effective_ids=ids.copy(), phonemes=list(text)), mapping


def test_center_uses_three_last_sounds_and_stress_with_separators():
    ch, m = fixture("a " + d.WORD + " la")
    counts = list(range(len(ch["ids"])))
    assert d._span([ch], [counts], m) == [
        dict(
            symbol=[6, 8, 10, 12, 14, 16, 18],
            with_separator=[13, 17, 21, 25, 29, 33, 37],
            center=124,
            total=175,
        )
    ]
    ch["effective_ids"][9] += 1
    with pytest.raises(exp.Invalid, match="alignment"):
        d._span([ch], [counts], m)


@pytest.mark.parametrize(
    "text,reason", [(d.WORD + d.WORD, "repeated"), (d.WORD, "of9_word")]
)
def test_cannot_omit_or_duplicate_the_target(text, reason):
    ch, m = fixture(text)
    with pytest.raises(exp.Invalid, match=reason):
        d._span([ch], [[0] * len(ch["ids"])], m)


def test_compare_normalizes_hz_and_keeps_equality_separate():
    def v(hz, center, total):
        return dict(hz=hz, spans={"0": dict(center=center, total=total)})

    ref = v(16000, 8, 19)
    assert d._compare(v(32000, 16, 38), ref)["0"] == dict(
        shorter=False, smaller_share=False
    )
    assert d._compare(v(32000, 12, 26), ref)["0"] == dict(
        shorter=True, smaller_share=False
    )
    assert d._compare(v(8000, 7, 20), ref)["0"] == dict(
        shorter=False, smaller_share=True
    )


def test_exact_scope_of_the_prediction():
    pair = [{str(i): dict(shorter=i < 2) for i in range(4)} for _ in range(2)]
    assert d._prediction(pair)
    pair[1]["1"]["shorter"] = False
    assert not d._prediction(pair)
    del pair[0]["3"]
    with pytest.raises(exp.Invalid, match="predictions"):
        d._prediction(pair)


def test_refuse_a_prefix_with_the_same_phonemes():
    ch, m = fixture(d.WORD + "s")
    with pytest.raises(exp.Invalid, match="word_boundary"):
        d._span([ch], [[1] * len(ch["ids"])], m)


def test_seal_rechecks_exclusivity_and_exact_bytes(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    out = root / "of9-duration-test"
    args = NS(phones=["phones", "abc"], root=root, out=out, verify=None)
    computed = {"example": True}
    monkeypatch.setattr(d, "compute", lambda *_: computed)
    seal = d.run(args)
    with pytest.raises(exp.Invalid):
        d.run(args)
    args.verify = seal
    assert d.run(args) == seal
    extra = out / "unrelated"
    extra.touch()
    with pytest.raises(exp.Invalid, match="of9_output"):
        d.run(args)
    extra.unlink()
    computed["example"] = False
    with pytest.raises(exp.Invalid, match="of9_output"):
        d.run(args)
    (out / "report.json").write_bytes(b"changed")
    with pytest.raises(exp.Invalid, match="of9_pin"):
        d.run(args)
