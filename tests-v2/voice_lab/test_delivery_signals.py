"""FT64-I. Generated BA1 recordings and independent signal edge cases."""

from copy import deepcopy

import numpy as np
import pytest

import delivery_signals as signals
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_bank as waves
import test_delivery_echo as scenario

campaign = scenario.campaign
archive = scenario.archive
sealed = scenario.sealed
ROOT = scenario.ROOT


@pytest.fixture(scope="module", autouse=True)
def distinct_waves():
    # FT59-T intentionally gives indices 0 and 1 the same command. Shift
    # the synthetic generator one position to make every delivered PCM unique.
    original = waves._signal
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(waves, "_signal", lambda i: original(i + 1))
        yield


@pytest.fixture(scope="module")
def recorded(sealed):
    first = signals.echo.load(ROOT)
    second = signals.bank.load(ROOT, sealed.specs)
    assert len(second[1]) == 312
    pin = sha(encode(list(first[-1].items())))
    assert pin != signals.ITEMS
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(signals, "ITEMS", pin)
        yield first, second


def test_all_synthetic_batches_unmodified_with_immutable_full_views(recorded, capsys):
    first, (_, pcm, _, _) = recorded
    result = signals.load(ROOT)
    assert result[:4] == first
    cases, ledger, baseline, items, views = result
    assert list(cases) == list(ledger) == list(baseline) == list(items)
    assert len(cases) == 1204 and sum(e is None for e in ledger.values()) == 892
    assert list(views) == [k for k in cases if ledger[k] is not None]
    assert len(views) == 312
    assert signals.NAMES == (
        "native",
        "left160",
        "left320",
        "both160",
        "both320",
        "level",
        "hp100",
        "hp_level",
        "level_both160",
        "review_peak",
        "review_hp100",
    )
    for case_id, row in views.items():
        pin = ledger[case_id]["key"]
        assert tuple(row) == signals.NAMES
        assert sha(row["native"]) == pin
        assert row["native"].tobytes() == pcm[pin].tobytes()
        n = items[case_id]["samples"]
        for value, added in zip(
            row.values(), (0, 2560, 5120, 5120, 10240, 0, 0, 0, 5120, 0, 0), strict=True
        ):
            assert value.shape == (n + added,) and value.dtype.str == "<f4"
            assert value.flags.c_contiguous and not value.flags.writeable
            assert np.isfinite(value).all() and np.abs(value).max() <= 1
            with pytest.raises(ValueError):
                value.setflags(write=True)
    assert capsys.readouterr() == ("", "")


def _pcm(values):
    raw = (np.asarray(values, dtype=np.float64) / 32768).astype("<f4").tobytes()
    return np.frombuffer(raw, dtype="<f4")


def test_padding_is_outside_both_rails_and_never_changes_level():
    pcm = _pcm([-32768, 16384, 8192, 0, 1, 32767])
    v = signals._views(pcm)
    for name, left, right, source in (
        ("left160", 2560, 0, pcm),
        ("left320", 5120, 0, pcm),
        ("both160", 2560, 2560, pcm),
        ("both320", 5120, 5120, pcm),
        ("level_both160", 2560, 2560, v["level"]),
    ):
        assert v[name].tobytes() == bytes(4 * left) + source.tobytes() + bytes(
            4 * right
        )
    np.testing.assert_array_equal(v["level"], (pcm.astype("f8") * 0.8).astype("<f4"))
    assert v["level"][-1] < abs(v["level"][0])


@pytest.mark.parametrize(
    "peak,gain", [(1, 4.0), (6553, 4.0), (16384, 1.6), (32768, 0.8)]
)
def test_uniform_gain_for_the_whole_clip(peak, gain):
    pcm = _pcm([-peak, 0, 1, -2, peak // 2])
    expected = (pcm.astype("f8") * gain).astype("<f4")
    assert signals._views(pcm)["level"].tobytes() == expected.tobytes()


def test_causal_hp_has_no_startup_impulse_or_feedback_from_output_limiting():
    dc = signals._views(_pcm([16384] * 20))
    assert dc["hp100"].tobytes() == dc["hp_level"].tobytes() == bytes(80)
    assert dc["review_hp100"][0] == 0.75
    pcm = _pcm([-32768, 32767, -32768, -32768, 0, -1, 2])
    v = signals._views(pcm)
    k = np.tan(np.pi / 160)
    y = [0.0]
    for step in np.diff(pcm.astype("f8")):
        y.append((step + (1 - k) * y[-1]) / (1 + k))
    assert y[1] > 1
    np.testing.assert_allclose(v["hp100"], np.clip(y, -1, 1), atol=1e-7)
    assert v["hp100"][1] == 1.0
    assert v["hp100"][:3].tobytes() == signals._hp100(pcm[:3]).tobytes()
    expected = (v["hp100"].astype("f8") * 0.8).astype("<f4")
    assert v["hp_level"].tobytes() == expected.tobytes()
    assert all(
        x.tobytes() == bytes(x.nbytes)
        for x in signals._views(_pcm([0] * 1280)).values()
    )


def test_review_matches_rust_ties_edges_and_full_seven_seconds():
    # Same independent golden vectors and f32le pins as signal_dsp.rs.
    ties = signals._views(_pcm([16384, 1, 3, -1, -3, -16384]))
    assert (
        ties["review_peak"].tobytes() == _pcm([24576, 2, 4, -2, -4, -24576]).tobytes()
    )
    edges = signals._views(_pcm([-32768, 0, 0, 0, 0, 0, 32767]))
    assert (
        edges["review_hp100"].tobytes()
        == _pcm([-23823, 918, 882, 848, 816, 784, 24576]).tobytes()
    )
    seed, values = 0x243F6A88, []
    for _ in range(112000):
        seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        values.append((seed >> 16) - 32768)
    values[0], values[-1] = -32768, 32767
    v = signals._views(_pcm(values))
    assert v["both320"].size == 122240
    assert (
        sha(v["native"])
        == "a80c36cac4903c09e53723a8fb97600510780bda3deabc471d5028473cd1a42f"
    )
    assert (
        sha(v["review_peak"])
        == "c412cf2ee0748687a2d86f092e6ef13690a5c7f058a75af756bb36ccb1a7829a"
    )
    assert (
        sha(v["review_hp100"])
        == "f892a3a5fcbbc05dac07421e02fb9db517247b2fc2915ed45a60dc25c7ef4c02"
    )


@pytest.fixture
def pair(recorded, monkeypatch):
    first, second = recorded
    # Only the individual row under test can change. All other records and
    # byte-backed PCM are shared, including the 892 absent publications.
    key = next(iter(first[0]))
    left = tuple({**m, key: deepcopy(m[key])} for m in first)
    right = tuple(
        {**m, key: deepcopy(m[key])} if key in m else m.copy() for m in second
    )
    monkeypatch.setattr(signals.echo, "load", lambda root: left)

    def another(root, specs):
        assert root == ROOT and specs is signals.offline.SPECS
        return right

    monkeypatch.setattr(signals.bank, "load", another)
    return key, left, right


@pytest.mark.parametrize("change", ["order", "absent", "read", "drop", "trace"])
def test_echo_pin_includes_order_trace_and_absent_rows(pair, change):
    key, (_, _, _, items), _ = pair
    if change == "order":
        items[key] = items.pop(key)
    elif change == "absent":
        items[next(k for k, item in items.items() if item is None)] = items[key]
    elif change == "read":
        items[key]["reads"][0]["text"] = "sintético"
    elif change == "drop":
        items.popitem()
    else:
        items[key]["trace"]["prior_publications"] += 1
    with pytest.raises(Invalid, match="ft64i_items"):
        signals.load(ROOT)


@pytest.mark.parametrize(
    "change", ["cases", "ledger", "history", "omitted", "bool", "stale"]
)
def test_both_sources_must_match_in_order_and_types(pair, change):
    key, _, (cases, _, ledger, baseline) = pair
    if change in ("cases", "ledger", "history"):
        mapping = dict(cases=cases, ledger=ledger, history=baseline)[change]
        mapping[key] = mapping.pop(key)
    elif change == "omitted":
        del baseline[next(k for k, e in ledger.items() if e is None)]
    elif change == "bool":
        assert ledger[key]["kind"] == 1
        ledger[key]["kind"] = True
    else:
        baseline[key]["bits"]["command"] = False
    with pytest.raises(Invalid, match="ft64i_drift"):
        signals.load(ROOT)


@pytest.mark.parametrize(
    "change", ["absent", "cut", "ambiguity", "samples", "kind", "unplaced"]
)
def test_even_a_resealed_echo_cannot_disagree_with_publication(
    pair, monkeypatch, change
):
    key, (_, _, _, items), _ = pair
    if change == "absent":
        items[key] = None
    elif change == "unplaced":
        items[key] = {"trace": {"unrepresentable": ["unplaced_reread"]}}
    else:
        items[key].update(
            {
                "cut": dict(leading_speech_cut=False),
                "ambiguity": dict(ambiguous=True),
                "samples": dict(samples=items[key]["samples"] + 1280),
                "kind": dict(kind=5),
            }[change]
        )
    monkeypatch.setattr(signals, "ITEMS", sha(encode(list(items.items()))))
    with pytest.raises(Invalid, match="ft64i_(delivery|join)"):
        signals.load(ROOT)


@pytest.mark.parametrize(
    "change", ["drop", "extra", "order", "swap", "duplicate", "tamper"]
)
def test_every_row_needs_its_own_exact_pcm(pair, change):
    key, (_, first, _, _), (_, pcm, ledger, _) = pair
    a, b = list(pcm)[:2]
    if change == "drop":
        pcm.pop(a)
    elif change == "extra":
        pcm["0" * 64] = pcm[a]
    elif change == "order":
        pcm[a] = pcm.pop(a)
    elif change == "swap":
        pcm[a], pcm[b] = pcm[b], pcm[a]
    elif change == "duplicate":
        first[key]["key"] = ledger[key]["key"] = b
    else:
        x = pcm[a].copy()
        x[-1] += 1 / 32768
        pcm[a] = np.frombuffer(x.tobytes(), "<f4")
    with pytest.raises(Invalid, match="ft64i_(inventory|order|native)"):
        signals.load(ROOT)


@pytest.mark.parametrize(
    "change",
    [
        "nan",
        "inf",
        "rail",
        "fraction",
        "signed_zero",
        "short",
        "mutable",
        "big",
        "f64",
        "matrix",
        "stride",
    ],
)
def test_reject_noncanonical_native_pcm_even_with_matching_key(pair, change):
    key, (cases, ledger, baseline, items), (_, pcm, _, _) = pair
    pin = ledger[key]["key"]
    x = pcm.pop(pin).copy()
    if change in ("nan", "inf", "rail", "fraction", "signed_zero"):
        x[0] = dict(
            nan=np.nan, inf=np.inf, rail=1.0, fraction=0.5 / 32768, signed_zero=-0.0
        )[change]
    if change == "short":
        x = x[:-1]
    elif change == "stride":
        x = np.repeat(x, 2)[::2]
    elif change == "matrix":
        x = x.reshape(1, -1)
    elif change in ("big", "f64"):
        x = x.astype(">f4" if change == "big" else "<f8")
    if change not in ("mutable", "stride"):
        x = (
            np.frombuffer(x.tobytes(), x.dtype).reshape(x.shape)
            if x.ndim == 2
            else np.frombuffer(x.tobytes(), x.dtype)
        )
    digest = ledger[key]["key"] = sha(x.tobytes())
    with pytest.raises(Invalid):
        signals._bind(cases, ledger, baseline, items, {digest: x, **pcm})
