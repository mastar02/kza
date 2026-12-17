"""PR8-B. No audio files, model, detector or devices."""

from collections import Counter
from itertools import permutations

import numpy as np
import pytest

import arrival_stress as app
import arrival_stress_probe as probe
import arrival_stress_signals as s
from experiment import Invalid
from verifier_io import encode, sha


def test_design_and_protocol_are_frozen_and_distinct(monkeypatch):
    scenes = s.scenes()
    assert len(set(scenes)) == 140
    assert Counter(c.family for c in scenes) == dict(
        edge=12, polarity=32, control=6, clock=90
    )
    assert [c.delays[-1] for c in scenes[:12]] == [*range(795, 806), 1280]
    assert probe.ORDERS == tuple(permutations(range(4)))
    assert all(app.exp.digest(app.exp.LAB / k) == v for k, v in app.FROZEN.items())
    monkeypatch.setattr(app.exp, "digest", lambda _: "bad")
    with pytest.raises(Invalid, match="pr8b_protocol"):
        app.plan()


@pytest.mark.parametrize("d,alias", [(802, 798), (803, 799)])
def test_real_sidelobe_closes_triangles_but_cannot_keep_its_vote(d, alias):
    scene = s.Scene("edge", (0, 64, 799, d))
    waves = s.channels(scene)
    observed = probe.evaluate(waves, 0)
    assert observed["base"] == dict(
        winner=0,
        reason="winner",
        pairs=[64, 799, alias, 735, d - 64, d - 799],
        residual=4,
    )
    assert observed["guard"] == dict(
        winner=None,
        reason="weak_pair",
        pairs=[64, 799, None, 735, d - 64, d - 799],
        residual=None,
    )
    assert observed["vetoes"][2] & probe.OUTSIDE
    reverse = tuple(reversed(waves))
    candidate, raw, codes = probe.guarded(reverse)
    assert (
        raw[2] == -alias and candidate["pairs"][2] is None and codes[2] & probe.OUTSIDE
    )


def test_global_rule_is_only_a_veto_and_handles_signed_bounds():
    x = np.zeros(4096)
    x[-799] = 0.1
    x[-800] = -0.1
    assert probe.veto(x, -799) == 0
    for k in (801, -801, 2048):
        x[k] = 0.1
        assert probe.veto(x, -799) == probe.OUTSIDE
        x[k] = 0
    x[100] = np.nextafter(-0.1, -1)
    assert probe.veto(x, -799) == probe.NEGATIVE
    x[1000] = 1
    assert probe.veto(x, -799) == probe.NEGATIVE | probe.OUTSIDE
    assert probe.veto(x, None) == 0


def test_all_polarities_and_presentations_including_a_perfectly_closed_false_lag():
    for i, scene in enumerate(s.scenes()[12:44]):
        row = probe.evaluate(s.channels(scene), i)
        if scene.signs in (0, 15):
            assert row["base"] == row["guard"] and row["guard"]["winner"] == 0
        else:
            assert row["guard"]["winner"] is None
        if scene.echo and scene.signs == 1:
            assert row["base"]["pairs"] == [110, 270, 430, 160, 320, 160]
            assert (row["base"]["residual"], row["base"]["winner"]) == (0, 0)
            assert row["vetoes"] == [2, 2, 2, 0, 0, 0]


def test_support_controls_and_exact_64_sample_margin():
    for scene in s.scenes()[44:50]:
        row = probe.evaluate(s.channels(scene), 0)
        assert row["guard"] == row["base"]
        assert row["guard"]["winner"] == (0 if scene.control == "margin" else None)


@pytest.mark.parametrize("ppm", [-1000, -100, 0, 100, 1000])
def test_inverse_clock_matches_scalar_interpolation_including_zero_extension(ppm):
    x = np.array([2300, -4000, 116, -2999, 2700], np.int64)
    y = s._sample(x, 500, ppm)
    assert y.dtype == np.float32
    for n in range(497, 509):
        t = (n - 500) / (1 + ppm / 1e6)
        expected = np.interp(t, np.arange(-1, 6), [0, *x, 0]) / 32768
        assert y[n] == np.float32(expected)
    assert not y[:499].any() and not y[506:].any()


def test_misaligned_clock_can_be_consistent_about_the_wrong_origin_in_every_order():
    actual = s.Scene("clock", period=113, seed=17, shift=192)
    truth = actual.truth()
    assert (truth["origin"], truth["initial"], truth["final"]) == (0, 1, 1)
    row = probe.evaluate(s.channels(actual), 1)
    assert (
        row["guard"]
        == row["base"]
        == dict(
            winner=1,
            reason="winner",
            pairs=[-80, 80, 240, 160, 320, 160],
            residual=0,
        )
    )
    group = app.score.group([dict(scene=app.asdict(actual), truth=truth, **row)])
    assert group["guard"]["origin"]["error"] == group["guard"]["initial"]["hit"] == 1
    assert group["guard"]["cost_ns"]["calls"] == 24
    for q, p, first, last in (
        (96, 1000, 0, 1),
        (112, 0, None, None),
        (128, -1000, 1, 0),
    ):
        test = s.Scene("clock", period=149, seed=29, shift=q, ppm=p)
        assert (test.arrival(0), test.arrival(s.END)) == (first, last)


def test_only_first_clock_moves_and_input_shape_or_nonfinite_never_gets_a_vote():
    a, b = [
        s.channels(s.Scene("clock", period=113, seed=17, shift=q, ppm=p))
        for q, p in [(0, 0), (128, 1000)]
    ]
    assert s.hashes(a)[0] != s.hashes(b)[0] and s.hashes(a)[1:] == s.hashes(b)[1:]
    assert all(not v.flags.writeable for v in a)
    for bad in (None, a[0][::-1], a[0].astype(">f4"), np.full_like(a[0], -np.inf)):
        with pytest.raises(ValueError, match="^channels$"):
            probe.guarded((bad, *a[1:]))


def test_disagreement_before_veto_or_after_reordering_invalidates_estimate(monkeypatch):
    waves = s.channels(s.Scene("control"))
    real = probe.guarded

    def changed(inputs):
        guarded, raw, flags = real(inputs)
        if inputs[0] is waves[1]:
            flags[0] = 2
        return guarded, raw, flags

    monkeypatch.setattr(probe, "guarded", changed)
    with pytest.raises(Invalid, match="pr8b_order"):
        probe.evaluate(waves, 0)
    monkeypatch.setattr(probe.original, "estimate", lambda inputs: {})
    with pytest.raises(Invalid, match="pr8b_baseline"):
        probe.evaluate(waves, 0)


def test_short_cli_fixture_rechecks_seal_input_result_and_cost_without_retiming(
    monkeypatch, tmp_path
):
    # Generate the registered input fingerprints, then shrink both axes
    # only for the file-integrity test. Permutations are tested above.
    monkeypatch.setattr(app.exp, "source", lambda: {"git": "a" * 40})
    frozen = app.plan()
    selection = [7, 13, 29, 44, 49, 52, 53, 67, 68]
    cases = tuple(s.scenes()[i] for i in selection)
    frozen["scenes"] = [frozen["scenes"][i] for i in selection]
    frozen["orders"] = (probe.ORDERS[0], probe.ORDERS[-1])
    monkeypatch.setattr(s, "scenes", lambda: cases)
    monkeypatch.setattr(app, "plan", lambda: frozen)
    monkeypatch.setattr(probe, "ORDERS", frozen["orders"])
    monkeypatch.setattr(app.score, "ORDERS", frozen["orders"])
    out = tmp_path.resolve() / "short.json"
    assert app.run(out, preflight=True) == sha(encode(frozen)) and not out.exists()
    pin = app.run(out)
    raw = out.read_bytes()
    assert pin == sha(raw) and out.stat().st_mode & 0o777 == 0o600
    assert not app.parse(raw)["production_authorized_by_report"]
    monkeypatch.setattr(probe, "perf_counter_ns", lambda: pytest.fail("retimed"))
    assert app.run(out, verify=pin) == pin
    with pytest.raises(Invalid):
        app.run(out, verify="0" * 64)
    with pytest.raises(Invalid):
        app.run(out)
    for attack in (
        "identity",
        "result",
        "cost",
        "timing_count",
        "summary",
        "extra",
        "duplicate",
    ):
        doc = app.parse(raw)
        row = doc["rows"][0]
        if attack == "identity":
            row["sha256"][0] = "1" * 64
        elif attack == "result":
            row["guard"]["winner"] = False
        elif attack == "cost":
            row["elapsed_ns"]["base"][0] = True
        elif attack == "timing_count":
            row["elapsed_ns"]["guard"].pop()
        elif attack == "summary":
            doc["summary"]["all"]["guard"]["cost_ns"]["total"] += 1
        elif attack == "duplicate":
            doc["rows"][1] = row
        else:
            row["text"] = "synthetic"
        changed = encode(doc)
        out.write_bytes(changed)
        with pytest.raises(Invalid):
            app.run(out, verify=sha(changed))
