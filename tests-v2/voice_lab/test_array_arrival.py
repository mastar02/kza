"""Synthetic controls for PR8: channel generation, room labels and replay."""

import copy
import json

import numpy as np
import pytest

import array_arrival as run
import array_arrival_score as score
import array_arrival_signals as synth
import array_noise
import experiment as exp


def masks(n):
    return np.fromiter(array_noise._masks(n), dtype=np.uint32, count=n)


@pytest.mark.parametrize("seed", [0, 1, 0xFFFFFFFE, 0xFFFFFFFF])
def test_control_matches_the_frozen_pr7_control(seed):
    x = np.zeros(5 * 1280, dtype=np.float32)
    x[98:3420] = np.linspace(-0.5, 0.5, 3420 - 98)
    m = masks(x.size)
    expected = array_noise.channels(x, seed, m)["gain"]
    actual = synth.channels(x, 3420, seed, m, "frames")
    assert [synth.digest(y) for y in actual] == expected
    assert all(not y.flags.writeable for y in actual)


@pytest.mark.parametrize(
    "mix,delays", [("echo", [0, 112, 272, 432]), ("skew", [224, 112, 352, 672])]
)
def test_echo_offsets_signed_taps_and_clock_shift(mix, delays):
    x = np.zeros(3200, dtype=np.float32)
    m = masks(x.size)
    base = synth.channels(x, 101, 71, m, mix)
    x[100] = 0.5
    out = synth.channels(x, 101, 71, m, mix)
    for i, d in enumerate(delays):
        taps = [
            100 + d,
            100 + d + [113, 163, 229, 281][i],
            100 + d + [347, 461, 557, 631][i],
        ]
        changed = out[i] - base[i]
        assert np.flatnonzero(changed).tolist() == taps
        factor = [1, 0.47, 0.27, 0.15][i] * [0.55, 1.95, 1.1, 1][i]
        assert np.allclose(changed[taps], np.array([0.375, 0.09375, -0.03125]) * factor)


def test_tail_and_source_range_fail_closed():
    x = np.zeros(3000, dtype=np.float32)
    with pytest.raises(exp.Invalid):
        synth.channels(x, 3000 - 672 - 630, 17, masks(3000), "skew")
    x[-1] = np.inf
    with pytest.raises(exp.Invalid):
        synth.channels(x, 1, 17, masks(3000), "direct")


def test_only_pcm_reaches_gcc_and_winner_is_demapped(monkeypatch):
    waves = tuple(np.full(2048, i, dtype=np.float32) for i in range(4))

    def gcc(x):
        assert isinstance(x, tuple)
        assert all(a is waves[i] for a, i in zip(x, [2, 3, 1, 0], strict=True))
        return dict(winner=3, reason="winner", pairs=[12] * 6, residual=0)

    monkeypatch.setattr(synth.arrival_estimate, "estimate", gcc)
    read = synth.blind(waves, [2, 3, 1, 0])
    assert read["role"] == 0 and read["winner"] == 3 and read["elapsed_ns"] > 0
    with pytest.raises(exp.Invalid):
        synth.blind(waves, [0, 0, 2, 3])


@pytest.mark.parametrize("broken", ["calls", "published"])
def test_crop_digest_binds_rotated_audio_and_verifier(broken):
    channels = tuple(np.arange(i, 3000 + i, dtype=np.float32) for i in range(4))
    pcm = synth.digest(channels[3][1280:2560])
    row = dict(
        rotation=3,
        published=[dict(room=2, start=1280, end=2560, pcm=pcm)],
        calls=[dict(starts=[None, None, 1280, None], samples=1280, pcm=pcm)],
    )
    synth.verify_crops(row, channels)
    row[broken][0]["pcm"] = synth.digest(channels[2][1280:2560])
    with pytest.raises(exp.Invalid):
        synth.verify_crops(row, channels)


def test_coverage_considers_subframe_delays_first_cut_and_reflections():
    s = dict(onset=1000, end=6000)
    first = dict(room=2, start=1112, end=6112, cut=False)
    assert score._covered(s, "echo", 1, first)
    for override in (dict(cut=True), dict(start=1113), dict(end=6111)):
        assert not score._covered(s, "echo", 1, first | override)
    assert not score._covered(s, "frames", 1, first)


def fake_row(i, rotation, reverse):
    room = dict(opens=[], pending_capture=0, pending_send=0)
    clip = dict(
        room=rotation, start=0, end=10000, kind="primary", cut=False, ambiguous=False
    )
    rooms = [copy.deepcopy(room) for _ in range(4)]
    rooms[rotation]["opens"] = [dict(frame=0)]
    return dict(
        index=4 * i + 1,
        rotation=rotation,
        reverse=reverse,
        published=[clip],
        rooms=rooms,
    )


def scenes(i):
    def one():
        return (
            dict(role=0, reason="winner", elapsed_ns=5),
            [fake_row(i, r, b) for r in range(4) for b in (False, True)],
        )

    return {mix: one() for mix in synth.MIXES}


def sample(i):
    number = i % 24 if i % 24 < 19 else i % 24 + 34
    return dict(id=f"tune-{i//24}-{number:03}-0", onset=2000, end=6000)


def test_first_publication_distinguishes_duplicate_pending_wrong_and_tie():
    bundle = scenes(0)
    rows = bundle["direct"][1]
    rows[0]["published"] *= 2
    rows[1]["published"].clear()
    rows[1]["rooms"][0]["pending_send"] = 1
    rows[2]["published"][0]["room"] = 3
    rows[3]["rooms"][0]["opens"] = [dict(frame=0)]
    rows[4]["published"][0]["ambiguous"] = True
    rows[5]["published"].clear()
    result = score.Results()
    paired = result.add(sample(0), dict(profile="gain"), 0, bundle)
    obs = paired["scenes"]["direct"]["observations"]
    assert [v["status"] for v in obs] == [
        "correct",
        "pending",
        "wrong",
        "correct",
        "ambiguous",
        "absent",
        "correct",
        "correct",
    ]
    assert obs[0]["counters"]["multiple"] and obs[3]["counters"]["origin_in_tie"]
    assert result.total["direct/directed"]["correct_single_intact"] == 3
    assert result.orders["direct/directed"]["first_changed"] == 3
    assert result.pairs["frames_direct/directed"]["lost"] == 5
    assert result.pairs["direct_attenuated/directed"]["gained"] == 5


def test_probe_never_awards_a_room_to_a_control_or_pools_rotations():
    result = score.Results()
    for i in range(72):
        result.add(sample(i), dict(profile="gain"), i, scenes(i))
    report = result.report()
    assert report["sources"] == {"directed": 51, "control": 21}
    for mix in synth.MIXES:
        assert report["probe"][mix + "/control"]["indicated"] == 21
        assert report["probe"][mix + "/control"]["correct"] == 0
        assert report["probe"][mix + "/directed"]["correct"] == 51
        assert report["timelines"][mix + "/control"]["clear_exposure"] == 168
        assert report["timelines"][mix + "/directed"]["correct_single_intact"] == 408
        assert report["paired_orders"][mix + "/directed"]["pairs"] == 204


@pytest.mark.parametrize("bad", ["reverse", "rotation", "index", "short", "order"])
def test_order_and_inventory_fail_closed(bad):
    bundle = scenes(0)
    if bad == "short":
        bundle["frames"][1].pop()
    elif bad == "order":
        bundle = dict(reversed(tuple(bundle.items())))
    else:
        bundle["frames"][1][0][bad] = 3
    with pytest.raises(exp.Invalid):
        score.Results().add(sample(0), dict(profile="gain"), 0, bundle)
    with pytest.raises(exp.Invalid):
        score.Results().report()


@pytest.mark.parametrize("bad", [None, True, 0, -1, 0.25, 2**63])
def test_invalid_timing_is_never_reused(bad):
    stored = {mix: dict(probe=dict(elapsed_ns=bad)) for mix in synth.MIXES}
    with pytest.raises(exp.Invalid):
        run._restore_costs(scenes(0), json.dumps(dict(scenes=stored)))


def test_predicted_arrival_is_recomputed_not_copied():
    stored = {
        mix: dict(probe=dict(elapsed_ns=99, role=1, reason="weak_pair"))
        for mix in synth.MIXES
    }
    current = scenes(0)
    run._restore_costs(current, json.dumps(dict(scenes=stored)))
    assert all(
        pair[0] == dict(role=0, reason="winner", elapsed_ns=99)
        for pair in current.values()
    )


def test_pr5_comparison_rejects_an_extra_change():
    path = "crates/nexa-audiod/src/hw/onnx/mod.rs"
    old = dict(
        source=dict(
            git="f2b817f2176a48a0d7bf36ce125b68d46e52e5e3",
            files={
                path: "a2737f3e74ccdc50e12c4a61a3991f0c65490fb2f978baaabeb928955598deec"
            },
        ),
        files={"links": "x"},
    )
    repeat = dict(
        source=dict(
            git=run.PROTOCOL,
            files={
                path: "afc5f38d54953563480b7c60974899b927ddcff44af12852246aa5162da0f59b"
            },
        ),
        files={"links": "x"},
    )
    run._compare(old, repeat)
    for bad in (
        dict(files={"links": "y"}),
        dict(source=repeat["source"] | {"ignored": True}),
    ):
        with pytest.raises(exp.Invalid):
            run._compare(old, repeat | bad)
