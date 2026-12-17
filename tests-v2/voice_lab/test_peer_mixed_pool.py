"""HF15-P with generated arrays in RAM and a synthetic HF6 inference tape."""

import hashlib
import struct

import numpy as np
import pytest

import peer_mixed_pool as mixed
import peer_phase as phase
import peer_voice as hf
from experiment import Invalid
from hybrid_run import sha
from peer_phase_events import Check

LEVELS = ("0.004", "0.012")


@pytest.fixture(scope="module")
def sealed(tmp_path_factory):
    """Exercise the HF6 catalog itself, substituting its file inputs only."""
    root = tmp_path_factory.mktemp("in_memory").resolve()
    rng = np.random.default_rng(61415)
    cases, arrays = {}, {}
    for voice in range(3):
        for item in (0, 1, 18, 43, 55, 56):
            for p, profile in enumerate(("near", "far")):
                key = f"tune-{voice}-{item:03}-{p}"
                onset = 29440 + len(cases)
                end = onset + 2560 + 13 * len(cases)
                n = end + 29440
                x = rng.integers(-100, 101, n, dtype="<i2")
                x[onset:end] *= 12
                arrays[key] = x.astype("<f4") / np.float32(32768)
                cases[key] = dict(
                    schema="nexa-synthetic-v1",
                    id=key,
                    split="tune",
                    onset=onset,
                    end=end,
                    profile=profile,
                    samples=n,
                )
    with pytest.MonkeyPatch.context() as patch:
        for module in (phase, hf):
            patch.setattr(module, "read", lambda path, limit: path.stem)
        patch.setattr(hf.ep, "grid", lambda *_: (cases, hf.TUNE))
        patch.setattr(hf.ep, "pcm", lambda key, _: arrays[key])
        signature = hf._seal(pin for pin, _, _ in hf.windows(root))
        patch.setattr(phase, "SERIES", signature)
        catalog = phase._catalog(root)
    assert not list(root.iterdir())
    return catalog, signature


@pytest.fixture
def catalog(sealed, monkeypatch):
    (sources, controls, anchors), signature = sealed
    monkeypatch.setattr(phase, "SERIES", signature)

    def forbidden(*args):
        pytest.fail("unexpected regeneration, evaluation, model load or file input")

    for module, names in (
        (phase, ("_catalog", "_evaluate", "read")),
        (hf, ("_engine", "windows", "read", "peaks")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    return (
        [(v, i, p, row.copy(), x) for v, i, p, row, x in sources],
        [(x, m.copy()) for x, m in controls],
        anchors.copy(),
    )


class Witness:
    seen = None

    def observe(self, index, delta, pcm, padded=False):
        self.seen = index, delta, pcm
        return Check(True, padded, not np.any(pcm))


def test_order_gain_and_half_open_edges_of_every_source(catalog):
    witness = Witness()
    stream = mixed.trials(catalog, witness)
    for index in range(72):
        t = next(stream)
        _, item, profile, row, src = catalog[0][index // 2]
        level = LEVELS[index % 2]
        mark = row["onset"]
        assert t[:-1] == (index, item, profile, level, row["end"] - mark)
        view = src[mark - 1600 : mark - 1600 + 32000].astype(float)
        gain = float(level) * 32768 / np.sqrt(np.mean(view**2))
        for end in (
            0,
            1,
            31999,
            32000,
            mark + 30400,
            len(src),
            len(src) + 1,
            len(src) + 32000,
        ):
            delta = end - mark
            obs = t.lookup(delta)
            assert witness.seen[:2] == (index, delta)
            expected = np.zeros(32000, dtype="<i2")
            a, b = max(0, end - 32000), min(end, len(src))
            expected[a + 32000 - end : b + 32000 - end] = np.rint(
                src[a:b].astype(float) * gain
            ).clip(-32768, 32767)
            np.testing.assert_array_equal(witness.seen[2], expected)
            assert obs == Check(
                True, end < 32000 or end > len(src), not np.any(expected)
            )
    for index, (pcm, meta) in enumerate(catalog[1], start=72):
        t = next(stream)
        assert t[:-1] == (index, -1, meta["family"], meta["level"], 0)
        assert t.level in (*LEVELS, "fixed")
        assert not t.lookup(-1).padded
        assert witness.seen[:2] == (index, 31999)
        np.testing.assert_array_equal(witness.seen[2], np.roll(pcm, 1))
    assert next(stream, None) is None


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "grid"),
        ("extra", "grid"),
        ("unanchored_order", "source"),
        ("bad_mark", "source"),
        ("wrong_id", "source"),
        ("nan", "source"),
        ("late_anchor", "anchor"),
        ("edge", "series"),
        ("last_control", "series"),
        ("control_order", "control"),
        ("take", "take"),
        ("level", "control"),
    ],
)
def test_no_first_trial_until_last_anchor_and_control_are_checked(
    catalog, fault, reason
):
    sources, controls, anchors = catalog
    if fault == "missing":
        sources.pop()
    elif fault == "extra":
        controls.append(controls[0])
    elif fault == "unanchored_order":
        sources[-2:] = reversed(sources[-2:])
    elif fault == "bad_mark":
        sources[-1][3]["end"] += 1
    elif fault == "wrong_id":
        sources[-1][3]["id"] = "unknown"
    elif fault == "nan":
        x = sources[-1][-1].copy()
        x[-1] = np.nan
        sources[-1] = (*sources[-1][:-1], x)
    elif fault == "late_anchor":
        anchors[2, "mention", "far", "0.012"] = "0" * 64
    elif fault == "edge":
        x = sources[-3][-1].copy()
        x[2000] = -1
        sources[-3] = (*sources[-3][:-1], x)
    elif fault == "last_control":
        pcm, meta = controls[-1]
        controls[-1] = np.roll(pcm, 1), meta
    elif fault == "control_order":
        controls[-2:] = reversed(controls[-2:])
    elif fault == "take":
        controls[0][1]["take"] = False
    elif fault == "level":
        controls[-1][1]["level"] = 0.004
    witness = Witness()
    with pytest.raises(Invalid, match=f"^hf15_{reason}$"):
        next(mixed.trials(catalog, witness))
    assert witness.seen is None


def _exercise(catalog, pool):
    for t in mixed.trials(catalog, pool):
        if t.index == 0:
            assert t.lookup(-29440) == Check(False, True, True)
            assert t.lookup(-29440) == t.lookup(-29441)
        elif t.index == 72:
            assert t.lookup(-1) == t.lookup(31999) == Check(True)
        elif t.index == 108:
            assert t.lookup(0) == t.lookup(32000) == Check(False, False, True)
    return mixed.receipt(pool)


def test_exact_receipt_and_effective_queries_across_both_caches(
    catalog, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    calls = []
    silence = np.zeros(32000, "<i2")
    white = np.roll(catalog[1][0][0], 1)
    scores = np.zeros((2, 25), "<f4")
    scores[0, :2] = scores[1, -3:] = 0.5

    def peaks(session, pcm):
        calls.append(sha(pcm.tobytes()))
        return scores[len(calls) - 1]

    monkeypatch.setattr(hf, "peaks", peaks)
    pool = phase.Pool(session=object())
    actual = _exercise(catalog, pool)
    zeros, noise = sha(silence.tobytes()), sha(white.tobytes())
    assert calls == [zeros, noise]
    trace = hashlib.sha256()
    for index, delta, pin in (
        (0, -29440, zeros),
        (0, -29441, zeros),
        (72, 31999, noise),
        (108, 0, zeros),
    ):
        trace.update(struct.pack("<Iq", index, delta) + bytes.fromhex(pin))
    assert actual == dict(
        unique_windows=2,
        calls=124,
        pcm_order=sha(f"{zeros}\n{noise}\n".encode()),
        lookup=trace.hexdigest(),
        peaks=sha(scores.tobytes()),
    )
    assert bytes(pool.scores) == scores.tobytes()
    assert _exercise(catalog, phase.Pool(prior=bytes(pool.scores))) == actual
    # A valid changed score below threshold preserves every decision but not the seal.
    scores[0, -1] = 0.25
    assert _exercise(catalog, phase.Pool(prior=scores.tobytes())) == {
        **actual,
        "peaks": sha(scores.tobytes()),
    }
    assert calls == [zeros, noise] and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "change,reason",
    [
        ("short", "missing"),
        ("long", "unused"),
        ("spare", "unused"),
        ("negative", "scores"),
        ("high", "scores"),
        ("nan", "scores"),
        ("empty", "count"),
        ("budget", "count"),
    ],
)
def test_malformed_replay_cannot_seal(monkeypatch, change, reason):
    scores = np.zeros(25, "<f4")
    if change in ("negative", "high", "nan"):
        scores[-1] = {"negative": -0.1, "high": 1.1, "nan": np.nan}[change]
    data = scores.tobytes()
    if change == "short":
        data = data[:-1]
    elif change == "long":
        data += b"\0"
    elif change == "spare":
        data *= 2
    elif change == "budget":
        monkeypatch.setattr(phase, "LIMIT", len(data) - 1)
    elif change == "empty":
        data = b""
    pool = phase.Pool(prior=data)
    with pytest.raises(Invalid, match=f"^hf6_{reason}$"):
        if change != "empty":
            pool.observe(0, 0, np.zeros(hf.N, "<i2"))
        mixed.receipt(pool)


def test_identical_peak_bytes_do_not_hide_wrong_window_or_effective_query_order():
    def seal(deltas):
        pool = phase.Pool(prior=bytes(2 * phase.STRIDE))
        for delta in deltas:
            pool.observe(71, delta, np.full(hf.N, delta % 2, "<i2"))
        return mixed.receipt(pool)

    forward = seal([0, 1])
    reverse = seal([1, 0])
    same_windows = seal([0, 1, 2])
    assert forward["peaks"] == reverse["peaks"] == same_windows["peaks"]
    assert forward["pcm_order"] == same_windows["pcm_order"] != reverse["pcm_order"]
    assert len({s["lookup"] for s in (forward, reverse, same_windows)}) == 3
