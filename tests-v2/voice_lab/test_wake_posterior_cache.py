"""WN6. Synthetic fixtures only. Reconstruct positions independently of the cache."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_posterior_cache as c


def clip(frames=1):
    return ((np.arange(frames * c.old.data.F, dtype=np.int32) % 65536) - 32768).astype(
        np.float32
    ) / np.float32(32768)


def probability(x, k):
    v = np.zeros((c.char.steps(len(x)), 41), dtype=np.float32)
    v[:, k] = 1
    return v


def test_manifest_is_pinned_to_the_same_split():
    assert c.source()["inputs"] == c.WN5
    assert c.WIDTH == 41 and c.char.BLANK == 0 and c.TOTAL == 7344 + 540


def test_forward_exact_input_and_all_steps():
    a = clip(3)
    y = np.full((1, 11, 41), -10000, np.float32)
    y[:, :, 4] = 10000
    y[0, 4, :] = 0
    original = y.copy()

    def run(outputs, input):
        assert outputs == ["logits"]
        assert input.keys() == {"input_values"}
        assert np.array_equal(
            input["input_values"],
            ((a - a.mean()) / np.sqrt(a.var() + np.float32(1e-7)))[None, :],
        )
        return [y]

    p = c.posterior(NS(run=run), a)
    assert p.shape == (11, 41) and p.dtype == np.float32 and p.flags.c_contiguous
    assert np.allclose(p[4], 1 / 41)
    assert np.array_equal(np.delete(p, 4, axis=0)[:, 4], np.ones(10))
    assert np.array_equal(y, original)


@pytest.mark.parametrize(
    "x",
    [
        None,
        clip()[:-1],
        clip(130),
        clip().astype(np.float64),
        clip().reshape(-1, 2),
        np.full(1280, 0.1, np.float32),
        np.ones(1280, np.float32),
        np.full(1280, np.nan, np.float32),
    ],
)
def test_reject_non_grid_before_encoder(x):
    with pytest.raises(Invalid, match="wn6_clip"):
        c.posterior(None, x)


@pytest.mark.parametrize(
    "outputs",
    [
        [],
        [np.ones((1, 3, 41))],
        [np.zeros((3, 41), np.float32)],
        [np.zeros((1, 4, 41), np.float32)],
        [np.zeros((1, 3, 40), np.float32)],
        [np.full((1, 3, 41), np.inf, np.float32)],
    ],
)
def test_wrong_encoder(outputs):
    with pytest.raises(Invalid, match="^wn6_logits$" if outputs else "^wn6_output$"):
        c.posterior(NS(run=lambda *_: outputs), clip())


@pytest.mark.parametrize(
    "x",
    [
        np.zeros((3, 41), np.float32),
        np.full((3, 41), np.nan, np.float32),
        np.ones((3, 41), np.float32),
        np.zeros((0, 41), np.float32),
        np.full((3, 41), 1 / 41),
        np.full((3, 41), 1 / 41, np.float32)[:, ::-1],
    ],
)
def test_raw_categorical_rejection(x):
    with pytest.raises(Invalid, match="^wn6_probability$"):
        c._prob(x, len(x))


@pytest.mark.parametrize(
    "frames,pattern",
    [
        (1, "floor"),
        (2, "constant"),
        (3, "alternating"),
        (11, "random"),
        (103, "random"),
    ],
)
def test_encoder_agrees_with_original_s16_reader(frames, pattern):
    n = 1280 * frames
    if pattern == "floor":
        raw = np.resize(np.array([-1, 0, 1], dtype="<i2"), n)
    elif pattern == "constant":
        raw = np.zeros(n, dtype="<i2")
    elif pattern == "alternating":
        raw = np.resize(np.array([-32768, 32767], dtype="<i2"), n)
    else:
        raw = np.random.default_rng(602).integers(-32768, 32768, size=n, dtype="<i2")
    visits = []

    def run(names, feed):
        assert names == ["logits"]
        visits.append(feed["input_values"].tobytes())
        values = (
            np.random.default_rng(260)
            .normal(size=(1, 4 * frames - 1, 41))
            .astype(np.float32)
        )
        return [values]

    session = NS(run=run)
    prefix = NS(
        columns=list(range(41)),
        posterior=lambda rows: np.array(
            [list(row.values()) for row in rows], dtype=np.float32
        ),
        greedy=list,
    )
    engine = NS(np=np, session=session, width=41, prefix=prefix)
    dist, greedy = c.char.Engine.__call__(engine, raw.tobytes())
    result = c.posterior(session, raw.astype(np.float32) / np.float32(32768))
    assert len(visits) == 2 and visits[0] == visits[1]
    assert dist.tobytes() == result.tobytes()
    assert greedy == result.argmax(1).tolist()
    assert result.shape == (4 * frames - 1, 41)


def fixture():
    a, b = clip(), clip(2)
    split = c.old.data.Split(
        [(a, "off")],
        [(b, "reject")],
        [("a", "quote", "reject", b), ("a", "on", "on", None)],
        {},
        set(),
        set(),
    )
    slots = [("held", 0, sha(b.tobytes()), b), ("train", 0, sha(a.tobytes()), a)]
    return split, slots, [probability(b, 2), probability(a, 4)]


def test_binding_does_not_shift_unobserved_diagnostics():
    split, slots, values = fixture()
    result = c._bind(split, slots, values)
    assert result.train[0][0] is values[1] and result.held[0][0] is values[0]
    assert result.diagnostics[0][-1] is result.held[0][0]
    assert result.diagnostics[1][-1] is None
    assert split.train[0][0].ndim == 1
    with pytest.raises(Invalid):
        c._bind(split, [("held", 1, None, None), slots[1]], values)


def test_never_learn_a_transfer_window_from_a_different_partition():
    _, slots, values = fixture()
    with pytest.raises(Invalid, match="wn6_overlap"):
        c._format(
            [slots[0], ("train", 0, None, slots[0][-1])], [values[0], values[0].copy()]
        )


def test_rebuild_closed_and_unobserved_windows(monkeypatch):
    split, slots, _ = fixture()
    clips = [slots[0][-1], slots[1][-1], None]
    entries = [
        ("a", 0, "held", "quote", "reject", b"0"),
        ("a", 1, "train", "off", "off", b"1"),
        ("a", 2, "held", "on", "on", b"2"),
    ]

    def window(session, pcm, *, fit):
        assert fit
        return {}, clips[int(pcm)]

    schedule = [
        [*entry[:5], sha(entry[5]), {}, None if x is None else sha(x.tobytes())]
        for entry, x in zip(entries, clips, strict=True)
    ]
    split.inventory["schedule_sha256"] = sha(encode(schedule))
    split.windows = {slot[2] for slot in slots}
    monkeypatch.setattr(c.old.data.endpoint, "window", window)
    monkeypatch.setattr(c.old.data, "features", lambda x: x)
    assert len(c._clips(None, split, entries)) == 2
    split.inventory["schedule_sha256"] = "a" * 64
    with pytest.raises(Invalid, match="wn6_schedule"):
        c._clips(None, split, entries)
    clips[0] = clip()
    with pytest.raises(Invalid, match="wn6_align"):
        c._clips(None, split, entries)


def setup(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    split, slots, values = fixture()
    monkeypatch.setattr(c, "TOTAL", 2)
    monkeypatch.setattr(c, "BLOCK", 1)
    monkeypatch.setattr(c, "source", lambda: {"test": True})
    monkeypatch.setattr(c, "paths", lambda *_: None)
    monkeypatch.setattr(c, "engine", lambda *_: (None, {}))
    monkeypatch.setattr(c, "_cold", lambda *_: (split, slots))
    monkeypatch.setattr(c, "upstream", lambda *_: None)
    monkeypatch.setattr(c.exp, "source", lambda: {"git": "a" * 40})
    order = []

    def posterior(session, pcm):
        order.append(len(pcm))
        return values[0] if len(pcm) > 1280 else values[1]

    monkeypatch.setattr(c, "posterior", posterior)
    pins = [c.run(root, i) for i in (1, 2)]
    assert order == [2560, 1280, 1280, 2560]
    return root, pins


def test_identical_payloads_distinct_receipts(tmp_path, monkeypatch):
    root, pins = setup(tmp_path, monkeypatch)
    _, sa = c.verified(root, pins, "a" * 40)
    _, sb = c.verified(root, pins, "a" * 40, replica=2)
    assert sa == sb and pins[0] != pins[1]
    with pytest.raises(Invalid):
        c.verified(root, pins[::-1], "a" * 40)
    with pytest.raises(Invalid):
        c.verified(root, pins, "b" * 40)
    with pytest.raises(Invalid):
        c.run(root, 1)


@pytest.mark.parametrize(
    "mode",
    [
        "truncate",
        "append",
        "valid_swap",
        "receipt",
        "extra",
        "world",
        "shard_swap",
        "drift",
        "percentile",
    ],
)
def test_corrupted_replicas(tmp_path, monkeypatch, mode):
    root, pins = setup(tmp_path, monkeypatch)
    folder = root / c.BINS[1]
    p = folder / "steps-0000.f32le"
    r = folder / c.REPORT
    if mode == "truncate":
        p.write_bytes(p.read_bytes()[:-1])
    elif mode == "append":
        p.write_bytes(p.read_bytes() + b"ab")
    elif mode == "valid_swap":
        p.write_bytes(probability(clip(2), 4).tobytes())
    elif mode == "receipt":
        r.write_bytes(r.read_bytes() + b" ")
    elif mode == "extra":
        (folder / "unexpected").touch()
    elif mode == "world":
        p.chmod(0o644)
    elif mode == "shard_swap":
        p.write_bytes((folder / "steps-0001.f32le").read_bytes())
    else:
        row = c.store.record(r.read_bytes(), "fixture")
        if mode == "drift":
            _, slots, values = fixture()
            values[0] = probability(clip(2), 6)
            files, row["frames"] = c._format(slots, values)
            p.write_bytes(files[p.name])
            row["semantic_sha256"] = sha(encode(row["frames"]))
        if mode == "percentile":
            row["performance"]["p99"] = -1
        r.write_bytes(encode(row))
        pins[1] = sha(r.read_bytes())
    with pytest.raises(Invalid):
        c.verified(root, pins, "a" * 40)
