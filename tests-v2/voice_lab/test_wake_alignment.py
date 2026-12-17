"""Synthetic-only checks, without Piper models, external audio or inference."""

import sys
from types import SimpleNamespace as Obj

import numpy as np
import pytest

import wake_alignment as app
import wake_alignment_map as align
from experiment import Invalid

text = app.text
M = app.vp.MARGIN
H = app.duration.STEP


def examples():
    base = tuple(
        text.Example(line, v, p)
        for i, d in enumerate(text.DESTINATIONS)
        for line in text._group(i, d)
        for v in range(3)
        for p in text.PROFILES
    )
    extra = tuple(
        text.Example(line, v, p)
        for line in app.pairs._scripts(base)
        for v in range(3)
        for p in text.PROFILES
    )
    return base + extra


def fake_parts(e):
    phrases = e.line.parts() if e.pause_ms else (e.line.text,)
    return [
        align.Part(1000, tuple((10 * i, 10 * i + 8) for i in range(len(t.split()))))
        for t in phrases
    ]


def test_all_registered_scripts_preserve_labels_and_pause_positions():
    bank = examples()
    assert len(bank) == 3240
    observed = set()
    for e in bank:
        parts = fake_parts(e)
        size = 2 * M + len(parts) * 1000 + 16 * e.pause_ms
        marks = align.spans(e, parts, size)
        assert tuple(x[0] for x in marks) == app.mapping.decode.labels(e)
        assert marks[0][1] == M and marks[-1][2] <= size - M
        assert all(a[2] <= b[1] for a, b in zip(marks, marks[1:]))
        if e.pause_ms:
            second = 1 + int(e.line.role == "quote")
            assert marks[second][1] == M + 1000 + 16 * e.pause_ms
        for (token, a, b), (s, first, last) in zip(marks, align.layout(e), strict=True):
            assert token == s and b - a == (last - first - 1) * 10 + 8
            if app.mapping.decode.TOKENS[token] in ("on", "off"):
                expected = 2 if " no me " in e.line.text else 1
                assert last - first == expected
        observed.add((e.line.role, e.voice, e.profile, e.pause_ms))
    assert len(observed) == 9 * 3 * 2 * 4


def chunk(phones, wide=False):
    ids = {ch: [i] for i, ch in enumerate(dict.fromkeys("^_$" + phones))}
    if wide:
        ids["a"] += [90]
        ids["_"] += [91]
    encoded = []
    for sym in "^" + phones:
        encoded.extend(ids[sym] + ids["_"])
    encoded += ids["$"]
    n = len(encoded) * H
    meta = dict(
        phonemes=list(phones),
        ids=encoded,
        effective_ids=encoded.copy(),
        samples=n,
        graph_samples=n,
    )
    return meta, [1] * len(encoded), ids


def test_symbol_offsets_include_separators_not_outer_punctuation():
    c, d, m = chunk("ˈa, b.")
    assert align.native_words("A, B", [c], [d], m) == [(2 * H, 6 * H), (10 * H, 12 * H)]
    c, d, m = chunk("a b", wide=True)
    assert align.native_words("A B", [c], [d], m) == [(3 * H, 7 * H), (10 * H, 13 * H)]


def test_resample_ceil_at_native_boundaries_and_left_right_trim():
    c, d, m = chunk("a b")
    p = align.part("A B", [c], [d], m, 22050, 500, 820)
    assert p.words == ((0, 244), (615, 820))
    with pytest.raises(align.Unaligned, match="trimmed_word"):
        align.part("A B", [c], [d], m, 22050, 1000, 820)


def test_chunk_boundaries_use_exact_cumulative_sample_origin():
    c, d, m = chunk("a")
    assert align.native_words("A A", [c, c], [d, d], m) == [
        (2 * H, 4 * H),
        (7 * H, 9 * H),
    ]


@pytest.mark.parametrize(
    "bad", ["missing", "id", "blank", "extent", "unknown", "comma", "fusion"]
)
def test_uncertain_phone_boundaries_are_never_interpolated(bad):
    c, d, m = chunk("a, b")
    source = "A, B"
    if bad == "missing":
        del m["a"]
    if bad == "id":
        c["effective_ids"][0] += 1
    if bad == "blank":
        m["_"] = []
    if bad == "extent":
        c["graph_samples"] += 1
    if bad == "unknown":
        c["phonemes"][-1] = "?"
    if bad == "comma":
        source = "A B"
    if bad == "fusion":
        source = "A, B C"
    with pytest.raises(align.Unaligned):
        align.native_words(source, [c], [d], m)


def test_zero_duration_for_entire_word_is_a_discard():
    c, d, m = chunk("a")
    d[2] = d[3] = 0
    d[0] = 3
    with pytest.raises(align.Unaligned, match="empty_word"):
        align.native_words("A", [c], [d], m)


@pytest.mark.parametrize(
    "fault", [None, "audio", "extent", "fraction", "negative", "nan"]
)
def test_tapped_graph_cannot_replace_the_original(fault):
    feed = {"input": np.array([[1, 2]], dtype=np.int64)}
    x = np.zeros((1, 1, 2 * H), dtype=np.float32)
    measured = x.copy()
    counts = np.ones((1, 1, 2), dtype=np.float32)
    if fault == "audio":
        measured[0, 0, 0] = 0.01
    if fault in ("extent", "fraction", "negative", "nan"):
        counts[0, 0, 0] = {"extent": 2, "fraction": 0.5, "negative": -1, "nan": np.nan}[
            fault
        ]
    seen = []

    def run(outputs, values):
        seen.append(values is feed)
        return [measured, counts]

    original = [x]
    tap = app._Observed(Obj(run=lambda *args: original), Obj(run=run))
    assert tap.run(None, feed) is original and seen == [True]
    if fault is None:
        assert tap.rows == [[1, 1]]
    else:
        assert tap.rows[0] in ("of9_extent", "of9_duration", "of9_changed_audio")


def test_actual_render_probe_trim_and_split_mapping(monkeypatch):
    c, d, m = chunk("a b")
    frames = np.ones((1, 1, len(d)), dtype=np.float32)
    x = np.zeros((1, 1, c["samples"]), dtype=np.float32)
    x[0, 0, 600:-600] = 0.5
    tap = app._Observed(
        Obj(run=lambda *args: [x]), Obj(run=lambda *args: [x.copy(), frames])
    )
    probe = app.signal._Probe(tap)

    def stream(value, syn_config):
        args = dict(
            input=np.array([c["ids"]], dtype=np.int64),
            input_lengths=np.array([len(d)], dtype=np.int64),
            scales=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        )
        samples = probe.run(None, args)[0].reshape(-1)
        yield Obj(
            audio_float_array=samples,
            phonemes=c["phonemes"],
            phoneme_ids=c["ids"],
            sample_rate=16000,
            sample_channels=1,
            sample_width=2,
        )

    cfg = Obj(sample_rate=16000, phoneme_id_map=m)
    engine = Obj(config=cfg, synthesize=stream)
    monkeypatch.setitem(
        sys.modules, "scipy.signal", Obj(resample_poly=lambda x, u, d: x)
    )
    voice = app._Voice(engine, probe, tap, None)
    pcm, info = voice.render("A B")
    assert pcm.tobytes() == x[0, 0, 120:-120].tobytes()
    assert info.words == ((2 * H - 120, 4 * H - 120), (6 * H - 120, 8 * H - 120))
    pcm, info = voice.render("A B C")
    assert info.cause == "word_count" and pcm.tobytes() == x[0, 0, 120:-120].tobytes()
    with pytest.raises(Invalid, match="wn3a_trim"):
        app._trim([x.reshape(-1)], 16000, pcm + 0.25)


def test_pairing_restores_unsorted_bank_and_counts_discarded_profiles(monkeypatch):
    selected = [e for e in examples() if e.line.group < 4]

    def mixed(e, pcm=None):
        n = 2 * M + len(fake_parts(e)) * 1000 + e.pause_ms * 16
        return bytes([text.PROFILES.index(e.profile)]) * (2 * n)

    bank = [(e, mixed(e)) for e in reversed(selected)]
    calls = []

    class Voice:
        def line(self, e):
            calls.append(e.key)
            parts = fake_parts(e)
            n = 2 * M + len(parts) * 1000 + e.pause_ms * 16
            if e.line.role == "rival":
                return None, None, "word_count"
            return None, align.spans(e, parts, n), None

    # Preserve the profile byte comparison and the manufactured signal length.
    monkeypatch.setattr(app, "_voice", lambda *args: Voice())
    monkeypatch.setattr(app.vp, "mix", mixed)
    spans, report = app._evaluate(bank, None, 4, False)
    assert len(calls) == 108 and len(spans) == 216
    assert report["pcm_equal"] == 216 and report["aligned"] == 192
    assert report["causes"] == dict(word_count=24)
    assert report["by_role"]["rival"]["aligned"] == 0
    assert all(s["count"] == 72 for s in report["by_voice"].values())
    assert [row["index"] for row in report["unaligned"]] == [
        i for i, s in enumerate(spans) if s is None
    ]
    for (e, _), marks in zip(bank, spans, strict=True):
        if marks is None:
            assert e.line.role == "rival"
        else:
            assert tuple(t[0] for t in marks) == align.decode.labels(e)
    bank[0] = (bank[0][0], b"changed")
    with pytest.raises(Invalid, match="wn3a_pcm"):
        app._evaluate(bank, None, 4, False)
