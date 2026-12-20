"""WLA6-I. Sealed synthetic scores and generated integer test signals only."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_initial_coverage as fixture
import test_transfer_score as ba1
import whisper_edges_inputs as edges

matrix = ba1.matrix
F = edges.voice.FRAME
V = edges.design
B = edges.transfer.bank


def _wave(i):
    samples = np.repeat(np.arange(1, 39, dtype="<f4") + i, F)
    samples[-1] = 0
    samples /= 32768
    samples.flags.writeable = False
    return samples


def _scores(i):
    hits = {0: {8, 9, 17, 18}, 1: {0, 1}, 2: {36, 37}}
    return [float(x in hits.get(i, set())) for x in range(38)]


def _train(inv):
    # A raw hit on a whole wave and a padded-only hit on the first BA1
    # delivery. A normalized phrase overlaps an unreadable VD54 position.
    x = _wave(0)[22 * F :]
    assert not x[-1]
    first = {sha(encode(i)) for i in range(2160)}
    extra = {sha(encode(-i - 1)) for i in range(2160)}
    first.update([sha(_wave(1)), sha(inv.slots[0][3][32 * F : 48 * F])])
    extra.update([sha(x[:-1]), sha(x)])
    texts = ("NEXA apagá LA luz.",) * 2160
    more = (inv.slots[90][0]["text"],) * 2160
    voices = {("es_AR-daniela-high", 0), ("es_MX-ald-medium", 1), ("different", 0)}
    return (first, texts), (extra, more), voices


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, matrix):
    root = tmp_path_factory.mktemp("wla6").resolve()
    root.chmod(0o700)
    cases = {k: dict(c, samples=38 * F, onset=F, end=32 * F) for k, c in matrix.items()}
    positions = {k: i for i, k in enumerate(cases)}
    source = {"inventory": dict(git=edges.transfer.PRODUCER)}
    responses = [_scores(i) for i in range(len(cases))]
    with pytest.MonkeyPatch.context() as m:

        def wave(_, c):
            return _wave(positions[c["id"]])

        m.setattr(B, "_wave", wave)
        _, signals, columns = B._views(root, cases, responses)
        files = B._files(
            cases, responses, signals, columns, source["inventory"], B._ledger(cases)
        )
        edges.stage.store_new(root, root / B.FOLDER, files)
        pin = sha(files[B.INDEX])
        # The original publisher and the two VAD policies may share bytes.
        orders = {}
        ledger = dict.fromkeys(cases)
        left = dict(reference=44, variant=88, control=180)
        for i, (k, c) in enumerate(cases.items()):
            if not left[c["cohort"]]:
                continue
            left[c["cohort"]] -= 1
            a, b = (0, 4 * F) if i == 1 else (22 * F, 38 * F)
            key = edges.vd._add(orders, _wave(i)[a:b])
            ledger[k] = dict(key=key, begin=a, end=b)
        baseline = {k: dict(command=v is not None) for k, v in ledger.items()}
        # Keep the VD54 generation holes and the multi-publication control.
        clips = {i: (0, 0, 1, False, "quiet") for i in range(202)}
        m.setattr(fixture, "_CLIPS", clips)
        inv = fixture._inventory([])
        hits = {40: {8, 9, 17, 18}, 82: {66, 67}}
        scores = [
            None
            if slot[3] is None
            else [float(j in hits.get(i % 240, set())) for j in range(68)]
            for i, slot in enumerate(inv.slots)
        ]
        pcm, views = V.views(inv, scores)
        producer = dict(base=dict(git="1" * 40, stamp="original"))
        frozen = V._files(inv, scores, views, pcm, producer)
        edges.stage.store_new(root, root / V.FOLDER, frozen)
        yield SimpleNamespace(
            root=root,
            cases=cases,
            ledger=ledger,
            baseline=baseline,
            orders=orders,
            source=source,
            pin=pin,
            inv=inv,
            vd_pin=sha(frozen[V.INDEX]),
            training=_train(inv),
        )


@pytest.fixture
def lab(bundle, monkeypatch):
    b = bundle

    def native(root, specs):
        assert root == b.root and specs is edges.native.SPECS
        return b.cases, b.orders, b.ledger, b.baseline

    monkeypatch.setattr(edges.transfer, "INVENTORY", b.pin)
    monkeypatch.setattr(edges.transfer, "_source", lambda: b.source)
    monkeypatch.setattr(B.journey, "bank", lambda _: b.cases)
    monkeypatch.setattr(edges.native.bank, "load", native)
    monkeypatch.setattr(edges.native, "BASELINE", sha(encode(b.baseline)))
    monkeypatch.setattr(edges, "LEDGER", sha(encode(b.ledger)))
    monkeypatch.setattr(edges, "VD54", b.vd_pin)
    monkeypatch.setattr(edges, "_training", lambda _: b.training)
    monkeypatch.setattr(
        V, "_source", lambda: dict(base=dict(git="2" * 40, stamp="original"))
    )
    monkeypatch.setattr(V, "_load", lambda _: b.inv)
    for mod, name in (
        (B, "_read"),
        (V, "_measure"),
        (edges.vd, "_infer"),
        (edges.voice, "Reader"),
    ):
        monkeypatch.setattr(mod, name, lambda *_: pytest.fail("unexpected inference"))
    return b


def test_bind_both_seals_without_labels_padding_or_a_second_chance(lab, capsys):
    pcm, layout, overlap = edges.load(lab.root)
    assert list(layout) == list(overlap) == ["ba1", "vd54"]
    a, v = layout.values()
    assert len(a) == 1204 and len(v) == 240
    keys = {}
    for row in a + v:
        assert tuple(row) == edges.VIEWS
        for name, part in row.items():
            if part is None:
                continue
            assert part.keys() == {"key", "start", "end", "closed"}
            assert (part["closed"] is None) == (name == "native")
            keys[part["key"]] = None
    assert list(keys) == list(pcm)
    assert len(keys) < sum(p is not None for row in a + v for p in row.values())
    for k, x in pcm.items():
        assert (
            sha(x) == k
            and x.ndim == 1
            and x.dtype.str == "<f4"
            and not x.flags.writeable
        )
        with pytest.raises(ValueError):
            x.setflags(write=True)
    for name, start, end, closed in (
        ("native", 22, 38, None),
        ("short", 5, 12, True),
        ("pause", 2, 23, True),
    ):
        raw = _wave(0)[start * F : end * F]
        assert a[0][name] == dict(
            key=sha(raw), start=start * F, end=end * F, closed=closed
        )
    assert sha(_wave(0)[14 * F : 21 * F]) not in pcm
    assert a[1]["native"]["key"] == a[1]["short"]["key"]
    assert a[2]["pause"]["closed"] is False
    assert a[3]["short"] is a[3]["pause"] is None
    assert v[40]["native"]["start"] == 32 * F
    assert v[40]["native"]["end"] == 48 * F
    assert v[40]["short"]["end"] == 12 * F
    assert v[82]["short"]["closed"] is False
    assert not any(v[90].values())
    assert sha(np.pad(lab.inv.slots[40][3][5 * F : 12 * F], (2560, 0))) not in pcm
    assert not capsys.readouterr().out
    assert b"Nexa" not in encode([layout, overlap]) and b"es_AR" not in encode(overlap)
    assert next(iter(lab.cases)).encode() not in encode(overlap)


def test_overlap_records_positions_including_undelivered_and_failed_references(lab):
    _, _, overlap = edges.load(lab.root)
    a, v = overlap.values()
    assert a["present"] == dict(native=312, short=3, pause=3)
    assert v["present"] == dict(native=198, short=2, pause=2)
    assert v["missing_positions"] == [90, 91, 144, 145] and a["missing_positions"] == []
    assert a["same_generator"] == 1204 and v["same_generator"] == 0
    assert a["model"]["count"] > a["voice"]["count"] > 0
    assert not v["voice"]["count"] and not v["model"]["count"]
    assert a["wla1"]["wave_pcm"]["positions"] == [1]
    assert a["wla2_extra"]["clip_pcm"]["native"]["positions"] == [0]
    assert v["wla1"]["clip_pcm"]["native"]["positions"] == [0]
    assert a["wla1"]["normalized_text"]["count"] >= 6
    assert {90, 91} <= set(v["wla2_extra"]["normalized_text"]["positions"])
    for stats in overlap.values():
        assert stats["wla2"]["training"] == 4320
        for k in ("wave_pcm", "normalized_text"):
            before, extra, both = [
                set(stats[arm][k]["positions"])
                for arm in ("wla1", "wla2_extra", "wla2")
            ]
            assert before | extra == both


@pytest.mark.parametrize(
    "fault",
    [
        "start",
        "end",
        "misaligned",
        "key",
        "type",
        "dtype",
        "writeable",
        "extra",
        "closure",
        "collision",
        "shape",
        "source",
    ],
)
def test_first_cannot_be_repaired_or_rebound(fault):
    wave = _wave(1)
    x = wave[:F]
    k = sha(x)
    source = {k: x}
    pcm = {}
    part = dict(key=k, start=0, end=F, closed=False)
    if fault == "start":
        part.update(start=False)
    elif fault == "end":
        part.update(end=wave.size + F)
    elif fault == "misaligned":
        part.update(end=F - 1, key=sha(x[:-1]))
        source[part["key"]] = x[:-1]
    elif fault == "key":
        part["key"] = "x" * 64
    elif fault == "type":
        part["closed"] = 1
    elif fault == "dtype":
        source[k] = x.view("<i4")
    elif fault == "writeable":
        source[k] = x.copy()
    elif fault == "extra":
        part["goal"] = 1
    elif fault == "closure":
        part["closed"] = None
    elif fault == "collision":
        pcm[k] = wave[1 : F + 1]
    elif fault == "shape":
        source[k] = x[None, :]
    else:
        part["key"] = sha(wave[F : 2 * F])
        source[part["key"]] = wave[F : 2 * F]
    with pytest.raises(Invalid):
        edges._first(
            pcm, wave, "short", [part, dict(key=k, start=0, end=F, closed=True)], source
        )


@pytest.mark.parametrize(
    "fault",
    [
        "inventory",
        "seal",
        "source",
        "checkout_drift",
        "ledger",
        "baseline",
        "case_order",
        "mirror",
        "scores",
        "other_clip",
        "native_view",
        "training",
        "limit",
    ],
)
def test_stale_inputs_fail_closed_without_decoding(lab, monkeypatch, fault):
    if fault == "inventory":
        monkeypatch.setattr(edges.transfer, "INVENTORY", "0" * 64)
    elif fault == "seal":
        monkeypatch.setattr(edges, "VD54", "0" * 64)
    elif fault == "source":
        monkeypatch.setattr(
            V, "_source", lambda: dict(base=dict(git="2" * 40, stamp="changed"))
        )
    elif fault == "checkout_drift":
        revisions = iter(("2", "3"))
        monkeypatch.setattr(
            V,
            "_source",
            lambda: dict(base=dict(git=next(revisions) * 40, stamp="original")),
        )
    elif fault == "ledger":
        monkeypatch.setattr(edges, "LEDGER", "0" * 64)
    elif fault == "baseline":
        monkeypatch.setattr(edges.native, "BASELINE", "0" * 64)
    elif fault == "case_order":
        old = edges.native.bank.load

        def reversed_cases(root, spec):
            cases, *rest = old(root, spec)
            return dict(reversed(cases.items())), *rest

        monkeypatch.setattr(edges.native.bank, "load", reversed_cases)
    elif fault == "mirror":
        monkeypatch.setitem(lab.inv.slots[240][4], "samples", 1)
    elif fault in ("scores", "other_clip"):
        original = V.views

        def change(inv, scores):
            if fault == "scores":
                # Different frame score, same intervals, only the mirror changes.
                scores[240][0] = 0.125
            pcm, cols = original(inv, scores)
            if fault == "other_clip":
                # Never selected. Its seal must nevertheless be reconstructed.
                for i in (40, 280):
                    cols["short_160"][i][1]["closed"] = False
            return pcm, cols

        monkeypatch.setattr(V, "views", change)
    elif fault == "native_view":
        monkeypatch.setitem(lab.inv.views, "a", [None] * 480)
    elif fault == "training":
        monkeypatch.setattr(
            edges,
            "_training",
            lambda _: (lab.training[0], lab.training[0], lab.training[2]),
        )
    else:
        monkeypatch.setattr(edges, "MAX_INPUTS", 1)
    with pytest.raises(Invalid):
        edges.load(lab.root)


def test_open_precedes_later_closed_and_byte_reuse_does_not_share_geometry():
    x = np.frombuffer(bytes(3 * F * 4), dtype="<f4")
    key = sha(x[:F])
    first = dict(key=key, start=0, end=F, closed=False)
    last = dict(key=key, start=2 * F, end=3 * F, closed=True)
    source = {key: x[:F]}
    pcm = {}
    assert edges._first(pcm, x, "short", [first, last], source) == first
    assert edges._first(pcm, x, "pause", [last], source) == last
    assert list(pcm) == [key]


def test_native_cap_retains_the_exact_half_frame_and_no_causal_flag():
    x = np.frombuffer(bytes(edges.vd.CAPTURE_LIMIT * 4), dtype="<f4")
    key = sha(x)
    cut = dict(key=key, start=0, end=x.size, closed=False)
    pcm = {}
    assert edges._first(pcm, x, "native", [cut], {key: x}) == dict(cut, closed=None)
    assert pcm[key].size == x.size and x.size % F == F // 2
    with pytest.raises(Invalid):
        edges._first(pcm, x, "short", [cut], {key: x})


def test_native_does_not_accept_an_arbitrary_partial_frame():
    x = np.frombuffer(bytes(2 * F * 4), dtype="<f4")
    y = x[: F + 1]
    key = sha(y)
    cut = dict(key=key, start=0, end=y.size, closed=None)
    with pytest.raises(Invalid, match="wla6_span"):
        edges._first({}, x, "native", [cut], {key: y})
    assert edges._first({}, y, "native", [cut], {key: y}) == cut
