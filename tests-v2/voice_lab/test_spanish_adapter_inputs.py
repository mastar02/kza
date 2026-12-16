"""SC2-I. Source doubles in memory. No synthesizer or recognizer is invoked."""

from dataclasses import replace
import json

import numpy as np
import pytest

import spanish_adapter_inputs as sc
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
from test_pair_safety import turbo

F = sc.FRAME


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("synthetic-sc2").resolve()


def _training(root, patch, fault=None):
    examples, _ = sc.recipe.grid()
    ordered = sorted(examples, key=lambda e: e.key)

    def rows(path, pin):
        assert path == root / "rc34vp1-training"
        assert pin == "6663bd5f5043ffaf050cd002e91a1471e80526ca402b6bf8fd9e244d79b7070d"
        if fault == "reversed":
            ordered.reverse()
        for i, e in enumerate(ordered):
            n = (12800, 12801, 14079, 112000)[
                min(e.line.frame, 3) if e.line.destination == 0 else e.line.frame % 3
            ]
            x = np.zeros(n, dtype="<i2")
            x[0], x[1], x[-1] = i + 1, 32767, -32768
            row = [e.key, e.line.label, e.voice, e.line.phrase, x.tobytes()]
            if i == 0:
                if fault == "skip":
                    continue
                if fault == "id":
                    row[0] = ordered[1].key
                if fault == "label":
                    row[1] = "off" if row[1] != "off" else "on"
                if fault == "voice":
                    row[2] = True
                if fault == "phrase":
                    row[3] = e.line.text
                if fault == "odd":
                    row[4] = row[4][:-1]
            yield tuple(row)

    patch.setattr(sc.vp, "verified", rows)


@pytest.fixture(scope="module")
def train(root):
    with pytest.MonkeyPatch.context() as m:
        _training(root, m)
        return sc.training(root)


def test_identity_and_labels_from_recipe_in_verified_order(train):
    pcm, texts, mask, meta = train
    assert type(pcm) is type(texts) is type(mask) is tuple
    assert len(pcm) == meta["rows"] == 2160
    assert sum(mask) == meta["rejects"] == 720
    examples, _ = sc.recipe.grid()
    assert len(set(texts)) == 360
    assert any("no " in t and r for t, r in zip(texts, mask, strict=True))
    assert any("apagá" in t for t in texts)
    assert meta["pcm_sha256"] == sha(encode(list(map(sha, pcm))))
    assert meta["added_samples"] == sum(meta["padding_samples"])
    assert meta["samples"] == meta["original_samples"] + meta["added_samples"]
    assert meta["padded_rows"] == sum(p > 0 for p in meta["padding_samples"])
    assert set(meta["padding_samples"]) == {0, 1, 1279, 640}
    for i, e in enumerate(sorted(examples, key=lambda e: e.key)):
        assert texts[i] == e.line.text and texts[i] != e.line.phrase
        assert mask[i] is (e.line.label == "reject")
        x = pcm[i]
        assert x.dtype.str == "<f4" and x.ndim == 1 and x.size % F == 0
        stop = x.size - meta["padding_samples"][i]
        assert x[0] == (i + 1) / 32768 and x[1] == 32767 / 32768
        assert x[stop - 1] == -1 and not x[stop:].any()
        assert x.flags.c_contiguous and not x.flags.writeable
    with pytest.raises(ValueError):
        pcm[0].setflags(write=True)


@pytest.mark.parametrize(
    "fault", ("reversed", "skip", "id", "label", "voice", "phrase", "odd")
)
def test_unpaired_inventory_never_reaches_training(monkeypatch, root, fault):
    _training(root, monkeypatch, fault)
    with pytest.raises(Invalid):
        sc.training(root)


def _q17():
    # One extra interval shared between the first pair of deliveries.
    signals, rows, schedule = [], [], []
    for suite, recipe in (("ks2", sc.speaker_reserve), ("lq1", sc.modal_reserve)):
        for case in recipe.grid():
            row = {k: case[k] for k in sc.q.FIELDS}
            i = len(signals)
            row.update(suite=suite, whole=i, cur=[], h90=[])
            n = 11 * F if not i else 2 * F
            raw = np.full(n, (len(rows) + 1) / 32768, dtype="<f4").tobytes()
            signals.append(np.frombuffer(raw, "<f4"))
            schedule.append((0, n, i))
            if i == 0:
                signals.append(np.frombuffer(raw[: 4 * (10 * F + 1)], "<f4"))
                for a in sc.q.ARMS:
                    row[a].append(
                        dict(index=1, complete=False, kind=1, turbo="texto", shadow="")
                    )
                    schedule.append((0, 10 * F + 1, 1))
            rows.append(row)
    keys = tuple(map(sha, signals))
    meta = dict(
        **sc.q._summary(rows, signals),
        banks={k: sc.q._pins(k) for k in sc.q.SIZES},
        capture_adapters=sc.q.historical.ADAPTERS,
        contract_sha256=sc.q.PIN,
        pcm_sha256=sha(encode(keys)),
        rows_sha256=sha(encode(rows)),
        schedule_sha256=sha(encode(schedule)),
    )
    return sc.q.Inputs(tuple(signals), keys, tuple(rows), meta)


def _wav(i, n):
    # Distinct signed S16 for every wave, including rows without any delivery.
    return to_wave((i + 1000).to_bytes(2, "little", signed=True) * n)


@pytest.fixture(scope="module")
def native():
    cases, streams, columns = {}, {a: [] for a in sc.q.ARMS}, {a: [] for a in sc.q.ARMS}
    for i, c in enumerate(sc.ma1_reserve.grid()):
        k, start = c["id"], c["onset"]
        end = start + 17 * F + 21
        n = sc.speaker_reserve._samples(end, c["profile"] in ("far", "brisk"))
        source = [c[f] for f in ("voice", "text", "rate", "pause_ms")]
        case = cases[k] = dict(
            c,
            source_start=start,
            source_end=end,
            end=end,
            samples=n,
            clipped=0,
            sha256=sha(_wav(i, n)),
            source_sha256=sha(encode(source)),
        )
        for arm in sc.q.ARMS:
            clips = []
            intervals = []
            if not i:
                intervals = [(31 * F, 52 * F)]
                if arm == "h90":
                    intervals.append((31 * F, 52 * F - 1))
            elif i == 1 and arm == "h90":
                intervals = [(0, n)]
            for j, (a, b) in enumerate(intervals):
                clip = dict(
                    start=a,
                    end=b,
                    solo=True,
                    kind=1,
                    score=0.6,
                    rms=0.03,
                    shadow="",
                    shadow_ms=0,
                    leading_speech_cut=False,
                    command_tail="quiet",
                )
                clips.append(clip)
                item = turbo(case, clip, j)
                item["reads"][0]["text"] = "lectura cero"
                item["reads"][1]["text"] = "otra"
                columns[arm].append(encode(item))
            streams[arm].append(
                dict(id=k, sha256=case["sha256"], frames=n // F, clips=clips)
            )
    return cases, streams, {a: b"".join(entries) for a, entries in columns.items()}


def _install(root, m, base, native):
    def load(folder):
        assert folder == root
        return base

    def frozen(folder, spec):
        assert folder == root and spec == sc.ma1_report._fixture()
        assert (
            spec.seal
            == "2255eb701ac2af6cb9dfc3c653e280316f5cb192c9d9a42a4c0a7623f4805fbd"
        )
        return native

    lookup = {k: i for i, k in enumerate(native[0])}

    def read(path, limit):
        assert path.parent == root / "ma1-bank-a" and path.suffix == ".wav"
        body = _wav(lookup[path.stem], native[0][path.stem]["samples"])
        assert len(body) <= limit
        return body

    m.setattr(sc.q, "load", load)
    m.setattr(sc.tr, "_frozen", frozen)
    m.setattr(sc, "read", read)


@pytest.fixture(scope="module")
def evaluation(root, native):
    with pytest.MonkeyPatch.context() as m:
        _install(root, m, _q17(), native)
        return sc.evaluation(root)


def test_labels_and_first_occurrences_continue_across_all_banks(evaluation):
    e = evaluation
    assert type(e) is sc.q.Inputs
    assert len(e.rows) == e.meta["rows"] == 1144
    assert e.meta["requests"] == e.meta["controls"] == 572
    assert e.meta["publications"] == 6 and e.meta["reused"] == 3
    assert e.meta["signals"] == len(e.pcm) == len(e.keys) == 1147
    assert e.meta["pcm_sha256"] == sha(encode(e.keys))
    assert e.meta["rows_sha256"] == sha(encode(e.rows))
    assert e.meta["banks"]["ma1"]["rows"] == 640
    assert e.meta["schedule_parts_sha256"]["q17"] == _q17().meta["schedule_sha256"]
    assert [e.rows[i]["suite"] for i in (0, 215, 216, 503, 504, -1)] == [
        "ks2",
        "ks2",
        "lq1",
        "lq1",
        "ma1",
        "ma1",
    ]
    a, b = e.rows[504:506]
    assert a["whole"] == 505
    assert [s["index"] for s in a["cur"] + a["h90"]] == [506, 506, 507]
    assert all(s["turbo"] == "lectura cero" and s["complete"] for s in a["h90"])
    assert e.pcm[507].size + 1 == e.pcm[506].size == 21 * F
    assert b["whole"] == b["h90"][0]["index"] == 508
    assert e.rows[-1]["whole"] == 1146
    assert not e.rows[-1]["cur"] and not e.rows[-1]["h90"]
    assert e.pcm[-1][0] == 1639 / 32768
    assert all(
        sha(x) == k and not x.flags.writeable
        for k, x in zip(e.keys, e.pcm, strict=True)
    )
    with pytest.raises(ValueError):
        e.pcm[-1].setflags(write=True)
    assert not any(x in encode(e.meta) for x in (b"blind-", b"lectura", b"Nexa"))


def test_overlap_counts_distinguish_model_and_speaker(train, evaluation):
    out = sc.overlaps(train, evaluation)
    assert out["pcm"] == 0
    for name, n in sc.SIZES.items():
        b = out["banks"][name]
        assert b["waves"] == n
        assert b["text"]["distinct"] == b["normalized_text"]["distinct"] == 0
        if name == "lq1":
            assert b["voice"] == dict(distinct=2, waves=144)
            assert b["model"] == dict(distinct=3, waves=216)
        else:
            assert b["voice"]["waves"] == b["model"]["waves"] == 0
    b = sc._comparisons(
        [dict(text="Árbol", voice_index=1), dict(text="arbol!", voice_index=1)],
        ["Árbol"],
        "ks2",
    )
    assert b["text"] == dict(distinct=1, waves=1)
    assert b["normalized_text"] == dict(distinct=1, waves=2)


@pytest.mark.parametrize("fault", ("recipe", "protocol", "reader"))
def test_changed_contract_stops_before_opening_source(root, monkeypatch, fault):
    if fault == "reader":
        fixture = sc.ma1_report._fixture()
        monkeypatch.setattr(
            sc.ma1_report, "_fixture", lambda: replace(fixture, seal="1" * 64)
        )
        with pytest.raises(Invalid, match="sc2_contract"):
            sc.evaluation(root)
    elif fault == "recipe":
        monkeypatch.setattr(sc, "TRAIN_GRID", "0" * 64)
        with pytest.raises(Invalid, match="sc2_training_grid"):
            sc.training(root)
    else:
        monkeypatch.setattr(sc, "PROTOCOL", "2" * 64)
        with pytest.raises(Invalid, match="sc2_plan"):
            sc.training(root)
        with pytest.raises(Invalid, match="sc2_plan"):
            sc.evaluation(root)


@pytest.mark.parametrize(
    ("fault", "error"),
    (
        ("base_pin", "sc2_q17"),
        ("base_rows", "sc2_q17"),
        ("order", "q17_order"),
        ("column", "ep_key"),
        ("unbound", "unbound_read"),
        ("label", "ma1_row"),
        ("unpublished", "ep_wav"),
        ("ordinal", "sc2_whole"),
        ("alias", "sc2_shared"),
        ("grid", "sc2_labels"),
    ),
)
def test_unusable_evidence_invalidates_the_bank(
    root, native, monkeypatch, fault, error
):
    base = _q17()
    cases, streams, columns = native
    key = next(iter(cases))
    if fault == "base_pin":
        base = replace(base, keys=("3" * 64,) + base.keys[1:])
    elif fault == "base_rows":
        base.rows[0]["id"] = "other"
    elif fault == "order":
        # Including otherwise empty events, without changing slot order.
        streams = {
            **streams,
            "cur": streams["cur"][:2]
            + streams["cur"][3:4]
            + streams["cur"][2:3]
            + streams["cur"][4:],
        }
    elif fault in ("column", "unbound"):
        item = json.loads(columns["cur"])
        if fault == "column":
            item["id"] = "another"
        else:
            item["samples"] += 1
        columns = dict(columns, cur=encode(item))
    elif fault == "label":
        cases = {**cases, key: dict(cases[key], request=False)}
    elif fault == "ordinal":
        base.rows[1]["whole"] = 1
        base.meta["rows_sha256"] = sha(encode(base.rows))
    elif fault == "alias":
        base.rows[0]["cur"][0]["turbo"] = "cambiada"
        base.meta["rows_sha256"] = sha(encode(base.rows))
    elif fault == "grid":
        base.rows[0]["text"] = "otra referencia"
        base.meta["rows_sha256"] = sha(encode(base.rows))
    _install(root, monkeypatch, base, (cases, streams, columns))
    if fault == "unpublished":
        # No delivery for the third waveform. It still has a signed WAV.
        original = sc.read
        missing = list(cases)[2]

        def read(path, cap):
            data = original(path, cap)
            return data[:-1] + bytes([data[-1] ^ 1]) if path.stem == missing else data

        monkeypatch.setattr(sc, "read", read)
    with pytest.raises(Invalid, match=error):
        sc.evaluation(root)


@pytest.mark.parametrize(("delivery", "padded"), ((1, False), (0, True)))
def test_overlap_rejected_for_crop_or_whole_even_with_resealed_pcm(
    train, evaluation, delivery, padded
):
    # Keep lengths and first-crop coordinates intact. Only one input
    # matches a training clip, either before or after its right padding.
    pads = train[3]["padding_samples"]
    i = next(i for i, p in enumerate(pads) if p == (1 if padded else 1279))
    x = train[0][i]
    pcm = list(evaluation.pcm)
    if not padded:
        x = np.frombuffer(x[: -pads[i]].tobytes() + pcm[0][-pads[i] :].tobytes(), "<f4")
    pcm[0] = x
    pcm[1] = np.frombuffer(x[: 10 * F + 1].tobytes(), "<f4")
    for j in range(2):
        assert pcm[j].size == evaluation.pcm[j].size
    source = train[0][i]
    assert sha(pcm[delivery]) == sha(source if padded else source[: -pads[i]])
    assert sha(pcm[1 - delivery]) not in {sha(source), sha(source[: -pads[i]])}
    keys = tuple(map(sha, pcm))
    meta = dict(
        evaluation.meta, pcm_sha256=sha(encode(keys)), samples=sum(s.size for s in pcm)
    )
    altered = replace(evaluation, pcm=tuple(pcm), keys=keys, meta=meta)
    with pytest.raises(Invalid, match="sc2_pcm_overlap"):
        sc.overlaps(train, altered)


def test_overlap_check_rejects_changed_references_or_padding(train, evaluation):
    pcm, texts, reject, meta = train
    with pytest.raises(Invalid, match="sc2_training_seal"):
        sc.overlaps((pcm, texts, (not reject[0],) + reject[1:], meta), evaluation)
    with pytest.raises(Invalid, match="sc2_training_seal"):
        sc.overlaps(
            (pcm, texts, reject, dict(meta, padding_samples=[0] * 2160)), evaluation
        )
    with pytest.raises(Invalid, match="sc2_training_seal"):
        sc.overlaps(
            (pcm, texts, reject, dict(meta, added_samples=meta["added_samples"] + 1)),
            evaluation,
        )
    with pytest.raises(Invalid, match="sc2_evaluation_seal"):
        sc.overlaps(train, replace(evaluation, rows=evaluation.rows[1:]))
    with pytest.raises(Invalid, match="sc2_pcm"):
        sc.overlaps(
            train,
            replace(evaluation, pcm=(evaluation.pcm[0].copy(),) + evaluation.pcm[1:]),
        )
