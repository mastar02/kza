"""WT102-I. Sealed numeric fixtures, no inference or production inputs."""

from shutil import copytree
from unittest.mock import Mock

import numpy as np
import pytest

import ct2_catalog as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_dual_phase_events import idle, publish
from test_fresh_intervals import _inventory
import test_onset_evidence as fixtures
from test_whisper_edges_inputs import _scores, _wave

F = lab.voice.FRAME
FT = lab.ft97
PIN = "a" * 64


@pytest.fixture(autouse=True)
def training(monkeypatch):
    # Whole waveform and one exact padded clip in different training sets.
    base = {sha(encode(i)) for i in range(2160)}
    extra = {sha(encode(-i - 1)) for i in range(2160)}
    x = _wave(0)
    base.add(sha(x))
    extra.update((sha(x[22 * F : -1]), sha(x[22 * F :])))
    data = (
        (base, ("NEXA apagá LA luz.",) * 2160),
        (extra, (fixtures.matrix.cases()[45]["text"],) * 2160),
        {("synthetic", i) for i in range(3)},
    )
    monkeypatch.setattr(lab.training, "_training", lambda _: data)
    monkeypatch.setattr(lab.voice, "Reader", lambda *_: pytest.fail("unexpected VAD"))
    return data


def _ba1(root, monkeypatch):
    root.chmod(0o700)
    cases, events, activities, scores = {}, {}, [], []
    for split in FT.prefix.SPLITS:
        folder = root / split
        folder.mkdir(mode=0o700)
        rows, readings = [], []
        for case in fixtures._manifest(split):
            i, key = len(cases), case["id"]
            # Two requests and a control deliberately share the same bytes.
            duplicate = i in (0, 1, 628)
            x = _wave(0) if duplicate else np.zeros(F, dtype="<f4")
            wav = FT.to_wave((x * 32768).astype("<i2").tobytes())
            digest = fixtures._write(folder, key + ".wav", wav)
            case.update(
                FT.prefix.inputs.fj._annotation(case),
                samples=x.size,
                sha256=digest,
                onset=0,
                end=x.size,
            )
            cases[key] = case
            e = idle(case)
            if duplicate:
                clip = publish(e, 1 if i == 0 else 5, first=22, last=38, tick=25)
                clip.update(
                    leading_speech_cut=True,
                    command_tail="continued",
                    rms=float(
                        np.float32(
                            np.sqrt(np.square(x[22 * F :], dtype=np.float64).mean())
                        )
                    ),
                )
            rows.append(e)
            values = _scores(0) if duplicate else [0.0]
            a = fixtures._activity(x, key, digest)
            for pair, v in zip(a["activity"], values, strict=True):
                pair[0] = v
            scores.append(values)
            readings.append(a)
        events[split] = rows
        activities.append(readings)
    monkeypatch.setattr(FT.prefix.inputs, "bank", lambda _: cases)
    base = fixtures._install_prefix(root, "ba1", events)
    seals = fixtures._activity_files(root, "ba1", activities)
    return FT.evaluate(root, "ba1", base, seals), base, seals, cases, scores


def _check(slots, pcm, layout, overlap):
    assert overlap["scheduled"] == len(layout) == len(slots)
    keys = {}
    for i, ((_, wave, _), row) in enumerate(zip(slots, layout, strict=True)):
        assert tuple(row) == ("slot", "key", "native", "short", "pause")
        assert row["slot"] == i and row["key"] == (None if wave is None else sha(wave))
        for view in lab.VIEWS:
            part = row[view]
            if part is None:
                continue
            assert part.keys() == {"start", "end", "closed", "key"}
            assert (
                part["closed"] is None
                if view == "native"
                else type(part["closed"]) is bool
            )
            key = part["key"]
            x = pcm[key]
            assert x.dtype.str == "<f4" and x.ndim == 1 and x.flags.c_contiguous
            assert x.base == wave[part["start"] : part["end"]].tobytes()
            assert not x.flags.writeable and key == sha(x)
            with pytest.raises(ValueError):
                x.setflags(write=True)
            keys[key] = None
    assert list(pcm) == list(keys)
    assert b"synthetic-sentinel" not in encode((layout, overlap))


def test_ba1_wla6_projection_and_order(tmp_path, monkeypatch, training, capsys):
    root = tmp_path.resolve()
    pin, base, seals, cases, scores = _ba1(root, monkeypatch)
    spy = Mock(wraps=FT.verified)
    monkeypatch.setattr(FT, "verified", spy)
    slots, pcm, layout, overlap = lab.load(root, "ba1", pin)
    spy.assert_called_once_with(root, "ba1", base, seals, verify=pin)
    _check(slots, pcm, layout, overlap)
    assert len(layout) == 1204 and len(pcm) == 3
    assert layout[628]["native"] == layout[1]["native"] == layout[0]["native"]
    assert not slots[628][0]["request"]
    assert layout[2]["key"] and all(layout[2][k] is None for k in lab.VIEWS)
    assert overlap["present"] == dict(native=3, short=3, pause=3)
    assert overlap["same_generator"] == 1204
    for cell in (
        overlap["wla1"]["wave_pcm"],
        overlap["wla2_extra"]["clip_pcm"]["native"],
    ):
        assert cell == dict(count=3, distinct=1, positions=[0, 1, 628])
    assert overlap["wla1"]["normalized_text"]["count"] > 0
    # Independent WLA6 first-view projection with matching delivery and VAD inputs.
    legacy = lab.edges
    _, signals, columns = legacy.transfer.bank._views(root, cases, scores)
    expected, rows = {}, []
    for i, (_, wave, _) in enumerate(slots):
        parts = []
        if i in (0, 1, 628):
            key = legacy.vd._add(signals, wave[22 * F :])
            parts.append(dict(key=key, start=22 * F, end=38 * F, closed=None))
        sections = [parts, columns["short"][i], columns["pause"][i]]
        rows.append(
            {
                name: legacy._first(expected, wave, name, parts, signals)
                for name, parts in zip(legacy.VIEWS, sections, strict=True)
            }
        )
    assert encode([{v: r[v] for v in lab.VIEWS} for r in layout]) == encode(rows)
    assert list(expected) == list(pcm)
    assert encode(overlap) == encode(
        legacy._overlap(
            "ba1", list(cases.values()), [sha(x) for _, x, _ in slots], rows, training
        )
    )
    assert capsys.readouterr() == ("", "")


@pytest.fixture(scope="module")
def vd54(tmp_path_factory):
    root = tmp_path_factory.mktemp("wt102vd54").resolve()
    # Exactly the activation threshold, with seven quiet frames before EOF.
    ticks = fixtures._ticks()
    ticks[11:30] = [fixtures.tick(800, 0.5)] * 19
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fixtures, "_ticks", lambda: ticks)
        base, seals = fixtures._vd54(root, patch)
        yield root, FT.evaluate(root, "vd54", base, seals)


def test_vd54_first_alias_and_failed_syntheses(vd54):
    root, pin = vd54
    slots, pcm, layout, overlap = lab.load(root, "vd54", pin)
    _check(slots, pcm, layout, overlap)
    assert len(layout) == 240 and overlap["missing_positions"] == [90, 91, 144, 145]
    assert 90 in overlap["wla2_extra"]["normalized_text"]["positions"]
    assert layout[90] == dict(slot=90, key=None, native=None, short=None, pause=None)
    assert layout[0]["native"] is None and layout[0]["short"]["closed"] is True
    assert layout[0]["pause"]["closed"] is False
    assert overlap["same_generator"] == 0 and overlap["present"] == dict(
        native=0, short=1, pause=1
    )


@pytest.fixture(scope="module")
def vd86(tmp_path_factory):
    return _inventory(tmp_path_factory.mktemp("wt102vd86").resolve())


def test_vd86_vn99_byte_parity(vd86):
    root, pin, scope = vd86
    slots, pcm, layout, overlap = lab.load(root, "vd86", pin)
    _check(slots, pcm, layout, overlap)
    known, rows, expected = lab.fresh.inputs(root, scope)
    assert len(slots) == 1536 and list(pcm) == list(known)
    assert encode((layout, overlap)) == encode((rows, expected))
    assert overlap["activity_source"] == lab.ACTIVITY_SOURCE == "ft97_native_silero"
    assert all(x.base == known[k].base for k, x in pcm.items())
    assert layout[0]["native"]["start"] == 16 * F
    assert layout[1]["native"]["end"] == 80000 + F


def test_vd86_rejects_changed_pin_and_permissions(vd86, tmp_path):
    root, _, _ = vd86
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.load(root, "vd86", PIN)
    copied = tmp_path.resolve() / "copy"
    copied.mkdir(mode=0o700)
    folder = copytree(root / "ft97-vd86", copied / "ft97-vd86")
    (folder / FT.SUMMARY).chmod(0o644)
    with pytest.raises(Invalid, match="^ac7_private$"):
        lab.load(copied, "vd86", vd86[1])


def test_ba1_cannot_reorder_guard_and_holdout(tmp_path, monkeypatch, training):
    root = tmp_path.resolve()
    _ba1(root, monkeypatch)
    file = root / "ft97-ba1" / FT.SUMMARY
    doc = FT.store.record(file.read_bytes(), "test")
    files = doc["activity"]
    f, r = "holdout.jsonl", "guard.jsonl"
    files[f], files[r] = files[r], files[f]
    file.write_bytes(encode(doc))
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.load(root, "ba1", sha(file.read_bytes()))


def test_source_error_has_no_path_or_exception_text(monkeypatch, tmp_path):
    def fail(*_):
        raise OSError("fixture")

    monkeypatch.setattr(lab, "_prefix", fail)
    with pytest.raises(Invalid, match="^wt102i_inputs$") as error:
        lab.load(tmp_path.resolve(), "ba1", PIN)
    assert error.value.__suppress_context__


def _parts():
    x = np.frombuffer(np.full(104 * F, 0.625, dtype="<f4").tobytes(), dtype="<f4")
    name = "test"
    key = sha(FT.to_wave((x * 32768).astype("<i2").tobytes()))
    slot = (dict(id=name), x, dict(samples=x.size, sha256=key))
    first = dict(kind=1, start=F, end=15 * F, leading_speech_cut=True)
    event = dict(
        id=name,
        sha256=key,
        frames=104,
        clips=[first, dict(first, start=16 * F, end=64 * F)],
    )
    values = [[float(i < 80 or i in (81, 82)), 0.625] for i in range(104)]
    return slot, event, dict(id=name, sha256=key, activity=values)


def test_no_borrowed_closure_or_label_or_rms_selection():
    slot, event, activity = _parts()
    pcm = {}
    row = lab._row(pcm, "ba1", 0, slot, event, activity)
    assert row["native"] == dict(
        start=F, end=15 * F, closed=None, key=sha(slot[1][F : 15 * F])
    )
    assert (
        row["short"]
        == row["pause"]
        == dict(start=0, end=80 * F, closed=False, key=sha(slot[1][: 80 * F]))
    )
    assert len(pcm) == 2
    slot[0].update(request=True, goal="f02")
    event["clips"][0]["leading_speech_cut"] = False
    event["clips"][1]["end"] = 50 * F
    assert lab._row({}, "ba1", 0, slot, event, activity) == row
    # Same waveform, different VAD evidence. A high RMS must not open a view.
    activity["activity"] = [[0.25, 0.625]] * 104
    assert lab._row({}, "ba1", 0, slot, event, activity) == dict(
        row, short=None, pause=None
    )


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("alias", "wt102i_link"),
        ("activity", "wt102i_link"),
        ("digest", "wt102i_link"),
        ("mutable", "wt102i_link"),
        ("missing", "wt102i_hole"),
        ("wrong_suite", "wt102i_hole"),
        ("kind", "wt102i_kind"),
        ("start", "vn99_bounds"),
        ("cap", "vn99_native"),
    ],
)
def test_reject_mismatched_links_and_intervals(fault, reason):
    slot, event, activity = _parts()
    case, x, marks = slot
    if fault == "alias":
        event["id"] = activity["id"] = "other"
    elif fault == "activity":
        activity["activity"].pop()
    elif fault == "digest":
        marks["sha256"] = PIN
    elif fault == "mutable":
        slot = case, x.copy(), marks
    elif fault == "missing":
        slot = case, None, None
    elif fault == "wrong_suite":
        slot = case, None, None
        event = activity = None
    elif fault == "kind":
        event["clips"][0]["kind"] = True
    elif fault == "start":
        event["clips"][0]["start"] = False
    elif fault == "cap":
        event["clips"][0]["end"] += 1
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab._row({}, "vd54" if fault == "missing" else "ba1", 0, slot, event, activity)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("suite", "wt102i_suite"),
        ("format", "vd54d_pin"),
        ("pin", "ac7_seal"),
        ("other", "wt102i_schedule"),
        ("missing", "wt102i_schedule"),
        ("extra", "wt102i_schedule"),
        ("base", "ac7_seal"),
        ("swapped", "ac7_seal"),
        ("edited", "ft97_report"),
        ("mode", "ac7_private"),
        ("neighbor", "ft97_files"),
        ("drift", "wt102i_changed"),
    ],
)
def test_schedule_and_provenance(vd54, tmp_path, monkeypatch, fault, reason, training):
    original, pin = vd54
    root = copytree(original, tmp_path.resolve() / "copy")
    folder = root / "ft97-vd54"
    file = folder / FT.SUMMARY
    doc = FT.store.record(file.read_bytes(), "test")
    files = doc["activity"]
    f, r = files
    if fault == "other":
        doc["suite"] = "ba1"
    elif fault == "missing":
        del files[f]
    elif fault == "extra":
        files["extra.jsonl"] = PIN
    elif fault == "base":
        doc["seal"] = PIN
    elif fault == "swapped":
        files[f], files[r] = files[r], files[f]
    elif fault == "edited":
        doc["synthetic_only"] = False
    file.write_bytes(encode(doc))
    seal = sha(file.read_bytes())
    if fault == "mode":
        file.chmod(0o644)
    elif fault == "neighbor":
        (folder / "extra").write_bytes(b"x")
        (folder / "extra").chmod(0o600)
    elif fault == "drift":

        def change(path):
            other = path / "replacement"
            FT.store.publish(other, file.read_bytes())
            other.replace(file)
            return training

        monkeypatch.setattr(lab.training, "_training", change)
    elif fault == "pin":
        seal = PIN
    elif fault == "format":
        seal = pin + " "
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.load(root, "../vd54" if fault == "suite" else "vd54", seal)


@pytest.mark.parametrize("fault", ["activity", "slots", "summary"])
def test_replay_binding(vd54, monkeypatch, fault):
    root, pin = vd54
    real = FT.verified

    def changed(*args, **kwargs):
        slots, events, activity, summary = real(*args, **kwargs)
        if fault == "slots":
            slots = slots[:-1]
        elif fault == "activity":
            activity = activity[:-1]
        else:
            summary = dict(summary, independent_validation=True)
        return slots, events, activity, summary

    monkeypatch.setattr(FT, "verified", changed)
    with pytest.raises(Invalid, match="^wt102i_replay$"):
        lab.load(root, "vd54", pin)


def test_no_changed_view_order_or_training_alias(vd54, training, monkeypatch):
    root, pin = vd54
    with monkeypatch.context() as patch:
        patch.setattr(lab.causal, "PRESETS", dict(reversed(lab.causal.PRESETS.items())))
        with pytest.raises(Invalid, match="^wt102i_recipe$"):
            lab.load(root, "vd54", pin)
    training[1][0].add(next(iter(training[0][0])))
    with pytest.raises(Invalid, match="^wla6_training$"):
        lab.load(root, "vd54", pin)
