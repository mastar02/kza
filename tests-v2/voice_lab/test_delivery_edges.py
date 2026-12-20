"""FT67-I. Synthetic S16 ramps, causal scores and a local FT57-B test seal."""

import numpy as np
import pytest

import activity_pcm
import delivery_edges as edges
from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_causal_transfer import _scores, _wave
from transfer_acoustics import Frame

F = edges.F
bank = edges.bank


def _frames(scores):
    return tuple(Frame(x, 0.0, 0.0, 0.0) for x in scores)


def _trial(n, hits, entry=None):
    seq = _frames([0.5 if i in hits else 0.0 for i in range(n)])
    wave = np.arange(n * F, dtype="<i2").astype("<f4") / np.float32(32768)
    originals, parts = {}, {}
    for name, (lead, quiet, keep) in bank.PRESETS.items():
        spans = bank.voice.intervals(
            (f.vad for f in seq), lead=lead, quiet_frames=quiet, keep=keep
        )
        parts[name] = [bank._input(originals, wave, p, pad=False) for p in spans]
    evidence = edges.timing._timeline(seq, wave.size, parts["pause"], "pause")
    args = (originals, seq, evidence, parts["pause"], parts["short"], entry)
    return wave, args


def test_four_margins_share_one_clock_even_if_short_splits_and_pause_reopens():
    entry = dict(ambiguous=True, leading_cut=True)
    wave, args = _trial(50, {2, 9, 11, 20, 21, 36, 37}, entry)
    pcm = {}
    row = edges._row(pcm, *args)
    assert (row["state"], row["eligible"], row["n_intervals"]) == ("closed", True, 2)
    assert row["native_ambiguous"] and row["native_leading_cut"]
    assert row["short_same"] is False and args[4][0]["end"] == 14 * F
    assert (row["onset"], row["open_at"], row["last_end"], row["closed_at"]) == (
        9 * F,
        12 * F,
        22 * F,
        36 * F,
    )
    assert tuple(row["views"]) == edges.NAMES == ("l3k2", "l3k4", "l6k2", "l6k4")
    assert len(pcm) == 4
    for part, (lo, hi) in zip(
        row["views"].values(), ((6, 24), (6, 26), (3, 24), (3, 26)), strict=True
    ):
        raw = wave[lo * F : hi * F].tobytes()
        assert part == dict(start=lo * F, end=hi * F, closed=True, key=sha(raw))
        samples = pcm[part["key"]]
        assert samples.tobytes() == raw and samples.dtype.str == "<f4"
        activity_pcm._units(samples, publication=False)
        with pytest.raises(ValueError):
            samples.setflags(write=True)
    assert row["views"]["l6k4"] == args[3][0]
    assert not args[3][1]["closed"]
    # The same synthetic wave with no FJ2 delivery has exactly the same views.
    other = edges._row({}, *args[:-1], None)
    assert other == dict(row, native_ambiguous=None, native_leading_cut=None)


def test_suffix_after_closure_only_changes_the_later_interval_count():
    wave, args = _trial(25, {8, 10})
    first = edges._row({}, *args)
    _, extended = _trial(45, {8, 10, 25, 26})
    later = edges._row({}, *extended)
    assert first["closed_at"] == wave.size and first["n_intervals"] == 1
    assert later == dict(first, n_intervals=2)
    assert first["short_same"] and first["eligible"]


def test_first_cap_stays_uncertain_even_when_a_later_island_completes():
    _, args = _trial(120, {*range(9, 83), 88, 89})
    assert args[3][1]["closed"]
    row = edges._row({}, *args)
    assert row["n_intervals"] == 2 and row["state"] == "cap"
    assert row["views"]["l6k4"] == args[3][0] and not row["eligible"]


def test_no_opening_is_not_an_uncertain_or_empty_clip():
    _, args = _trial(60, {4, 7, 10, 13})
    pcm = {}
    row = edges._row(pcm, *args)
    assert not pcm and row["views"] == dict.fromkeys(edges.NAMES)
    assert (row["state"], row["n_intervals"], row["eligible"]) == ("absent", 0, False)
    assert all(
        row[k] is None
        for k in (
            "onset",
            "open_at",
            "last_end",
            "closed_at",
            "short_same",
            "lead_missing",
            "trail_missing",
            "quiet_missing",
        )
    )


@pytest.mark.parametrize("lead", range(8))
def test_lead_clips_at_zero_and_every_eof_shortfall_is_explicit(lead):
    for negatives in range(15):
        n = lead + 2 + negatives
        _, args = _trial(n, {lead, lead + 1})
        pcm = {}
        row = edges._row(pcm, *args)
        assert row["lead_missing"] == max(0, 6 - lead)
        assert row["trail_missing"] == max(0, 4 - negatives)
        assert row["quiet_missing"] == 14 - negatives
        assert row["last_end"] == (lead + 2) * F
        assert row["eligible"] is (lead >= 6 and negatives == 14)
        assert row["views"]["l6k4"] == args[3][0]
        if negatives < 14:
            assert row["state"] == "eof" and row["closed_at"] is None
            assert row["short_same"] is None and len(pcm) == 1
            assert all(row["views"][k] is None for k in edges.NAMES[:-1])
        else:
            assert row["state"] == "closed" and row["closed_at"] == n * F
            assert row["short_same"] and row["views"]["l3k2"] == args[4][0]
            assert len(pcm) == (2 if lead <= 3 else 4)
            for name, part in row["views"].items():
                assert part["start"] == max(0, lead - int(name[1])) * F
                assert part["end"] == (lead + 2 + int(name[3])) * F


@pytest.mark.parametrize(
    "n, end, state",
    [(83, 69, "closed"), (83, 70, "cap_eof"), (88, 70, "cap"), (88, 69, "closed")],
)
def test_exact_decision_tie_and_no_extra_time_from_shortening_the_lead(n, end, state):
    _, args = _trial(n, range(9, end))
    row = edges._row({}, *args)
    assert row["state"] == state
    assert row["views"]["l6k4"] == args[3][0]
    assert args[4][0]["closed"]
    if state == "closed":
        assert row["closed_at"] == 83 * F and row["eligible"]
    else:
        assert args[3][0]["end"] == 83 * F and not row["eligible"]
        assert row["closed_at"] is row["views"]["l3k2"] is None
        assert row["quiet_missing"] == 1


@pytest.mark.parametrize(
    "flaw", ["hash", "short", "length", "writable", "native", "clock"]
)
def test_malformed_or_inconsistent_evidence_is_not_an_abstention(flaw):
    _, args = _trial(40, {9, 10}, dict(ambiguous=False, leading_cut=False))
    originals, seq, evidence, pause, short, entry = args
    key = pause[0]["key"]
    if flaw == "short":
        short[0]["key"] = "0" * 64
    elif flaw == "native":
        entry["ambiguous"] = 1
    elif flaw == "clock":
        evidence = evidence._replace(closed_at=evidence.closed_at - 1)
    else:
        x = originals[key].copy()
        if flaw == "hash":
            x[-1] = 0.125
        if flaw == "length":
            x = x[:-1]
        x.flags.writeable = flaw == "writable"
        originals[key] = x
    with pytest.raises(Invalid):
        edges._row({}, originals, seq, evidence, pause, short, entry)


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    # Real BA1 order, synthetic frame scores. Only the first three rows
    # have activity. No VAD or transcription model is opened.
    root = tmp_path.resolve()
    scores = [_scores(i) for i in range(1204)]
    rows = [row for split in bank.fj.SPLITS for row in _manifest(split)]
    for case, values in zip(rows, scores, strict=True):
        case.update(samples=len(values) * F, onset=1, end=2)
    cases, proof = bank.fj._matrix(rows)
    order = {k: i for i, k in enumerate(cases)}
    monkeypatch.setattr(bank.exp, "source", lambda: dict(git="b" * 40))
    monkeypatch.setattr(bank.journey, "MATRIX", proof["matrix_sha256"])
    monkeypatch.setattr(bank.journey, "bank", lambda path: cases)
    monkeypatch.setattr(bank, "_wave", lambda path, c: _wave(order[c["id"]]))
    monkeypatch.setattr(bank.voice, "Reader", lambda *_: pytest.fail("unexpected VAD"))
    source = dict(bank._source(), git=edges.producer.PRODUCER)
    _, pcm, columns = bank._views(root, cases, scores)
    files = bank._files(cases, scores, pcm, columns, source, bank._ledger(cases))
    bank.stage.store_new(root, root / bank.FOLDER, files)
    pin = sha(files[bank.INDEX])
    monkeypatch.setattr(edges.producer, "INVENTORY", pin)
    monkeypatch.setattr(edges.observation, "INVENTORY", pin)
    native = {
        k: (dict(ambiguous=False, leading_cut=i == 1) if i < 312 else None)
        for k, i in order.items()
    }
    items = {k: ({} if entry else None) for k, entry in native.items()}
    history = {k: {} for k in cases}
    inputs = cases, native, history, items
    monkeypatch.setattr(edges.echo, "load", lambda path: inputs)
    monkeypatch.setattr(edges.signals, "ITEMS", sha(encode(list(items.items()))))
    frames = {k: _frames(scores[i]) for k, i in order.items()}
    monkeypatch.setattr(edges.observation.acoustic, "load", lambda path: frames)
    return root, inputs, columns, frames


def test_sealed_all_rows_deduplicated_in_case_and_view_order(inventory, capsys):
    root, inputs, columns, _ = inventory
    before = edges.signals._seals(*inputs)
    cases, ledger, history, pcm, layout = edges.load(root)
    assert (cases, ledger, history) == inputs[:3]
    assert before == edges.signals._seals(*inputs)
    assert len(layout) == 1204 and list(layout) == list(cases)
    expected = {}
    for row, original in zip(layout.values(), columns["pause"], strict=True):
        assert row["n_intervals"] == len(original)
        assert row["views"]["l6k4"] == (original[0] if original else None)
        for v in row["views"].values():
            if v is not None:
                assert v["end"] - v["start"] == pcm[v["key"]].size
                expected[v["key"]] = None
    assert [r["state"] for r in list(layout.values())[:4]] == [
        "closed",
        "closed",
        "cap",
        "absent",
    ]
    assert list(pcm) == list(expected)
    assert all(sha(x) == k for k, x in pcm.items())
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("flaw", ["vad", "order", "echo", "columns", "source", "wave"])
def test_reject_unbound_or_modified_inputs(inventory, monkeypatch, flaw):
    root, inputs, _, frames = inventory
    if flaw == "vad":
        frames[next(reversed(frames))] = _frames([0.0])
    elif flaw == "order":
        frames[next(iter(frames))] = frames.pop(next(iter(frames)))
    elif flaw == "echo":
        inputs[-1][next(iter(frames))] = None
    elif flaw == "columns":
        (root / bank.FOLDER / "columns.json").write_bytes(b"{}")
    elif flaw == "source":
        monkeypatch.setattr(edges.producer, "PRODUCER", "c" * 40)
    else:
        monkeypatch.setattr(
            bank, "_wave", lambda path, c: -_wave(list(inputs[0]).index(c["id"]))
        )
    with pytest.raises(Invalid):
        edges.load(root)
