"""Synthetic FT77-I fixtures. Frame and pass seals only, no installed engines."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import alternate_inputs as alt
import causal_compare as compare
import delivery_causal_table as table
from experiment import Invalid
from hybrid_run import encode, sha
from test_causal_reads import measure
from test_initial_coverage import _inventory

F = alt.timing.F
HITS = {
    80: (7, 8, 17, 18),  # short splits, pause closes
    81: (1, 3),  # insufficient lead
    82: (65, 66),  # open at EOF
    83: (8, 9, 48, 49, 50),  # next hit just outside the 24-frame observation
    84: (8, 9, 24, 25),  # immediate continuation after real closure
    86: (8, 9, 46, 47),  # two hits exactly at the end of the observation
    85: (50, 51),  # too little post-close evidence
}


@pytest.fixture(scope="module")
def bank():
    inv = _inventory([])
    scores = [
        None
        if slot[3] is None
        else [float(j in HITS.get(i % 240, ())) for j in range(slot[3].size // F)]
        for i, slot in enumerate(inv.slots)
    ]
    originals, columns = compare.basis.views(inv, scores)
    data = inv, originals, columns
    source = {"basis": {"base": {"git": compare.PRODUCER}}}
    inventory = compare.basis._files(inv, scores, columns, originals, source["basis"])
    contexts = {name: dict(model=name) for name in alt.NAMES}
    files = {}
    for name, context in contexts.items():
        run = measure(originals)
        if name in ("q17", "turbo"):
            run["diagnostics"] = None
        if name == "q17":
            for rows in run["passes"]:
                for row in rows:
                    row["read"]["tokens"] = 1
            # Preserve a disagreement, even though neither transcript is usable.
            target = columns["pause"][80][0]["key"]
            later = next(r for r in run["passes"][1] if r["key"] == target)
            later["read"].update(status="truncated", tokens=64)
        files[name] = compare.reads._outputs(
            sha(inventory["index.json"]), name, source, context, *data, run
        )
    return SimpleNamespace(
        data=data,
        scores=scores,
        inventory=inventory,
        files=files,
        contexts=contexts,
        source=source,
    )


@pytest.fixture
def bound(bank, tmp_path, monkeypatch):
    checkout = deepcopy(bank.source)
    checkout["basis"]["base"]["git"] = "c" * 40
    monkeypatch.setattr(compare.reads, "_source", lambda: deepcopy(checkout))
    monkeypatch.setattr(compare, "SOURCE", sha(encode(bank.source)))
    monkeypatch.setattr(compare, "INVENTORY", sha(bank.inventory["index.json"]))
    monkeypatch.setattr(compare.basis, "_load", lambda root: bank.data[0])
    monkeypatch.setattr(
        compare, "CONTEXT", {n: sha(encode(c)) for n, c in bank.contexts.items()}
    )
    store = compare.stage.store_new
    store(tmp_path, tmp_path / compare.basis.FOLDER, bank.inventory)
    pins = {}
    for name in reversed(alt.NAMES):
        files = bank.files[name]
        store(tmp_path, tmp_path / ("ft56c-" + name), files)
        pins[name] = sha(files["index.json"])
    return tmp_path, pins


def test_all_slots_and_both_orders_without_reopening_a_reader(bank, bound, capsys):
    with (
        patch.object(compare.basis, "_measure") as vad,
        patch.object(compare.vd, "_open") as asr,
        patch.object(compare.basis, "_load", wraps=compare.basis._load) as replay,
    ):
        slots, pcm, layout, views, clock, tails, readings = alt.load(*bound)
    vad.assert_not_called()
    asr.assert_not_called()
    assert replay.call_count == 2
    assert capsys.readouterr() == ("", "")
    assert slots is bank.data[0].slots
    assert list(layout) == [str(i) for i in range(480)]
    assert list(views) == list(clock) == list(tails) == ["pause"]
    parts, events, after = views["pause"], clock["pause"], tails["pause"]
    assert [i for i, s in enumerate(slots) if s[3] is None] == [
        90,
        91,
        144,
        145,
        330,
        331,
        384,
        385,
    ]
    keys = {}
    for i, slot in enumerate(slots):
        wave = slot[3]
        row = layout[str(i)]
        assert row == layout[str(i % 240)]
        assert row["native_leading_cut"] is row["native_ambiguous"] is None
        assert parts[i] == (bank.data[2]["pause"][i] or [])
        if not parts[i]:
            assert row == alt.edges._row({}, {}, (), None, [], [], None)
            assert events[i] is after[i] is None
            continue
        assert events[i].primary is events[i].bank is events[i].probe is None
        assert events[i].pulse_at() is None
        assert row["views"]["l6k4"] == parts[i][0]
        assert tuple(row["views"]) == alt.edges.NAMES
        for corner in row["views"].values():
            if corner is None:
                continue
            key = corner["key"]
            keys.setdefault(key, None)
            raw = wave[corner["start"] : corner["end"]].tobytes()
            assert pcm[key].tobytes() == raw and sha(raw) == key
            with pytest.raises(ValueError):
                pcm[key].setflags(write=True)
    assert list(pcm) == list(keys)
    assert tuple(readings) == alt.NAMES
    for pair in readings.values():
        assert type(pair) is tuple and len(pair) == 2
        assert list(pair[0]) == list(pair[1]) == list(bank.data[1])
    q = [col[parts[80][0]["key"]] for col in readings["q17"]]
    assert [(r["status"], r["tokens"]) for r in q] == [("empty", 1), ("truncated", 64)]
    assert layout["80"]["short_same"] is False
    assert events[80].closed_at == 33
    assert after[80].original.state == "quiet"
    assert layout["81"]["lead_missing"] == 5 and not layout["81"]["eligible"]
    assert layout["82"]["state"] == "eof" and after[82] is None
    assert sum(bool(p) for p in layout["82"]["views"].values()) == 1
    assert len(parts[83]) == 2 and after[83].original.state == "quiet"
    assert after[84].original == alt.veto.Verdict("continued", 2, "adjacent")
    assert after[85].original == alt.veto.Verdict("unknown", 2, "eof")
    assert after[86].original == alt.veto.Verdict("continued", 24, "adjacent")
    # Identical PCM on this constant synthetic signal cannot merge intervals.
    assert len(parts[86]) == 2 and parts[86][0]["key"] == parts[86][1]["key"]
    assert events[86].closed_at == 24 and layout["86"]["n_intervals"] == 2
    # Exercise the FT75 join with no text to project and no phonetic hits.
    empty = dict.fromkeys(table.inputs.NAMES, (False, False))
    tape = {k: empty if row["eligible"] else None for k, row in layout.items()}
    records = table._observe(tape, views, clock, tails, readings, {})
    assert len(records) == 480
    assert records[80][0]["closed", "original"] == (True, True)
    assert records[84][0]["closed", "original"] == (False, False)


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "duplicate", "type", "uppercase", "path"]
)
def test_exact_engine_inventory_before_io(fault, tmp_path):
    pins = {name: sha(name.encode()) for name in alt.NAMES}
    if fault == "missing":
        del pins["turbo"]
    elif fault == "extra":
        pins["other"] = "7" * 64
    elif fault == "duplicate":
        pins["nano"] = pins["ctces"]
    elif fault == "type":
        pins["q17"] = True
    elif fault == "uppercase":
        pins["q17"] = "A" * 64
    else:
        tmp_path = alt.Path("relative")
    with patch.object(compare, "_source") as source, pytest.raises(Invalid):
        alt.load(tmp_path, pins)
    source.assert_not_called()


@pytest.mark.parametrize(
    "fault", ["slot", "score", "mirror", "gap", "width", "later", "precision", "pulse"]
)
def test_no_repaired_or_borrowed_evidence(bank, monkeypatch, fault):
    inv, originals, columns = bank.data
    columns, scores = deepcopy(columns), deepcopy(bank.scores)
    if fault == "slot":
        columns["short"].pop()
    elif fault == "score":
        scores[90] = scores[330] = []
    elif fault == "mirror":
        scores[240][0] = 0.25
    elif fault == "gap":
        scores[80] = scores[320] = None
    elif fault == "width":
        scores[80].pop()
        scores[320].pop()
    elif fault == "later":
        columns["pause"][83][1]["key"] = columns["pause"][83][0]["key"]
    elif fault == "precision":
        scores[80][0] = scores[320][0] = 0.1
    else:
        monkeypatch.setattr(
            alt, "Frame", lambda v, *_: alt.timing.Frame(v, 0.0, 0.0, 1.0)
        )
    with pytest.raises(Invalid), alt.journey._evidence():
        alt._geometry((inv, originals, columns), scores)


@pytest.mark.parametrize(
    "bad",
    [
        "ft56-intervals/scores.json",
        "ft56c-rnnte/passes.json",
        "ft56c-rnnte/forward-short_160.json",
        "ft56c-rnnte/extra.json",
    ],
)
def test_even_unreported_files_must_verify(bound, bad):
    root, pins = bound
    (root / bad).write_bytes(b"{}")
    with pytest.raises(Invalid):
        alt.load(root, pins)


def test_swapped_engine_is_not_the_same_receipt(bound):
    root, pins = bound
    pins["rnnte"], pins["ctces"] = pins["ctces"], pins["rnnte"]
    with pytest.raises(Invalid):
        alt.load(root, pins)


def test_drift_after_the_first_verification_is_rejected(bound, monkeypatch):
    root, pins = bound

    def changed(*args):
        (root / "ft56c-q17/reverse-pause_160.json").write_bytes(b"{}")
        return {}

    monkeypatch.setattr(alt, "_readings", changed)
    with pytest.raises(Invalid):
        alt.load(root, pins)


@pytest.mark.parametrize(
    "fault", ["forward", "reverse", "omitted", "divergent", "bool"]
)
def test_verified_pass_order_and_disagreement_are_binding(bank, fault):
    canonical = dict.fromkeys(bank.data[1])
    pair = [canonical.copy(), dict.fromkeys(reversed(canonical))]
    changed = 0
    if fault == "forward":
        pair[0] = pair[1]
    elif fault == "reverse":
        pair[1] = pair[0]
    elif fault == "omitted":
        pair[1].popitem()
    elif fault == "divergent":
        changed = 1
    else:
        changed = False
    with (
        patch.object(compare, "_passes", return_value=(pair, changed)),
        pytest.raises(Invalid),
    ):
        alt._readings(None, None, bank.data, [("nano", "")])


def test_evaluator_drift_cannot_reuse_the_historical_identity(bound, monkeypatch):
    before = compare._source()
    after = (before[0], dict(before[1], git="e" * 40))
    monkeypatch.setattr(alt, "_readings", lambda *_: {})
    with (
        patch.object(compare, "_source", side_effect=[before, after]),
        pytest.raises(Invalid),
    ):
        alt.load(*bound)
