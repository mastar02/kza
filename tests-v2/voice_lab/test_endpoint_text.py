"""EA4. No neural inference, playback or network calls."""

from copy import deepcopy
import json
import pytest

import endpoint_reads as ep
import endpoint_text as t
from experiment import Invalid
from test_endpoint_report import toy_inputs
from test_endpoint_reads import fake


@pytest.fixture
def grid(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    cases, events = toy_inputs(root)
    for n, case in enumerate(cases.values()):
        case["item"] = n
    raw, _ = ep.compare(cases, events, root, infer=fake)
    monkeypatch.setattr(
        t.ep, "_inputs", lambda *a: (cases, events, raw, None, dict(report="a" * 64))
    )
    monkeypatch.setattr(t, "source", lambda: dict(git="b" * 40))
    return root, cases, events, raw


@pytest.mark.parametrize("col", t.COLUMNS)
@pytest.mark.parametrize("kind,shadow", [(1, ""), (5, ""), (5, "   "), (5, "other")])
def test_no_new_vote_and_no_other_changes(grid, col, kind, shadow):
    _, cases, events, orig = grid
    case = next(iter(cases.values()))
    row = json.loads(orig["b-cur"].splitlines()[0])
    clip = dict(events["b-cur"][0]["clips"][0], kind=kind, shadow=shadow)
    row.update(kind=kind, shadow=shadow)
    before = deepcopy((case, clip, row))
    transformed, adapted, (whole, words, vote) = t.render(case, clip, row, col)
    assert whole and words == ("t" in col)
    assert vote == ("v" in col and kind == 5 and bool(shadow.strip()))
    expected = case["text"] if vote else shadow
    assert transformed == dict(clip, shadow=expected)
    reads = (
        [dict(r, text=case["text"]) for r in row["reads"]] if words else row["reads"]
    )
    assert adapted == dict(row, shadow=expected, reads=reads)
    assert before == (case, clip, row)


@pytest.mark.parametrize("edge", ("start", "end"))
def test_every_sample_matters(grid, edge):
    _, cases, events, orig = grid
    case = next(iter(cases.values()))
    row = json.loads(orig["b-h90"].splitlines()[0])
    clip = dict(events["b-h90"][0]["clips"][0], start=case["onset"], end=case["end"])
    assert t.render(case, clip, row, "tv")[-1] == (True, True, True)
    clip[edge] += 1 if edge == "start" else -1
    assert t.render(case, clip, row, "tv") == (clip, row, (False, False, False))


def test_seal_preserves_identities_and_partial_controls(grid):
    root, _, _, raw = grid
    out = root / "ea4-first"
    cases, cols, info, pin = t.select(root, out)
    assert len(cols) == 8
    for m in t.NATIVE:
        assert raw["b-" + m] == cols[m + "-o"][-1]
    assert t.select(root, out, pin) == (cases, cols, info, pin)
    rows = [json.loads(line) for line in cols["h90-tv"][-1].splitlines()]
    assert rows[1]["shadow"] != "Nexa, ejemplo de referencia"
    assert rows[2]["shadow"] == cases[rows[2]["id"]]["text"]
    assert not cases[rows[2]["id"]]["request"]
    assert info["substitutions"]["h90-tv"] == dict(
        publications=3, whole=2, turbo=2, verifier=2
    )
    with pytest.raises(Invalid):
        t.select(root, out)
    with pytest.raises(Invalid):
        t.select(root, out, "0" * 64)
    (out / "cur-t.jsonl").write_bytes(b"{}\n")
    with pytest.raises(Invalid):
        t.select(root, out, pin)


@pytest.mark.parametrize("failure", ["data", "order", "slot", "directory"])
def test_modified_input_rejected(grid, failure):
    root, _, events, raw = grid
    folder = root / "ea4-first"
    if failure == "data":
        raw["b-cur"] = raw["b-cur"].replace(b'"rms":0.05', b'"rms":0.15')
    if failure == "order":
        events["b-cur"].reverse()
    if failure == "slot":
        raw["b-cur"] += raw["b-cur"].splitlines()[0] + b"\n"
    if failure == "directory":
        folder = root / "elsewhere"
    with pytest.raises((Invalid, ValueError)):
        t.select(root, folder)
    assert not (folder / "report.json").exists()


def test_empty_positions_stay_in_denominator(grid):
    _, cases, _, _ = grid
    k = list(cases)[1]
    evidence = {
        key: dict(flags=["first_full", "admitted"] if key == k else []) for key in cases
    }
    r = dict(cases=evidence, requests=dict(first_full=1))
    tallies = t.tally(
        cases, r, {(k, 0): dict(multi_rate_gate=None, reason=None, admitted=True)}
    )
    assert tallies["items"] == {
        "0": {"n": 1},
        "1": {"n": 1, "first_full": 1, "admitted": 1},
    }
    assert tallies["first_full_gates"] == {"admitted": 1}
    r["requests"]["first_full"] = 2
    with pytest.raises(Invalid):
        t.tally(
            cases,
            r,
            {} | {(k, 0): dict(multi_rate_gate="matched", reason=None, admitted=True)},
        )
