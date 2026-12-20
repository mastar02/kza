"""FT56-VA. Synthetic selection, frozen replay and verifier failures."""

from itertools import product
import json
from unittest.mock import patch

import pytest

import causal_budget as budget
import causal_inputs as base
import causal_select as select
from experiment import Invalid
from hybrid_run import encode, sha
from test_causal_inputs import scores
from test_initial_coverage import _inventory


def _row(hits, fast, requests=0, total=0):
    paired = dict(
        first_confirmed_complete=dict(lost=0),
        first_complete=dict(lost=0),
        first_uncertain=dict(gained=0),
        first_confirmed_complete_slower=0,
        first_confirmed_complete_faster=total,
    )
    return dict(
        minimum_hits=hits,
        fast_quiet=fast,
        all=dict(paired=paired),
        request=dict(paired=dict(first_confirmed_complete_faster=requests)),
    )


def test_all_vetoes_and_four_rank_keys_are_order_independent(monkeypatch):
    rows = {
        (h, q): _row(h, q) for h, q in product((12, 16, 20, 24, 80), (6, 8, 10, 14))
    }
    for key in ((12, 6), (12, 8), (12, 10), (16, 6)):
        rows[key] = _row(*key, requests=30, total=30)
    rows[12, 6]["all"]["paired"]["first_confirmed_complete"]["lost"] = 1
    rows[12, 8]["all"]["paired"]["first_complete"]["lost"] = 1
    rows[12, 10]["all"]["paired"]["first_uncertain"]["gained"] = 1
    rows[16, 6]["all"]["paired"]["first_confirmed_complete_slower"] = 1
    rows[24, 6] = _row(24, 6, 1, 20)  # 8, 160
    rows[16, 8] = _row(16, 8, 4, 4)  # 24, 24
    rows[16, 10] = _row(16, 10, 6, 9)  # 24, 36
    rows[20, 8] = _row(20, 8, 4, 6)  # 24, 36
    rows[20, 10] = _row(20, 10, 6, 9)  # 24, 36
    report = dict(
        slots=160, readable_slots=160, baseline={}, presets=list(rows.values())
    )
    monkeypatch.setattr(budget, "report", lambda *a, **kw: report)
    for _ in range(2):
        d = select._design(None, None)
        assert d["selected"] == rows[20, 10]
        assert sum(not c["passes_veto"] for c in d["candidates"]) == 4
        assert max(c["rank"] for c in d["candidates"] if c["passes_veto"]) == [
            24,
            36,
            20,
            10,
        ]
        report["presets"].reverse()
    report["presets"][-1] = report["presets"][0]
    with pytest.raises(Invalid, match="candidates"):
        select._design(None, None)


@pytest.fixture(scope="module")
def grid():
    inv = _inventory([])
    values = scores(inv)
    # A request and control benefit from 16/6. The 12-hit fast path
    # splits another control. A held-out request breaks 16/6 only later.
    for i, hits in (
        (2, range(32, 48)),
        (40, range(30, 46)),
        (41, (*range(26, 38), 46, 47, 48)),
        (82, (*range(24, 40), 46, 47)),
    ):
        values[i] = values[i + 240] = [float(j in hits) for j in range(68)]
    return inv, values


@pytest.fixture
def sealed(grid, tmp_path, monkeypatch):
    inv, values = grid
    monkeypatch.setattr(base, "_load", lambda root: inv)
    monkeypatch.setattr(base, "_source", lambda: {"synthetic": True})
    with patch.object(base, "_measure", return_value=values):
        pin = base.load(tmp_path, None)[0]
    monkeypatch.setattr(base, "_measure", lambda *a: pytest.fail("fresh acquisition"))
    return tmp_path, pin


def test_canonical_cli_freezes_then_scores_just_one_policy(sealed, grid, capsysbinary):
    root, pin = sealed
    args = [str(root), "--inventory", pin]
    assert select.main(args) == 0
    raw, err = capsysbinary.readouterr()
    d = json.loads(raw)
    assert not err and encode(d) == raw == encode(select.run(root, pin))
    assert raw.endswith(b"\n") and b"evaluation" not in raw
    assert d["inventory"] == pin and d["split"] == "design" and d["slots"] == 160
    assert d["scores_sha256"] == sha((root / base.FOLDER / "scores.json").read_bytes())
    assert d["synthetic_only"] and not d["production_authorized_by_report"]
    assert d["report_sha256"] == sha(encode(budget.report(*grid)))
    assert len(d["candidates"]) == 20
    assert (d["selected"]["minimum_hits"], d["selected"]["fast_quiet"]) == (16, 6)
    assert d["selected"]["all"]["paired"]["first_confirmed_complete_faster"] == 2

    holdout = select._holdout

    def observe(*args):
        with patch.object(budget, "intervals", wraps=budget.intervals) as trial:
            result = holdout(*args)
        assert trial.call_count == 156
        assert all(
            c.kwargs == dict(minimum_hits=16, fast_quiet=6)
            for c in trial.call_args_list
        )
        return result

    with patch.object(select, "_holdout", side_effect=observe):
        assert select.main([*args, "--design", sha(raw)]) == 0
    line, err = capsysbinary.readouterr()
    e = json.loads(line)
    assert not err and encode(e) == line == encode(select.run(root, pin, sha(raw)))
    assert e["design_sha256"] == sha(raw)
    assert e["split"] == "evaluation" and e["readable_slots"] == 312
    assert not {"candidates", "presets", "report_sha256"}.intersection(e)
    assert e["passes_veto"] is False
    assert e["selected"]["off_literal"]["paired"]["first_complete"]["lost"] == 1
    oracle = budget.report(*grid, split="evaluation")
    assert e["baseline"] == oracle["baseline"] and e["selected"] == oracle["presets"][4]
    # A different policy would pass. It cannot replace the frozen choice.
    assert select._passes(oracle["presets"][5])
    assert not any(k in line for k in (b"Nexa", b"wav", b"active_end"))


def test_no_loss_can_also_be_reported(grid):
    inv, values = grid
    values = values.copy()
    values[82] = values[322] = values[2]
    result = select._holdout(inv, values, _row(16, 6))
    assert result["passes_veto"] is True
    assert (
        result["selected"]["off_literal"]["paired"]["first_confirmed_complete_faster"]
        == 1
    )


def test_changed_digest_or_unselected_design_result_blocks_holdout(
    sealed, grid, capsys
):
    root, pin = sealed
    raw = encode(select.run(root, pin))
    with patch.object(
        select, "_holdout", side_effect=AssertionError("premature holdout")
    ):
        assert (
            select.main([str(root), "--inventory", pin, "--design", sha(raw.rstrip())])
            == 2
        )
        assert capsys.readouterr() == ("", '{"error":"ft56va_invalid"}\n')
        changed = budget.report(*grid)
        changed["presets"][-1]["control"]["first_pcm_seconds"] += 1
        with patch.object(budget, "report", return_value=changed):
            with pytest.raises(Invalid, match="ft56va_design"):
                select.run(root, pin, sha(raw))


def test_valid_scores_cannot_bypass_the_original_columns_check(sealed):
    root, pin = sealed
    columns = root / base.FOLDER / "columns.json"
    columns.write_bytes(columns.read_bytes() + b" ")
    with patch.object(
        select, "_design", side_effect=AssertionError("unverified source")
    ):
        with pytest.raises(Invalid, match="seal"):
            select.run(root, pin)


@pytest.mark.parametrize("file", ("index.json", "scores.json"))
def test_authenticated_read_after_original_verification_detects_replacement(
    sealed, file
):
    root, pin = sealed
    real = base.load

    def replaced(root, expected):
        assert expected == pin
        result = real(root, expected)
        path = root / base.FOLDER / file
        path.write_bytes(path.read_bytes() + b" ")
        return result

    with (
        patch.object(base, "load", side_effect=replaced),
        patch.object(select, "_design", side_effect=AssertionError("unsealed data")),
    ):
        with pytest.raises(Invalid, match="seal"):
            select.run(root, pin)


def test_input_or_consumer_drift_before_return_is_an_error(sealed):
    root, pin = sealed
    with patch.object(
        select, "_source", side_effect=[{"revision": 1}, {"revision": 2}]
    ):
        with pytest.raises(Invalid, match="ft56va_drift"):
            select.run(root, pin)
    real = select._design

    def replace(*args):
        result = real(*args)
        p = root / base.FOLDER / "scores.json"
        p.write_bytes(p.read_bytes() + b" ")
        return result

    with patch.object(select, "_design", side_effect=replace):
        with pytest.raises(Invalid, match="seal"):
            select.run(root, pin)


def test_never_issue_a_new_inventory_when_pins_are_missing_or_malformed(tmp_path):
    valid = "a" * 64
    with patch.object(base, "load", side_effect=AssertionError("producer invoked")):
        for pin, design in (
            (None, None),
            (valid.upper(), None),
            (valid, ""),
            (valid, False),
            (valid, valid + "\n"),
        ):
            with pytest.raises(Invalid, match="ft56va_pin"):
                select.run(tmp_path, pin, design)
    assert not list(tmp_path.iterdir())
