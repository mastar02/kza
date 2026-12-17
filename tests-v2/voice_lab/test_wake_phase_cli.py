"""End-to-end SF-W1 statistics on two synthetic score tables."""

import json
from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_wake_phase import _fixture, PRIMARY, EXTRA, VOICE
import wake_phase as phase
import wake_phase_cli as cli


def bank():
    cases = {}
    records = []
    for request in (True, False):
        key = "action" if request else "control"
        for lead in phase.LEADS:
            row, case = _fixture(lead, frames=25)
            row["id"] = key
            if request:
                if lead in phase.VAD:
                    row["vad"][lead + 2] = VOICE
                # Only k=1 and k=2 cross, with a one-frame shift. The two
                # crossings straddle ages 17 and 18 on the frozen VAD clock.
                if lead in (31, 32):
                    tick = lead + 19 + (lead - 31)
                    row["tempo11"][tick * 11 // 10] = EXTRA
                    row["extra"][tick] = EXTRA
            else:
                row["primary"][lead + 7] = PRIMARY
            records.append(row)
        cases[key] = dict(case, id=key, request=request)
    return cases, records


def tape(rows):
    return b"".join(map(encode, rows))


def test_controls_repeats_in_both_directions_and_shift_histograms():
    cases, records = bank()
    fwd = phase.rows(tape(records), cases)
    rev = phase.rows(tape(reversed(records)), cases, reverse=True)
    out = phase.summarize(cases, fwd, rev)
    assert out["phase_controls_passed"] and out["rows_per_pass"] == 24
    d = out["groups"]["requests"]
    for name in ("extra", "either", "tempo11"):
        x = d["crossings"][name]
        assert x["cold"] == 0 and x["histogram"][2] == 1
        assert x["by_phase"] == [0, 1, 1] + [0] * 7
        assert (x["always"], x["variable"], x["never"]) == (0, 1, 0)
        assert x["moved"] == x["max_shift_frames"] == 1
    assert d["crossings"]["tempo12"]["never"] == 1
    assert d["first_extra_age"] == dict(absent=8, by_17=1, at_least_18=1, no_vad=0)
    assert d["age_category_changed"] == 1
    assert out["groups"]["controls"]["crossings"]["either"]["always"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "prefix_hits",
        "primary_pairs",
        "tempo11_pairs",
        "tempo12_pairs",
        "extra_pairs",
        "different_order_rows",
    ],
)
def test_bad_control_blocks_attribution_even_if_thresholds_do_not_move(change):
    cases, records = bank()
    fwd = phase.rows(tape(records), cases)
    rev = deepcopy(fwd)
    block = rev["action"]
    if change == "prefix_hits":
        block[30]["primary"][2] = PRIMARY
    elif change == "primary_pairs":
        block[35]["primary"][-1] = 1
    elif change == "different_order_rows":
        block[0]["vad"][0] = VOICE
    else:
        key = "tempo12" if change == "tempo12_pairs" else "tempo11"
        block[40][key][-1] = 1
        block[40]["extra"][-1] = 1
    out = phase.summarize(cases, fwd, rev)
    assert out["checks"][change] >= 1 and not out["phase_controls_passed"]


def test_wrong_order_missing_repeated_or_noncanonical_lines_are_rejected():
    cases, records = bank()
    raw = tape(records)
    for value in (
        tape(reversed(records)),
        tape(records[1:]),
        raw[:-1],
        raw + b"\n",
        raw.replace(b"\n", b"\r\n"),
        raw.replace(b'"lead":0,', b'"lead":1,"lead":0,', 1),
    ):
        with pytest.raises(Invalid):
            phase.rows(value, cases)


def test_published_and_rechecked_bytes_require_the_same_traces(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    cases, records = bank()
    monkeypatch.setattr(cli, "inventory", lambda root: cases)
    monkeypatch.setattr(cli, "source", lambda p: dict(producer=p))
    pins = []
    for label, data in (("forward", records), ("reverse", reversed(records))):
        f = tmp_path / f"sfw1-test-{label}.jsonl"
        raw = tape(data)
        f.write_bytes(raw)
        f.chmod(0o600)
        pins.append(sha(raw))
    params = (tmp_path, "test", cli.PRODUCERS[0], *pins)
    digest = cli.execute(*params)
    report = (tmp_path / "sfw1-score-test" / "index.json").read_bytes()
    assert digest == sha(report) == cli.execute(*params, verify=digest)
    z = json.loads(report)
    assert z["synthetic_only"] and not z["production_authorized_by_report"]
    with pytest.raises(Invalid):
        cli.execute(*params)
    with pytest.raises(Invalid):
        cli.execute(*params, verify="a" * 64)
    f.write_bytes(raw + b" ")
    with pytest.raises(Invalid):
        cli.execute(*params, verify=digest)
