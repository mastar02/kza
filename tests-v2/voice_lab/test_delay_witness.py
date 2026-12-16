"""Only synthetic markers are generated here. No audio or model access."""

import json
from collections import Counter
from pathlib import Path

import pytest

import array_delay as delay
import delay_witness as audit
import delay_witness_capture as capture
import delay_witness_score as score
import experiment as exp
import test_array_delay as marker

bank = marker.bank
markers = marker.markers
args = marker.args


def item(start="correct_clear", end=None, signature=()):
    return dict(
        before=start, margin=start, after=end or start, reason="fixture"
    ), signature


def test_rotations_and_synchrony_are_not_new_delay_groups():
    assert Counter(
        map(score.group, ("gain_" + code for code in score.native.SCHEDULES))
    ) == {"gain/-80ms": 3, "gain/+80ms": 6, "gain/+160ms": 3, "gain/sync": 1}
    assert score.group("quiet") == "control/quiet"
    assert score.group("clear_2011") == "clear/+160ms"
    with pytest.raises(exp.Invalid):
        score.group("gain_2222")


@pytest.mark.parametrize(
    "lost,expected", [(0, "consistent"), (1, "consistent"), (2, "refuted")]
)
def test_retention_threshold_applies_per_group(lost, expected):
    ok = item()
    veto = item(end="correct_vetoed")
    result = score.summarize([(veto, veto)] * lost + [(ok, ok)] * (50 - lost), False)
    assert result["correct_clear_retained_pct"] == 100 - 2 * lost
    assert result["stability"] == expected


@pytest.mark.parametrize("start", ["missing", "correct_ambiguous", "wrong_ambiguous"])
def test_no_support_is_never_a_pass(start):
    x = item(start)
    result = score.summarize([(x, x)], False)
    assert result["stability"] == "undemonstrated"
    assert result["correct_clear_retained_pct"] is None


@pytest.mark.parametrize(
    "start,control",
    [
        ("wrong_clear", False),
        ("duplicate", False),
        ("duplicate", True),
        ("correct_clear", True),
        ("single_clear", True),
        ("unexpected_clear", True),
    ],
)
def test_wrong_room_or_multiple_publications_are_never_hidden(start, control):
    x = item(start)
    assert score.summarize([(x, x)], control)["stability"] == "refuted"


def test_order_checks_include_identity_and_veto():
    x, y = item(signature=("a",)), item(signature=("b",))
    result = score.summarize([(x, y)], False)
    assert result["order_mismatches_after"] == result["order_mismatches_before"] == 1
    assert result["stability"] == "refuted"
    result = score.summarize(
        [(item(), item(end="correct_vetoed"))] + [(item(), item())] * 100, False
    )
    assert (
        result["order_mismatches_before"] == 0 and result["order_mismatches_after"] == 1
    )
    assert result["stability"] == "refuted"
    with pytest.raises(exp.Invalid, match="not_an_abstention"):
        score.summarize([(x, item("correct_ambiguous", "correct_clear"))], False)


@pytest.mark.parametrize("changed", [True, 1.0, None])
def test_equal_numeric_value_does_not_validate_a_different_signal(changed):
    with pytest.raises(exp.Invalid, match="changed_publication"):
        audit.compare([dict(index=0, n=1)], [dict(index=0, n=changed)], lambda x: x, 1)


def _attach_markers(command, env):
    safe = env.copy()
    assert safe.pop("NEXA_ARRAY_WITNESS") == "sustained-v1"
    assert safe.pop(delay.previous.FLAG) == "strength-v1"
    assert marker._offline(command, safe) == 0
    path = Path(safe["NEXA_ARRAY_RESULTS"])
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row in rows:
        for arm in row["observed"]["arms"].values():
            marker.simulation._attach(arm, False)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return 0


def test_cli_rebuilds_original_witness_and_rejects_modified_stage(
    args, tmp_path, monkeypatch, capsys
):
    base = Path(args[1])
    extra = tmp_path / "observed"
    out = tmp_path / "audit"
    # Only runner identities and the native model execution are fixture substitutes.
    monkeypatch.setattr(audit, "_original", lambda info, commit: info)
    monkeypatch.setattr(
        exp, "source", lambda: dict(git="d" * 40, dirty=False, runners={})
    )
    monkeypatch.setattr(
        capture,
        "reference",
        lambda bank, paths: delay.context(bank, paths) | dict(schema=capture.SCHEMA),
    )
    assert delay.main(args) == 0
    monkeypatch.setattr(exp, "invoke", _attach_markers)
    assert capture.main([args[0], str(extra), *args[2:]]) == 0
    monkeypatch.setattr(
        exp, "invoke", lambda *_: pytest.fail("unexpected native execution")
    )
    capsys.readouterr()
    argv = [
        args[0],
        str(base),
        str(extra),
        str(out),
        "--original-pin",
        exp.digest(base / "run.json"),
        "--witness-pin",
        exp.digest(extra / "run.json"),
    ]
    assert audit.main(argv) == 0
    report = json.loads((out / "run.json").read_text())
    assert report["trials_per_arm"] == 464
    assert set(report["arms"]) == set(marker.probe.ARMS)
    assert (
        report["rollout_eligible"] is report["production_authorized_by_report"] is False
    )
    assert json.loads(capsys.readouterr().out)["report_sha256"] == exp.digest(
        out / "run.json"
    )
    for trial in report["arms"].values():
        assert sum(g["n"] for g in trial["groups"].values()) == 464
    bad = tmp_path / "bad"
    argv[3] = str(bad)
    assert audit.main([*argv[:-1], "a" * 64]) == 1
    trace = extra / "paired" / "trace.jsonl"
    trace.write_text(trace.read_text() + "\n")
    rec = extra / "run.json"
    attack = json.loads(rec.read_text())
    attack["pins"][trace.name] = exp.digest(trace)
    rec.write_text(json.dumps(attack))
    argv[-1] = exp.digest(rec)
    assert audit.main(argv) == 1
    assert not bad.exists() and str(tmp_path) not in capsys.readouterr().err


def test_original_requires_readers_matching_the_historical_tree(monkeypatch):
    monkeypatch.setattr(exp, "version", lambda argv: "unrelated.py")
    with pytest.raises(exp.Invalid, match="changed_runners"):
        audit._original(dict(source=dict(runners={"file": "a"})), capture.BASE)


def test_one_level_series_for_each_clip_of_each_arm():
    c = audit.validation.Collector()
    c.clips = [{a: [{}, {}] for a in marker.probe.ARMS}]
    c.series = [{a: [[], []] for a in marker.probe.ARMS}]
    assert audit._count(c) == 6
    c.series[0]["primary"].pop()
    c.series[0]["all_p12"].append([])
    with pytest.raises(exp.Invalid, match="missing_levels"):
        audit._count(c)


@pytest.mark.parametrize("n", (0, 2))
def test_truncated_or_extra_observation_fails(n):
    row = {"index": 0}
    with pytest.raises(ValueError):
        audit.compare([row], [row] * n, lambda r: r, 1)


def test_unknown_validation_errors_never_disclose_paths(monkeypatch, capsys):
    def fail(_):
        raise exp.Invalid("untrusted detail")

    monkeypatch.setattr(audit, "run", fail)
    assert (
        audit.main(
            ["a", "b", "c", "d", "--original-pin", "pin", "--witness-pin", "pin"]
        )
        == 1
    )
    assert capsys.readouterr().err == "invalid_evidence\n"
