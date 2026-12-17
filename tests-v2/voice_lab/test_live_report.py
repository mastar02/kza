"""Synthetic end-to-end controls for BA14 report publication and blocker propagation."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
import live_report as lab


@pytest.fixture
def experiment(monkeypatch):
    bound = dict(source=dict(git="test"), cache_parity={}, replay={}, native={})
    metrics, raw = {}, {}
    first, aligned = object(), object()
    for bank, count in lab.cache.BANKS.items():
        group = dict(
            current=dict(deliveries=5), veto=dict(missing=0, additional=0, deliveries=5)
        )
        requests = deepcopy(group)
        requests["veto"].update(additional=1, deliveries=6)
        one = dict(requests=requests, controls=group)
        metrics[bank] = dict(
            native_observe={
                label: dict(different_waves=0, waves=count)
                for label in lab.inputs.PASSES
            },
            comparison=dict(
                vetoes=[],
                independent_validation=False,
                production_authorized_by_report=False,
                passes=[one, deepcopy(one)],
            ),
        )
        raw[bank] = dict(
            attributed=False,
            parity={
                a: dict(differences_by_field=dict(trace=count, max_wake_ms=count))
                for a in lab.home.ARMS
            },
        )

    def history(banks, fault):
        return dict(
            by_bank=banks,
            blocked_by=[fault],
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            inference_executed=False,
            physical_actions_measured=False,
        )

    old = history(raw, "capture_drift")
    projected = history({s: dict(attributed=True) for s in raw}, "internal_control")

    def select(_root, events):
        assert events is first
        return (
            None,
            {s: {a: ["private_fixture"] for a in lab.home.ARMS} for s in raw},
            dict(summary="a" * 64),
        )

    monkeypatch.setattr(lab, "sources", lambda root: bound)
    monkeypatch.setattr(
        lab, "streams", lambda root, inventory: (metrics, first, aligned)
    )
    monkeypatch.setattr(
        lab.home, "report", lambda _, events: {first: old, aligned: projected}[events]
    )
    monkeypatch.setattr(lab.choices, "load", select)
    return metrics, old, projected


def test_both_clocks_are_visible_and_internal_controls_still_veto(experiment, tmp_path):
    result = lab.audit(tmp_path)
    assert result["blockers"] == dict(
        by_bank={s: [] for s in lab.cache.BANKS}, union=["internal_control"]
    )
    assert result["historical_raw"]["blocked_by"] == ["capture_drift"]
    assert result["historical_clock_aligned"]["blocked_by"] == ["internal_control"]
    assert result["new_brain_receipts"] is False
    assert result["production_authorized_by_report"] is False
    assert result["independent_validation"] is False
    assert result["physical_actions_measured"] is False
    assert b"private_fixture" not in lab.encode(result)
    assert result["mapped_asr"]["guard"] == dict.fromkeys(lab.home.ARMS, 1)


@pytest.mark.parametrize(
    "reason",
    [
        "native_forward",
        "native_reverse",
        "repeat_observe",
        "raw_non_clock_observe",
        "lost_publication",
        "new_control",
        "no_delivery_gain",
        "history_mismatch",
    ],
)
def test_one_failed_condition_vetoes_the_entire_experiment(
    reason, experiment, tmp_path
):
    metrics, old, projected = experiment
    split = "holdout"
    row = metrics[split]
    run = row["comparison"]["passes"][1]
    if reason.startswith("native_"):
        row["native_observe"][reason.split("_")[1]]["different_waves"] = 1
    elif reason.startswith("raw_"):
        old["by_bank"][split]["parity"]["observe"]["differences_by_field"][
            "dropped"
        ] = 1
    elif reason == "repeat_observe":
        row["comparison"]["vetoes"].append(reason)
    elif reason == "lost_publication":
        run["requests"]["veto"]["missing"] = 1
    elif reason == "new_control":
        run["controls"]["veto"]["additional"] = 1
    elif reason == "no_delivery_gain":
        run["requests"]["veto"]["deliveries"] = 5
    else:
        projected["by_bank"][split]["attributed"] = False
    status = lab.audit(tmp_path)["blockers"]
    assert status["by_bank"][split] == [reason]
    assert status["by_bank"]["tune"] == []
    assert set(status["union"]) == {reason, "internal_control"}


@pytest.mark.parametrize(
    "choice,flag",
    [
        (0, "independent_validation"),
        (0, "production_authorized_by_report"),
        (1, "physical_actions_measured"),
        (2, "inference_executed"),
        (1, "independent_validation"),
        (2, "production_authorized_by_report"),
    ],
)
def test_no_authorization_even_if_the_inner_report_changes_scope(
    choice, flag, experiment, tmp_path
):
    obj = experiment[choice]
    if not choice:
        obj = obj["tune"]["comparison"]
    obj[flag] = 0
    with pytest.raises(Invalid):
        lab.audit(tmp_path)


def test_check_input_identities_again_before_publication(
    monkeypatch, experiment, tmp_path
):
    frames = iter((dict(source="a"), dict(source="b")))
    monkeypatch.setattr(lab, "sources", lambda root: next(frames))
    with pytest.raises(Invalid, match="live_changed"):
        lab.run(tmp_path, "ba14-run.json")
    assert not list(tmp_path.iterdir())


def test_closed_report_replay_requires_the_complete_recalculation(experiment, tmp_path):
    name = "ba14-test.json"
    path = tmp_path / name
    pin = lab.run(tmp_path, name)
    data = path.read_bytes()
    assert lab.sha(data) == pin and (path.stat().st_mode & 0o777) == 0o600
    assert json.loads(data)["schema"] == "nexa-synthetic-live-screen-v1"
    assert lab.run(tmp_path, name, pin) == pin
    with pytest.raises(Invalid, match="live_exists"):
        lab.run(tmp_path, name)
    with pytest.raises(Invalid, match="live_digest"):
        lab.run(tmp_path, name, "")
    with pytest.raises(Invalid, match="file_identity"):
        lab.run(tmp_path, name, "0" * 64)
    experiment[0]["tune"]["comparison"]["vetoes"] = ["lost_publication"]
    with pytest.raises(Invalid, match="live_replay"):
        lab.run(tmp_path, name, pin)
    assert path.read_bytes() == data
    path.chmod(0o644)
    with pytest.raises(Invalid, match="file_access"):
        lab.run(tmp_path, name, pin)


@pytest.mark.parametrize(
    "name",
    [
        "ba14-ü.json",
        "ba14-a\0.json",
        "../ba14-a.json",
        "manifest.jsonl",
        "ba14-../a.json",
        "ba14-.json",
        None,
    ],
)
def test_restrict_destination_before_opening_any_evidence(tmp_path, name, monkeypatch):
    monkeypatch.setattr(lab, "audit", lambda root: pytest.fail("called audit"))
    with pytest.raises(Invalid, match="live_name"):
        lab.run(tmp_path, name)


def test_symlink_and_checkout_destinations_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "audit", lambda root: pytest.fail("called audit"))
    name = "ba14-a.json"
    (tmp_path / name).symlink_to(tmp_path / "missing")
    with pytest.raises(Invalid, match="live_exists"):
        lab.run(tmp_path, name)
    with pytest.raises(Invalid, match="regular_file"):
        lab.run(tmp_path, name, "a" * 64)
    (tmp_path / ".git").mkdir()
    with pytest.raises(Invalid, match="path_inside_git"):
        lab.run(tmp_path, name)


def test_cli_never_prints_exception_content(tmp_path, monkeypatch, capsys):
    def fail(*args):
        raise RuntimeError("secret-fixture")

    monkeypatch.setattr(lab.resource, "setrlimit", lambda *args: None)
    monkeypatch.setattr(lab, "run", fail)
    assert lab.main([str(tmp_path), "ba14-test.json"]) == 1
    stream = capsys.readouterr()
    assert not stream.out and stream.err == "ba14_failed\n"
