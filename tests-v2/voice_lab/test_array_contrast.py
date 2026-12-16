"""PR6 uses synthetic events and the full PR5 fixture. No recordings or ONNX."""

import copy
import json

import pytest

import array_contrast as run
import array_contrast_score as score
import array_tempo as cache
import array_tempo_matrix as matrix
import experiment as exp
import test_array_tempo as producer
import test_array_tempo_matrix as old
from array_delay_native import records

synthetic = old.synthetic
R, D = score.ARMS


def witness(arm, tempo=True, room=0):
    return dict(
        room=room,
        tempo=tempo,
        input="a" * 64,
        reference=False,
        relative=True,
        allowed=arm == D,
    )


def reference(row):
    room = row["rooms"][row["published"].pop()["room"]]
    room.update(
        published=0,
        dropped=1,
        drops=[dict(stage="secondary_publication", cause="lab_secondary_yield")],
    )
    return row


@pytest.fixture
def example():
    plan = cache.plan(producer.grid())
    plan["trials"] = plan["trials"][:4]
    raw, links = producer.rows(plan)
    arms = {}
    for arm in score.ARMS:
        row = old.send(old.event(plan, links, arm=arm))
        if arm == R:
            reference(row)
        row["vetoes"] = [witness(arm)]
        arms[arm] = run._fresh(row, (0, 0, False, arm), plan, links, raw)
    for arm, current in [(score.PR3, D), (score.PR4, R)]:
        arms[arm] = copy.deepcopy(arms[current])
        arms[arm].pop("vetoes")
        arms[arm]["arm"] = arm
    return plan, links, raw, arms


def flags(example, number=0):
    plan, _, _, arms = example
    s = plan["samples"][0] | {"id": f"tune-0-{number:03}-0"}
    record = score.Results().add(s, plan["trials"][0], arms)
    return set(record["differences"])


def test_observed_secondary_recovery_identifies_opportunity_and_widening(example):
    assert flags(example) >= {
        "gain",
        "pr4_explained",
        "new_tempo",
        "raw_opportunity",
        "attributed_tempo",
    }
    assert "unattributed_change" not in flags(example)
    for number in [17, 54, 57]:
        assert flags(example, number) >= {
            "added_control",
            "new_exposure",
            "unattributed_change",
        }
        assert "pr4_explained" not in flags(example, number)
    arms = example[-1]
    arms[D] = copy.deepcopy(arms[R])
    arms[D]["arm"] = D
    arms[D]["vetoes"] = [witness(D)]
    score.check_witnesses(arms[D])
    assert "raw_opportunity" in flags(example) and "gain" not in flags(example)


def test_observed_primary_requires_identical_boundary_and_ambiguous_reference(example):
    plan, links, _, arms = example
    for arm in arms:
        arms[arm] = old.send(
            old.event(plan, links, arm=arm),
            tempo=False,
            ambiguous=arm in (R, score.PR4),
        )
        if arm in score.ARMS:
            arms[arm]["vetoes"] = [witness(arm, tempo=False)]
            score.check_witnesses(arms[arm])
    assert flags(example) >= {
        "gain",
        "pr4_explained",
        "attributed_primary",
        "clear_upgrade",
        "solo_upgrade",
    }
    arms[D]["published"][0]["end"] -= 640
    assert "primary_changed" in flags(example)
    assert "pr4_explained" not in flags(example)


@pytest.mark.parametrize(
    "field,value",
    [
        ("input", ""),
        ("input", "broken"),
        ("reference", 1),
        ("room", True),
        ("room", 1),
        ("allowed", False),
        ("relative", False),
        ("tempo", False),
        ("unused", 0),
    ],
)
def test_inconsistent_or_crossed_witness_rejected(example, field, value):
    plan, links, raw, arms = example
    row = arms[D]
    row["vetoes"][0][field] = value
    with pytest.raises(exp.Invalid):
        run._fresh(row, (0, 0, False, D), plan, links, raw)


def test_required_witness_and_unique_opening(example):
    for checks in ([], [witness(D)] * 2):
        with pytest.raises(exp.Invalid):
            score.check_witnesses(example[-1][D] | {"vetoes": checks})
    row = example[-1][R]
    row["vetoes"][0].update(reference=True, relative=False, allowed=True)
    with pytest.raises(exp.Invalid):
        score.check_witnesses(row)


def test_reference_drift_or_different_material_never_explains_gain(example):
    arms = example[-1]
    arms[score.PR4]["rooms"][0]["guard"] = 1
    assert "reference_drift" in flags(example) and "attributed_gain" not in flags(
        example
    )
    arms[score.PR4]["rooms"][0]["guard"] = 0
    arms[D]["vetoes"][0]["input"] = "b" * 64
    assert "checks_changed" in flags(example) and "attributed_gain" not in flags(
        example
    )
    arms[R]["vetoes"][0]["input"] = "b" * 64
    arms[D]["calls"][0]["starts"][1] = 0
    assert "calls_changed" in flags(example) and "attributed_gain" not in flags(example)
    arms[R]["calls"][0]["starts"][1] = 0
    arms[score.PR4]["calls"][0]["starts"][1] = 0
    assert "attributed_gain" not in flags(example)


def test_crossed_order_cut_and_wrong_room_are_distinct(example):
    plan, links, raw, arms = example
    with pytest.raises(exp.Invalid, match="trial_order"):
        run._fresh(copy.deepcopy(arms[D]), (0, 0, True, D), plan, links, raw)
    arms[D]["published"][0]["cut"] = True
    assert "partial_added" in flags(example) and "gain" not in flags(example)
    arms[D] = old.send(old.event(plan, links, arm=D), room=1) | {
        "vetoes": [witness(D, room=1)]
    }
    assert flags(example) >= {
        "new_wrong",
        "wrong_first_new_tempo",
        "unattributed_change",
    }
    arms[score.PR3] = arms[D]
    assert "wrong_returned" in flags(example)


def fake(plan, links):
    for i in range(len(plan["trials"])):
        for rotation in (0, 3):
            for rev in (False, True):
                for arm in (D, R) if rev else (R, D):
                    row = old.event(plan, links, i, rotation, rev, arm) | dict(
                        vetoes=[]
                    )
                    if arm == D and rotation == 3 and i in (4, 17 * 4):
                        old.send(row, rotation)
                        row["vetoes"].append(witness(D, room=rotation))
                    if arm == D and i == 2 and rev:
                        old.send(row, rotation)
                        row["vetoes"].append(witness(D, room=rotation))
                    yield row


def test_cli_2304_rows_history_and_offline_verification(synthetic, monkeypatch, capsys):
    argv, history, calls = synthetic
    root = history.parent
    old_sha = matrix.run(root, history, argv[-2:])
    monkeypatch.setattr(run, "CACHE", tuple(argv[-2:]))
    monkeypatch.setattr(run, "HISTORY", (history.name, old_sha))
    monkeypatch.setattr(matrix, "_source", lambda: dict(git="4" * 40, runners={}))
    out = root / "rc40pr6t1"
    plan = cache.plan(producer.grid())
    _, links = producer.rows(plan)

    def native(cmd, env):
        assert run.TEST in cmd and matrix.TEST not in cmd and "hardware" not in cmd
        assert cmd[cmd.index("--features") + 1] == "voice-lab"
        assert env["NEXA_TEMPO_ROOT"] == str(root) and env["NEXA_TEMPO_OUT"] == str(out)
        assert env["NEXA_TEMPO_CACHE"] == str(root / run.CACHE[0])
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        calls.append("contrast")
        producer._jsonl(out / run.OBSERVED, fake(plan, links))
        return 0

    monkeypatch.setattr(exp, "invoke", native)
    args = [str(root), str(out)]
    path = history / run.PAIRED
    old_data = path.read_bytes()
    path.write_bytes(b"")
    assert run.main(args) == 2 and not out.exists()
    path.write_bytes(old_data)
    assert run.main(args) == 0
    seal = capsys.readouterr().out.strip()
    assert seal == exp.digest(out / "run.json")
    assert run.main(args) == 2
    verify = [*args, "--verify", seal]
    assert run.main(verify) == 0
    assert len(list(records(out / run.PAIRED))) == 1152
    report = json.loads((out / "run.json").read_bytes())
    assert (
        report["source"]["git"] == "4" * 40 and report["history"]["sha256"] == old_sha
    )
    assert not report["rollout_eligible"] and not report["actions_measured"]
    summary = report["summary"]
    totals = summary["groups"]["overall"]
    assert totals[R]["trials"] == totals[D]["trials"] == 1152
    assert totals["delta"]["gain"] == totals["delta"]["added_control"] == 2
    assert totals["delta"]["attributed_gain"] == 0
    assert totals["delta"]["pr4_removed_wrong"] == 204
    assert summary["orders"][D]["new_clear_change"] == 2
    assert summary["rooms"]["hall"]["added_control"] == 2
    assert set(summary["blockers"]) >= {
        "tie_clear",
        "new_order_change",
        "added_control",
        "unattributed_change",
        "no_explained_recovery",
    }
    assert run.main([*args, "--verify", "a" * 64]) == 2
    paired = out / run.PAIRED
    data = paired.read_bytes()
    paired.write_bytes(data.replace(b'"gain"', b'"loss"', 1))
    assert run.main(verify) == 2
    paired.write_bytes(data)
    observed = out / run.OBSERVED
    observed.write_bytes(observed.read_bytes().split(b"\n", 1)[1])
    assert run.main(verify) == 2
    assert calls == ["native", "contrast"]
