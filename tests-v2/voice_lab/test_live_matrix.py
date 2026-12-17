"""BA14 matrix on invented bytes. Never spawns a process or reaches a real service."""

from contextlib import contextmanager
from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import pytest

from experiment import Invalid
import live_matrix as trial


def test_every_arm_in_each_condition_and_exact_reverse():
    grid = trial.order()
    assert len(grid) == len(set(grid)) == 72
    assert grid[0] == ("forward", "off_off", "silent", "current")
    assert grid[35] == ("forward", "on_on", "turn_off", "veto")
    assert [row[1:] for row in grid[:36]] == [row[1:] for row in grid[36:][::-1]]
    assert set(grid) == set(
        product(
            ("forward", "reverse"),
            ("off_off", "off_on", "on_off", "on_on"),
            ("silent", "turn_on", "turn_off"),
            ("current", "observe", "veto"),
        )
    )
    a, b = trial._files(grid)
    assert len(set(a.values()) | set(b.values())) == 75


def test_only_the_effective_shadow_clock_can_change_in_a_read(monkeypatch):
    checked = []
    monkeypatch.setattr(
        trial.ba, "_read", lambda row, event, clip: checked.append((row, event, clip))
    )
    items = [dict(id="key", clip=0, shadow_ms=22, reads=[{"text": "test-only"}])]
    events = dict(skip=dict(clips=[]), key=dict(clips=[dict(shadow_ms=37)]))
    before = deepcopy((items, events))
    out = trial._column(items, events)
    assert out == [items[0] | dict(shadow_ms=37)]
    assert (items, events) == before
    assert checked == [(out[0], events["key"], events["key"]["clips"][0])]
    for edits in [dict(clip=False), dict(id="skip"), dict(shadow_ms=True)]:
        with pytest.raises(Invalid, match="matrix_slot"):
            trial._column([items[0] | edits], events)
    for empty in ([], items * 2):
        with pytest.raises(Invalid, match="matrix_slots"):
            trial._column(empty, events)


def test_checkout_requires_a_pinned_identity_and_no_modifications(
    monkeypatch, tmp_path
):
    def answer(modified, commit):
        def git(args, **kwargs):
            assert args[0] == "git" and kwargs["cwd"] == tmp_path
            return SimpleNamespace(
                stdout={
                    "--show-toplevel": str(tmp_path).encode() + b"\n",
                    "HEAD": commit.encode() + b"\n",
                    "--untracked-files=all": modified,
                }[args[-1]]
            )

        monkeypatch.setattr(trial.subprocess, "run", git)

    allowed = trial.BRAIN["50"]
    answer(b"", allowed)
    trial._brain(tmp_path, allowed)
    for pin in ("f" * 40, trial.BRAIN["49"]):
        with pytest.raises(Invalid, match="matrix_brain"):
            trial._brain(tmp_path, pin)
    answer(b"?? extra", allowed)
    with pytest.raises(Invalid, match="matrix_brain"):
        trial._brain(tmp_path, allowed)


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    root = tmp_path / "lab"
    root.mkdir(mode=0o700)
    batches = {
        k: ({}, {}, {a: [dict(arm=a)] for a in trial.ARMS}) for k in trial.ba.GRID
    }
    monkeypatch.setattr(trial, "_brain", lambda *args: None)
    monkeypatch.setattr(trial, "_source", lambda: dict(seal="test"))
    monkeypatch.setattr(trial, "columns", lambda r: (batches, ["internal_control"]))
    calls = []

    @contextmanager
    def pending(home, out):
        assert home == root
        folder = root / "staging"
        folder.mkdir(mode=0o700)
        yield folder
        assert not out.exists()
        folder.rename(out)

    monkeypatch.setattr(trial.stage, "pending", pending)

    def run(brain, src, dest, initial, mode):
        row = json.loads(src.read_bytes())
        assert dest.parent == src.parent and not dest.exists()
        calls.append((initial, mode, row["arm"]))
        trial.publish(dest, trial.encode([row["arm"], initial, mode]))

    def check(col, raw, initial, mode):
        assert json.loads(raw) == [json.loads(col)["arm"], initial, mode]
        return [dict(trial=True)]

    def compare(col, a, b, initial, mode):
        assert check(col, a, initial, mode) == check(col, b, initial, mode)
        return dict(n=1, divergent=0)

    def score(*args, **kw):
        assert args[-1] == {arm: [dict(trial=True)] for arm in trial.ARMS}
        return dict(
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            arms={
                arm: dict(requests=dict(first_full_hit=int(arm == "veto")))
                for arm in trial.ARMS
            },
            paired=dict(veto_vs_current=dict(blocked_by=[])),
        )

    monkeypatch.setattr(trial.executor, "trial", run)
    monkeypatch.setattr(trial.repeat, "checked", check)
    monkeypatch.setattr(trial.repeat, "compare", compare)
    monkeypatch.setattr(trial.effects, "summarize", score)
    return root, calls


def test_complete_schedule_uses_fresh_outputs_and_replay_never_dispatches(synthetic):
    root, calls = synthetic
    pin = trial.run(root, "50", "tune", brain=root)
    assert calls == [key[1:] for key in trial.order()]
    folder = root / "ba14-house-50-tune"
    assert len(list(folder.iterdir())) == 76
    report = json.loads((folder / "index.json").read_bytes())
    assert report["brain"] == trial.BRAIN["50"]
    assert report["blockers"] == ["internal_control"]
    assert report["production_authorized_by_report"] is False
    assert report["outcome"]["divergent"] == 0
    assert report["outcome"]["measurements"]["on_off"]["silent"]["reverse"] is None
    assert trial.run(root, "50", "tune", verify=pin) == pin
    with pytest.raises(Invalid, match="matrix_existing"):
        trial.run(root, "50", "tune", brain=root)
    assert len(calls) == 72
    (folder / "reverse-on_on-turn_on-current.jsonl").write_bytes(b"{}\n")
    with pytest.raises(Invalid, match="ac7_seal"):
        trial.run(root, "50", "tune", verify=pin)


@pytest.mark.parametrize("what", ["column", "foreign", "index", "report", "reused"])
def test_replay_requires_the_exact_inventory_and_pins(synthetic, what):
    root, calls = synthetic
    pin = trial.run(root, "49", "holdout", brain=root)
    folder = root / "ba14-house-49-holdout"
    if what == "column":
        (folder / "input-veto.jsonl").write_bytes(b"bad")
    elif what == "foreign":
        (folder / "other").touch()
    elif what == "index":
        pin = "1" * 64
    elif what == "reused":
        (root / "extra").hardlink_to(folder / "input-current.jsonl")
    else:
        path = folder / "index.json"
        edited = trial.encode(json.loads(path.read_bytes()) | dict(blockers=[]))
        path.write_bytes(edited)
        pin = trial.sha(edited)
    with pytest.raises(Invalid):
        trial.run(root, "49", "holdout", verify=pin)
    assert len(calls) == 72


def test_failed_trial_is_never_committed(synthetic, monkeypatch):
    root, calls = synthetic
    original = trial.executor.trial

    def fail(*args):
        if len(calls) == 38:
            raise Invalid("incomplete")
        original(*args)

    monkeypatch.setattr(trial.executor, "trial", fail)
    with pytest.raises(Invalid, match="incomplete"):
        trial.run(root, "49", "guard", brain=root)
    assert len(calls) == 38 and not (root / "ba14-house-49-guard").exists()


def test_only_one_drift_or_one_risk_vetoes_the_experiment(synthetic, monkeypatch):
    root, _ = synthetic
    check = trial.repeat.compare
    score = trial.effects.summarize
    n = 0

    def drift(*args):
        nonlocal n
        n += 1
        return check(*args) | dict(divergent=int(n == 36))

    def risk(*args, **kw):
        result = score(*args, **kw)
        if kw["initial"] == "on_on" and kw["profile"] == "turn_off":
            result["paired"]["veto_vs_current"]["blocked_by"] = ["risk_duplicate"]
        if kw["initial"] == "on_off" and kw["profile"] == "silent":
            result["arms"]["veto"]["requests"]["first_full_hit"] = 0
        return result

    monkeypatch.setattr(trial.repeat, "compare", drift)
    monkeypatch.setattr(trial.effects, "summarize", risk)
    trial.run(root, "50", "tune", brain=root)
    results = json.loads((root / "ba14-house-50-tune/index.json").read_bytes())
    assert results["outcome"]["divergent"] == 1
    assert results["blockers"] == [
        "internal_control",
        "no_primary_gain",
        "repeat_receipt",
        "risk_duplicate",
    ]


def test_invalid_modes_never_launch(synthetic):
    root, calls = synthetic
    for version, split, args in [
        ("50", "tune", {}),
        ("50", "tune", dict(brain=root, verify="a" * 64)),
        ("51", "holdout", dict(brain=root)),
        ("49", "blind", dict(brain=root)),
        ("50", "tune", dict(verify="")),
    ]:
        with pytest.raises(Invalid):
            trial.run(root, version, split, **args)
    assert not calls


def test_cli_uses_only_a_closed_error_code(synthetic, monkeypatch, capsys):
    root, calls = synthetic
    monkeypatch.setattr(trial.resource, "setrlimit", lambda *args: None)

    def fail(*args, **kw):
        raise ValueError("test-fixture")

    monkeypatch.setattr(trial, "run", fail)
    assert trial.main([str(root), "50", "guard", "--verify", "f" * 64]) == 1
    stream = capsys.readouterr()
    assert not stream.out and stream.err == "ba14_matrix_failed\n"
    assert not calls


def test_single_changed_receipt_without_any_arm_total_change_vetoes_the_real_comparison():
    from test_live_effects import _batch

    # All 72 files are invented in memory. Use the real receipt comparator
    # and scorer, including their independent binding to the column hash.
    files = {}
    for initial, mode in product(trial.tr.INITIALS, trial.proof.MODES):
        data = _batch(initial=initial, profile=mode)
        for arm, rows in data["receipts"].items():
            files["forward", initial, mode, arm] = trial._content(rows)
            for row in rows:
                row.update(decision_ms=12, observation_ms=13, max_in_flight=2)
            if (initial, mode, arm) == ("on_on", "turn_off", "observe"):
                rows[0]["reason"] = "synthetic drift"
            files["reverse", initial, mode, arm] = trial._content(rows)
    batch = data["cases"], data["events"], data["reads"]
    result = trial._compare(batch, files)
    assert result["divergent"] == 1
    assert result["blocked_by"] == ["repeat_receipt", "repeat_score"]
    for initial, mode in product(trial.tr.INITIALS, trial.proof.MODES):
        measured = result["measurements"][initial][mode]
        if (initial, mode) == ("on_on", "turn_off"):
            assert measured["forward"]["arms"] == measured["reverse"]["arms"]
            assert result["repeated"][initial][mode]["observe"]["divergent"] == 1
            pair = measured["reverse"]["paired"]["observe_vs_current"]
            assert pair["shared_receipt_drift"] == 1
        else:
            assert measured["reverse"] is None
    assert b"synthetic drift" not in trial.encode(result)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("synthetic_only", 1),
        ("production_authorized_by_report", 0),
        ("independent_validation", 0),
        ("physical_actions_measured", 0),
    ],
)
def test_one_scope_mutation_on_last_reverse_score_prevents_publication(
    synthetic, monkeypatch, flag, value
):
    root, calls = synthetic
    score = trial.effects.summarize
    n = 0

    def altered(*args, **kw):
        nonlocal n
        n += 1
        result = score(*args, **kw)
        if n == 24:
            result[flag] = value
        return result

    monkeypatch.setattr(trial.effects, "summarize", altered)
    with pytest.raises(Invalid, match="^matrix_scope$"):
        trial.run(root, "50", "holdout", brain=root)
    assert len(calls) == 72 and n == 24
    assert not (root / "ba14-house-50-holdout").exists()


@pytest.mark.parametrize(
    "fault,split,expected",
    [
        ("score", "tune", ["repeat_score"]),
        ("loss", "guard", ["lost_first_full_hit"]),
        ("tie", "guard", []),
        ("tie", "holdout", ["no_primary_gain"]),
    ],
)
def test_one_score_change_needs_no_receipt_drift_to_block(
    synthetic, monkeypatch, fault, split, expected
):
    root, _ = synthetic
    score = trial.effects.summarize
    visits = 0

    def changed(*args, **kw):
        nonlocal visits
        result = score(*args, **kw)
        if (kw["initial"], kw["profile"]) == ("on_off", "silent"):
            visits += 1
            if fault == "loss":
                result["paired"]["veto_vs_current"]["blocked_by"] = [
                    "lost_first_full_hit"
                ]
            elif fault == "tie" or visits == 2:
                result["arms"]["veto"]["requests"]["first_full_hit"] = 0
        return result

    monkeypatch.setattr(trial.effects, "summarize", changed)
    trial.run(root, "49", split, brain=root)
    result = json.loads((root / f"ba14-house-49-{split}/index.json").read_bytes())
    assert visits == 2 and result["outcome"]["divergent"] == 0
    assert result["outcome"]["blocked_by"] == expected
    assert result["blockers"] == sorted(["internal_control", *expected])
    reverse = result["outcome"]["measurements"]["on_off"]["silent"]["reverse"]
    assert (reverse is not None) is (fault == "score")
    assert result["production_authorized_by_report"] is False


@pytest.mark.parametrize(
    "fault,reason,count",
    [
        ("collision", "matrix_target", 0),
        ("input", "matrix_changed", 1),
        ("missing", "matrix_files", 72),
        ("seal", "ac7_seal", 72),
        ("source", "matrix_changed", 72),
        ("index", "matrix_write", 72),
    ],
)
def test_one_file_or_checkout_drift_prevents_publishing_the_matrix(
    synthetic, monkeypatch, fault, reason, count
):
    root, calls = synthetic
    write = trial.publish
    execute = trial.executor.trial
    first = "forward-off_off-silent-current.jsonl"

    def publish(path, body):
        write(path, body)
        if fault == "collision" and path.name == "input-current.jsonl":
            write(path.parent / first, b"collision")
        if fault == "index" and path.name == trial.REPORT:
            path.write_bytes(body + b" ")

    def dispatch(brain, src, dest, initial, mode):
        execute(brain, src, dest, initial, mode)
        if fault == "input":
            src.write_bytes(src.read_bytes() + b" ")
        if len(calls) == 72:
            if fault == "missing":
                (dest.parent / first).unlink()
            elif fault == "seal":
                (dest.parent / first).write_bytes(b"changed")

    if fault == "source":
        monkeypatch.setattr(
            trial, "_source", lambda: {"git": "late" if calls else "original"}
        )
    monkeypatch.setattr(trial, "publish", publish)
    monkeypatch.setattr(trial.executor, "trial", dispatch)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        trial.run(root, "49", "guard", brain=root)
    assert len(calls) == count
    assert not (root / "ba14-house-49-guard").exists()
    if fault == "collision":
        assert (root / "staging" / first).read_bytes() == b"collision"


def test_checkout_change_during_offline_verification_is_rejected_without_dispatch(
    synthetic, monkeypatch
):
    root, calls = synthetic
    pin = trial.run(root, "50", "tune", brain=root)
    identities = iter([{"seal": "test"}, {"seal": "changed"}])
    monkeypatch.setattr(trial, "_source", lambda: next(identities))
    with pytest.raises(Invalid, match="^matrix_replay$"):
        trial.run(root, "50", "tune", verify=pin)
    assert len(calls) == 72
