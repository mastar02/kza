"""FT77. No UDS, waveform, model or external transcript in these tests."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

import alternate_run as r
from experiment import Invalid
from hybrid_run import sha, encode


@pytest.fixture
def h(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    binary = root / "fake-router"
    pin = r.CURRENT
    seals = {k: str(i) * 64 for i, k in enumerate(r.inputs.NAMES, 1)}
    monkeypatch.setattr(r.router, "_target", Mock(return_value=("7" * 40, (12,))))
    monkeypatch.setattr(r.exp, "source", Mock(return_value=dict(git="7" * 40)))
    monkeypatch.setattr(
        r.storage.ipa, "checked_models", Mock(return_value=dict(assets="1" * 64))
    )
    data = (
        [({}, "forward", "near", None, dict(status="missing"))],
        {},
        {"0": {}},
        {},
        {},
        {},
        {"finite": "only fixture"},
    )
    monkeypatch.setattr(r.inputs, "load", Mock(side_effect=lambda *_: deepcopy(data)))
    samples = [SimpleNamespace(key="9" * 64, pcm=bytes(32))]
    monkeypatch.setattr(r.evidence, "samples", Mock(return_value=samples))
    monkeypatch.setattr(r.evidence, "tape", Mock(return_value={"0": None}))
    monkeypatch.setattr(
        r.storage.phonetic,
        "pass_once",
        Mock(side_effect=lambda x, y, z: dict(reverse=z)),
    )
    monkeypatch.setattr(
        r.router, "inspect", Mock(return_value={"9" * 64: dict(proposal=False)})
    )
    scope = dict(
        schema="nexa-synthetic-ft77-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        repeats_are_independent=False,
        wake_pulses_measured=False,
    )
    monkeypatch.setattr(r.table, "report", Mock(side_effect=lambda *_: scope.copy()))
    return SimpleNamespace(
        root=root,
        folder=root / r.FOLDER,
        scope=scope,
        data=data,
        args=(root, binary, pin, seals),
        cmd=[str(root), str(binary), pin, *seals.values()],
    )


def test_preflight_run_and_verification_keep_only_evidence(h):
    start = r.run(*h.args, preflight=True)
    assert not h.folder.exists() and not r.storage.phonetic.pass_once.called
    assert not r.router.inspect.called
    with pytest.raises(Invalid, match="ft77_preflight"):
        r.run(*h.args, plan_pin="0" * 64)
    assert not h.folder.exists() and not r.storage.phonetic.pass_once.called
    seal = r.run(*h.args, plan_pin=start)
    before = {p.name: p.read_bytes() for p in h.folder.iterdir()}
    assert before.keys() == {
        "index.json",
        "totals.json",
        "forward.json",
        "reverse.json",
    }
    assert all(b"only fixture" not in b for b in before.values())
    index = r.storage._locked(h.folder / "index.json", seal)
    assert sha(encode(index["plan"])) == start and index["plan"]["inventory"]["n"] == 1
    assert index["plan"]["readers"] == h.args[-1]
    assert r.run(*h.args, verify=seal) == seal
    assert [c.args[2] for c in r.storage.phonetic.pass_once.call_args_list] == [
        False,
        True,
    ]
    assert r.router.inspect.call_count == 4 and r.table.report.call_count == 4
    assert [v.args[2] for v in r.router.inspect.call_args_list] == [
        r.PREVIOUS,
        r.CURRENT,
    ] * 2
    assert index["plan"]["previous_router"] == r.PREVIOUS != r.CURRENT
    assert [v.args[1] for v in r.router.inspect.call_args_list] == [
        r._earlier(h.args[1]),
        h.args[1],
    ] * 2
    assert before == {p.name: p.read_bytes() for p in h.folder.iterdir()}
    with pytest.raises(Invalid, match="ft77_new"):
        r.run(*h.args, plan_pin=start)


@pytest.mark.parametrize(
    "bad", ["blank", "both", "pin", "readers", "missing", "collision"]
)
def test_bad_mode_before_any_reading(h, bad):
    opts = dict(preflight=True)
    if bad == "blank":
        opts.clear()
    elif bad == "both":
        opts["verify"] = "a" * 64
    elif bad == "pin":
        opts = dict(plan_pin="none")
    elif bad == "readers":
        h.args[-1]["x"] = "1" * 64
    elif bad == "missing":
        h.args[-1].popitem()
    else:
        h.args[-1]["rnnte"] = h.args[2]
    with pytest.raises(Invalid, match="ft77_mode"):
        r.run(*h.args, **opts)
    assert not r.inputs.load.called and not r.router.inspect.called


@pytest.mark.parametrize(
    "part", ["clip", "order", "labels", "reading", "binary", "model", "git"]
)
def test_inventory_drift_never_publishes(h, part):
    plan = r.run(*h.args, preflight=True)

    def change(*_):
        if part == "order":
            h.data[2]["1"] = {}
        elif part == "reading":
            h.data[-1]["finite"] = "changed"
        elif part == "labels":
            h.data[0][0][0]["cohort"] = "control"
        elif part == "binary":
            r.router._target.return_value = ("7" * 40, (15,))
        elif part == "model":
            r.storage.ipa.checked_models.return_value = {"assets": "2" * 64}
        elif part == "git":
            r.exp.source.return_value = {"git": "1" * 40}
        else:
            r.evidence.samples.return_value = [
                SimpleNamespace(key="9" * 64, pcm=bytes(24))
            ]
        return h.scope.copy()

    r.table.report.side_effect = change
    with pytest.raises(Invalid, match="ft77_drift|ft77_source"):
        r.run(*h.args, plan_pin=plan)
    assert not h.folder.exists()


@pytest.mark.parametrize(
    "field",
    [
        "physical_actions_measured",
        "independent_validation",
        "production_authorized_by_report",
        "wake_pulses_measured",
        "repeats_are_independent",
        "schema",
        "synthetic_only",
    ],
)
def test_no_promotion_or_restated_evidence(h, field):
    plan = r.run(*h.args, preflight=True)
    h.scope[field] = 1
    with pytest.raises(Invalid, match="ft77_scope"):
        r.run(*h.args, plan_pin=plan)
    assert not h.folder.exists()


@pytest.mark.parametrize(
    "file",
    ["totals.json", "forward.json", "reverse.json", "index.json", "unexpected.json"],
)
def test_tamper_does_not_repeat_inference(h, file):
    seal = r.run(*h.args, plan_pin=r.run(*h.args, preflight=True))
    (h.folder / file).write_bytes(b"{}")
    with pytest.raises(Invalid):
        r.run(*h.args, verify=seal)
    assert r.storage.phonetic.pass_once.call_count == 2


def test_replay_detects_same_counts_with_new_routes(h):
    seal = r.run(*h.args, plan_pin=r.run(*h.args, preflight=True))
    r.router.inspect.return_value = {"9" * 64: dict(proposal=True)}
    with pytest.raises(Invalid, match="ft77_verify"):
        r.run(*h.args, verify=seal)


def test_no_reuse_of_one_executable_for_both_policies(h):
    args = list(h.args)
    args[1] = r._earlier(args[1])
    with pytest.raises(Invalid, match="ft77_binary"):
        r.run(*args, preflight=True)
    args[1] = h.args[1]
    args[2] = r.PREVIOUS
    with pytest.raises(Invalid, match="ft77_binary"):
        r.run(*args, preflight=True)
    assert not r.router.inspect.called


def test_no_loss_of_a_route_in_the_second_pass(h):
    r.router.inspect.side_effect = [{"9" * 64: {}}, {}]
    with pytest.raises(Invalid, match="ft77_routes"):
        r.run(*h.args, plan_pin=r.run(*h.args, preflight=True))
    assert not h.folder.exists()


def test_no_exception_or_text_in_output(h, capsys):
    assert r.main([*h.cmd, "--preflight"]) == 0
    plan = capsys.readouterr().out.strip()
    assert r.main([*h.cmd, "--plan", plan]) == 0
    seal = capsys.readouterr().out.strip()
    assert r.main([*h.cmd, "--verify", seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    for error in (
        Invalid("only fixture"),
        OSError("only fixture"),
        RuntimeError("only fixture"),
    ):
        r.inputs.load.side_effect = error
        assert r.main([*h.cmd, "--preflight"]) == 1
        out, err = capsys.readouterr()
        assert out == "" and err in ("ft77_invalid\n", "ft77_failed\n")
