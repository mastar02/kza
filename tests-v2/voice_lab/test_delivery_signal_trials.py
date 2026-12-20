"""Reproduce each fixed echo63 payload, even when two ASR views agree."""

from copy import deepcopy

import pytest

import delivery_signal_trials as trials
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_signal_effects as scenario

campaign, archive, sealed = scenario.campaign, scenario.archive, scenario.sealed
distinct_waves, recorded, grid = (
    scenario.distinct_waves,
    scenario.recorded,
    scenario.grid,
)


def test_authenticated_input_on_every_native_call(monkeypatch, grid):
    cases, _, baseline, items, passes = grid
    keys = list(passes["forward"])
    passes = deepcopy(passes)
    # A different score, without any lexical change, needs a different key.
    passes["reverse"][keys[0]]["hp100"]["avg_logprob"] = -0.5
    data = (*grid[:4], passes)
    proof = sha(encode(data))
    incoming = []
    official = {}
    fake = {}
    anchors = {}
    for order in passes:
        seq = keys if order == "forward" else keys[::-1]
        anchors[order] = []
        for k in seq:
            c, item = cases[k], items[k]
            p = trials.echo.payload(c, baseline[k], item, "silent")
            _, _, row = scenario.attempts._attempt(
                {0: c}, c["goal"], c["initial"], item["kind"]
            )
            row["command_tail"] = item["command_tail"]
            scenario.attempts._seal(c, p, row)
            official[k] = p
            fake[k] = row
            anchors[order].append(encode(row))
        anchors[order] = b"".join(anchors[order])

    def execute(root, binary, stamp, body):
        assert (root, binary, stamp) == ("root", "local", 23)
        order, view, _ = list(trials._series())[len(incoming)]
        incoming.append((order, view))
        seq = keys if order == "forward" else keys[::-1]
        rows = []
        for k, line in zip(seq, body.splitlines(), strict=True):
            p = trials.stage.record(line, "test")
            actual = p["reads"]
            expected = (
                items[k]["reads"] if view == "original" else [passes[order][k][view]]
            )
            assert encode(actual) == encode(expected)
            assert len(actual) == 1
            assert encode(
                dict(p, key=official[k]["key"], reads=official[k]["reads"])
            ) == encode(official[k])
            result = fake[k].copy()
            scenario.attempts._seal(cases[k], p, result)
            assert encode(p)[:-1] == line
            rows.append(encode(result))
        return b"".join(rows)

    monkeypatch.setattr(trials.echo, "execute", execute)
    args = "root", "local", 23, data, anchors
    output, payloads = trials._trials(*args, None)
    assert len(incoming) == 24 and len(output) == 25 and len(payloads) == 24
    assert incoming == [
        (o, v)
        for o in ("forward", "reverse")
        for v in ("original", *scenario.source.NAMES)
    ]
    assert sha(encode(data)) == proof
    assert payloads["reverse-hp100.jsonl"] != payloads["reverse-native.jsonl"]
    assert output["reverse-hp100.jsonl"] != output["reverse-native.jsonl"]
    table = trials.stage.record(output[trials.TABLE], "table")
    assert table["delivered"] == 312 and table["waves"] == 1204
    assert trials._trials(*args, output) == (output, payloads) and len(incoming) == 24
    corrupted = dict(anchors, forward=anchors["forward"] + b" ")
    with pytest.raises(Invalid, match="ft64c_anchor"):
        trials._trials(*args[:-1], corrupted, output)
    with pytest.raises(Invalid, match="ft63_row"):
        trials._trials(
            *args, output | {"forward-native.jsonl": output["reverse-native.jsonl"]}
        )


def test_files_recheck_every_script_and_replay(monkeypatch):
    args = "root", "bin", "c" * 64, "b" * 64, None
    data = tuple({"k": {"score": 0}} for _ in range(5))
    monkeypatch.setattr(trials.echo, "_target", lambda *_: (dict(git="test"), 20))
    monkeypatch.setattr(trials, "_anchor", lambda _: {"forward": b"fixed"})
    monkeypatch.setattr(trials, "_trials", lambda *_: ({"test": b"abc"}, {}))
    monkeypatch.setattr(trials.signals, "load", lambda *_: data)
    manifest = trials.stage.record(trials._files(*args)[trials.INDEX], "test")
    assert manifest["readings"] == "b" * 64 and manifest["anchor"] == trials.ANCHOR
    assert manifest["outputs"] == {"test": sha(b"abc")}
    for index in range(5):
        second = deepcopy(data)
        second[index]["k"]["score"] = False
        it = iter((data, second))
        monkeypatch.setattr(trials.signals, "load", lambda *_: next(it))
        with pytest.raises(Invalid, match="ft64c_drift"):
            trials._files(*args)
    monkeypatch.setattr(trials.signals, "load", lambda *_: data)
    ref = iter(["A", "B"])
    monkeypatch.setattr(trials, "_anchor", lambda _: next(ref))
    with pytest.raises(Invalid, match="ft64c_drift"):
        trials._files(*args)


def test_raw_and_projected_metrics_cannot_overwrite_each_other(monkeypatch, grid):
    cases, _, baseline, items, passes = grid
    k = next(iter(passes["forward"]))
    row = scenario._trial(cases[k], baseline[k], items[k], items[k]["reads"][0])
    original = trials.effects.tables._projection

    def wrong(*args):
        bits = original(*args)
        return dict(bits, admitted=not bits["admitted"])

    monkeypatch.setattr(trials.effects.tables, "_projection", wrong)
    with pytest.raises(Invalid, match="ft64e_fields"):
        trials.effects._column(
            cases,
            baseline,
            items,
            {k: scenario.fj.oracle(cases[k])},
            passes["forward"],
            "original",
            {k: row},
        )


@pytest.mark.parametrize("flag", ["--verify", "--extra"])
def test_cli_never_leaks_arguments_or_untrusted_failures(monkeypatch, flag, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("secret")

    monkeypatch.setattr(trials, "run", fail)
    args = ["/private", "/private/binary", "b" * 64, "d" * 64, flag, "secret"]
    if flag == "--verify":
        assert trials.main(args) == 1
        assert capsys.readouterr() == ("", "ft64c_failed\n")
    else:
        with pytest.raises(SystemExit) as exc:
            trials.main(args)
        assert exc.value.code == 2
        assert "secret" not in capsys.readouterr().err
