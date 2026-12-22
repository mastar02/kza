"""Invented, complete LP206 columns. No services, models or native recordings."""

import json

import pytest

import edge_margin as runner
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_outcome as ct
import test_edge_reads as native

study = native.study
lp = runner.lp


@pytest.fixture
def trial(study, monkeypatch):
    args, _, _, calls, *_ = study
    outer = lp.bank.inventory(args[0])
    inner = runner.crop.middle(*outer)
    monkeypatch.setattr(runner, "GRID", sha(encode(inner[2])))
    tapes = ct._tapes(inner[1], "Voz inventada")

    def read(root, pcm, compute, order, arm):
        assert root == args[0] and compute == "float32"
        assert list(pcm) == list(inner[1]) and set(pcm).isdisjoint(outer[1])
        calls.append((order, arm))
        return dict(load_ns=200, rows=tapes[order][arm], rss_kib=48)

    monkeypatch.setattr(lp.cpu, "_read", read)
    return args, outer, inner, calls, tapes


def test_columns_only_and_replay_without_a_new_read(trial):
    args, outer, inner, calls, tapes = trial
    tapes["forward"]["wla1"][0]["avg_logprob"] = -0.5
    seal = runner.run(*args)
    assert runner.run(*args, verify=seal) == seal
    assert calls == list(lp.reader.SCHEDULE)
    folder = args[0] / "lp206-float32"
    raw = lp.reader.store.locked(folder / "summary.json", seal)
    data = json.loads(raw)
    assert data["experiment"] == "lp206" and b"Voz inventada" not in raw
    assert data["acquisition_only"] and not data["native_output"]
    assert data["synthetic_only"] and not data["production_authorized_by_report"]
    assert data["outer_inventory_sha256"] == sha(encode(outer[2]))
    assert data["added_frames"] == dict(current=1, candidate=2)
    assert data["inventory"] == inner[2]
    assert data["modules"]["EDGE_MARGIN.md"] == runner.PLAN
    assert data["cost"]["stability"]["wla1"]["any_changed"] == 1
    for name, pin in zip(runner.NAMES, runner._pins(raw), strict=True):
        blob = (args[0] / ("lp206-float32-" + name) / "summary.json").read_bytes()
        assert sha(blob) == pin and b"Voz inventada" in blob
    with pytest.raises(Invalid, match="lp206_exists"):
        runner.run(*args)


@pytest.mark.parametrize(
    "fault",
    ("left", "right", "swap", "slot", "drift", "wave", "plan", "hop", "compute"),
)
def test_no_read_on_invalid_inputs_or_silent_changes(trial, monkeypatch, fault):
    args, outer, inner, calls, _ = trial
    if fault == "left":
        monkeypatch.setattr(lp, "GRID", runner.GRID)
    elif fault == "right":
        monkeypatch.setattr(runner, "GRID", lp.GRID)
    elif fault == "plan":
        monkeypatch.setattr(runner, "PLAN", "a" * 64)
    elif fault == "hop":
        monkeypatch.setattr(runner.crop, "FRAME", 960)
    elif fault == "compute":
        args = (*args[:2], "float16")
    elif fault == "wave":
        # Preserve all interval sizes and marks, alter the source only.
        slot = outer[0]["ba1"][0][1]
        other = slot[1].copy()
        other[-1] = 0.125
        other.flags.writeable = False
        outer[0]["ba1"] = tuple(
            (i, (s[0], other, s[2]), t, p) for i, s, t, p in outer[0]["ba1"]
        )
    else:
        groups, pcm, grid = inner
        row = groups["ba1"][0]
        if fault == "slot":
            groups["ba1"] = (
                (row[0], tuple(list(row[1])), *row[2:]),
                *groups["ba1"][1:],
            )
        elif fault == "swap":
            for _, _, _, parts in groups["ba1"]:
                parts["current"], parts["candidate"] = (
                    parts["candidate"],
                    parts["current"],
                )
            pcm = dict(reversed(tuple(pcm.items())))
        else:
            row[3]["current"]["start"] += 1
        if fault != "drift":
            grid = lp.bank.fingerprint(groups, pcm)
            monkeypatch.setattr(runner, "GRID", sha(encode(grid)))
        monkeypatch.setattr(runner.crop, "middle", lambda *a: (groups, pcm, grid))
    with pytest.raises(Invalid):
        runner.run(*args)
    assert not calls


@pytest.mark.parametrize(
    "field", ("seals", "added_frames", "cost", "modules", "native_output")
)
def test_rehashed_summary_is_rebuilt_not_trusted(trial, field):
    args, _, _, calls, _ = trial
    runner.run(*args)
    path = args[0] / "lp206-float32" / "summary.json"
    data = json.loads(path.read_bytes())
    data[field] = {}
    bad = encode(data)
    path.write_bytes(bad)
    with pytest.raises(Invalid):
        runner.run(*args, verify=sha(bad))
    assert calls == list(lp.reader.SCHEDULE)


def test_early_stop_preserves_ordered_precision_bound_prefix(trial, monkeypatch):
    args, _, _, calls, _ = trial
    original = lp.cpu._read

    def pause(*a):
        if len(calls) == 3:
            raise Invalid("pause")
        return original(*a)

    monkeypatch.setattr(lp.cpu, "_read", pause)
    with pytest.raises(Invalid, match="^pause$"):
        runner.run(*args)
    prefix = tuple(
        sha((args[0] / f"lp206-float32-{o}-{a}" / "summary.json").read_bytes())
        for o, a in calls
    )
    monkeypatch.setattr(lp.cpu, "_read", original)
    with pytest.raises(Invalid):
        runner.run(*args, prefix=prefix[::-1])
    with pytest.raises(Invalid):
        runner.run(*args, verify="a" * 64, prefix=prefix)
    with pytest.raises(Invalid):
        runner.run(*args[:2], "int8_float32", prefix=prefix)
    pin = runner.run(*args, prefix=prefix)
    assert runner.run(*args, pin) == pin
    assert calls == list(lp.reader.SCHEDULE)


def test_changed_files_block_publication(trial, monkeypatch):
    args = trial[0]
    source = runner._source

    def changed(*a):
        data = source(*a)
        if trial[3]:
            data[2]["EDGE_MARGIN.md"] = "a" * 64
        return data

    monkeypatch.setattr(runner, "_source", changed)
    with pytest.raises(Invalid, match="lp206_source"):
        runner.run(*args)
    assert not (args[0] / "lp206-float32").exists()


def test_cli_errors_are_fixed(monkeypatch, capsys):
    def fail(*a):
        raise RuntimeError("invented")

    monkeypatch.setattr(runner, "run", fail)
    assert runner.main(["root", "binary", "float32"]) == 2
    assert capsys.readouterr() == ("", "lp206_invalid\n")
