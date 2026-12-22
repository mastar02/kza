"""LP284. Validate replay changes, CPU column identity and sealed reports."""

import json
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import soft_attack as experiment
import soft_capture as capture
import test_ct2_outcome as ct
import test_edge_inventory as native
import test_edge_reads as edge

lp = experiment.lp
study = edge.study


def test_fixed_starts_use_the_second_historical_arm(tmp_path):
    assert (
        experiment.exp.digest(Path(capture.__file__).with_name("SOFT_ATTACK.md"))
        == experiment.PLAN
    )
    for suite, (code, old, new, seal) in capture.identities().items():
        assert old == capture.bank.BANKS[suite][2]
        assert new != old
        assert all(native.lab.digest(s) for s in (new, old, seal))
        assert [p.name for p in capture._paths(tmp_path, code)] == [
            "lp157-b" + code + "u",
            "lp157-b" + code + "x",
            "lp157-c" + code + "x",
        ]


@pytest.mark.parametrize(
    "deltas",
    [
        {},
        {"candidate_vs_current": [False]},
        {"candidate_vs_current": [1]},
        {"candidate_vs_current": [0, 0]},
        {"candidate_vs_current": [0], "historical_drift": [0]},
    ],
)
def test_selection_cannot_skip_a_change_or_take_a_drift(monkeypatch, deltas):
    monkeypatch.setitem(capture.replay.ft97.COUNTS, "ba1", 2)
    args = native._data("ba1")
    native._earlier(args[3][0])
    with pytest.raises(Invalid, match="lp284_population"):
        capture._select(*args[:-1], deltas, {})


def test_unchanged_control_drift_is_not_dropped_from_the_evidence(monkeypatch):
    monkeypatch.setitem(capture.replay.ft97.COUNTS, "ba1", 2)
    args = native._data("ba1")
    native._earlier(args[3][0])
    pcm = {}
    used = capture._select(
        *args[:-1], {"candidate_vs_current": [0], "historical_drift": [1]}, pcm
    )
    assert len(pcm) == 2 and len(used) == 1 and used[0][0] == 0
    assert used[0][1] is args[1][0]


@pytest.mark.parametrize("size", [50, 51, 55])
def test_a_longer_clip_never_borrows_the_other_replay_budget(size, monkeypatch):
    monkeypatch.setitem(capture.replay.ft97.COUNTS, "ba1", 2)
    args = native._data("ba1", size)
    for row in (args[2][0], args[3][0]):
        row["arms"][1]["clips"][0]["end"] = size * native.F
    native._earlier(args[3][0])
    if size == 50:
        assert len(capture._select(*args[:-1], {"candidate_vs_current": [0]}, {})) == 1
    else:
        with pytest.raises(Invalid):
            capture._select(*args[:-1], {"candidate_vs_current": [0]}, {})


@pytest.fixture
def local(study, monkeypatch):
    call, _, _, calls, tapes, receipts, _ = study
    root = call[0]
    outer = lp.bank.inventory(root)
    inner = capture.margin.crop.middle(*outer)

    def source(*args):
        return 1, dict(engine=dict(compute_type=args[-1]))

    monkeypatch.setattr(experiment, "_source", source)
    monkeypatch.setattr(capture, "inventory", lambda r: ((outer, inner), {"ba1": [8]}))
    alt = ct._tapes(inner[1], tapes["forward"]["base"][0]["text"])

    def read(where, pcm, precision, order, arm):
        assert where == root and precision == "float32"
        assert pcm is outer[1] or pcm is inner[1]
        which = "outer" if pcm is outer[1] else "inner"
        calls.append((which, order, arm))
        selected = tapes if which == "outer" else alt
        return dict(rows=selected[order][arm], load_ns=121, rss_kib=91)

    def inspect(where, binary, pin, pcm, observed):
        assert where == root and call[1] == binary and pin == lp.fixture.BINARY
        assert pcm is outer[1] or pcm is inner[1]
        assert observed == (tapes if pcm is outer[1] else alt)
        return receipts.copy()

    monkeypatch.setattr(lp.cpu, "_read", read)
    monkeypatch.setattr(lp.fixture.prior.link, "inspect", inspect)
    inventory = experiment.inventory(*call)
    assert not calls
    return (*call, inventory), calls, alt


def test_full_acquisition_and_verification_with_empty_banks(local, monkeypatch):
    args, calls, _ = local
    digest = experiment.run(*args)
    assert calls == [(k, *s) for k in experiment.NAMES for s in lp.reader.SCHEDULE]

    def forbidden(*args):
        pytest.fail("Verification started inference")

    monkeypatch.setattr(lp.cpu, "_read", forbidden)
    assert digest == experiment.run(*args, verify=digest)
    report = json.loads((args[0] / "lp284-float32" / "summary.json").read_bytes())
    assert report["inventory"]["historical_drift"] == {"ba1": [8]}
    assert report["synthetic_only"] and not report["physical_actions_measured"]
    assert not report["production_authorized_by_report"]
    assert report["contrasts"]["vd54"]["forward"]["base"]["s3"]["panel"] is None
    assert report["contrasts"]["ba1"]["reverse"]["wla2"]["s1"]["panel"]


def test_drift_in_intermediate_column_blocks_only_affected_margins(local):
    args, _, inner = local
    inner["reverse"]["wla1"][0]["avg_logprob"] = -0.5
    digest = experiment.run(*args)
    assert experiment.run(*args, verify=digest) == digest
    report = json.loads((args[0] / "lp284-float32" / "summary.json").read_bytes())
    deltas = report["order_changes"]["wla1"]
    assert not deltas["s0"]["ba1"]["any_changed"]
    assert not deltas["s3"]["ba1"]["any_changed"]
    assert any(
        deltas[k]["ba1"]["any_changed"] and report["reader_veto"]["wla1"][k]
        for k in ("s1", "s2")
    )


@pytest.mark.parametrize("change", ["precision", "occupied", "grid", "source"])
def test_preconditions_before_writing_a_summary(local, change, monkeypatch):
    call, calls, _ = local
    root, router, precision, pin = call
    if change == "precision":
        precision = "float16"
    elif change == "occupied":
        (root / "lp284-float32-inner-reverse-base").mkdir()
    elif change == "grid":
        pin = "0" * 64
    elif change == "source":
        snapshots = iter([1, 2])
        monkeypatch.setattr(
            experiment,
            "_source",
            lambda *a: (next(snapshots), dict(engine=dict(compute_type=precision))),
        )
    with pytest.raises(Invalid):
        experiment.run(root, router, precision, pin)
    assert not (root / "lp284-float32").exists()
    if change != "source":
        assert not calls


@pytest.mark.parametrize(
    "change", ["catalog", "reader", "omitted", "report", "inventory", "claim"]
)
def test_rehashed_reports_cannot_relabel_results(local, change):
    args, calls, _ = local
    experiment.run(*args)
    path = args[0] / "lp284-float32" / "summary.json"
    report = json.loads(path.read_bytes())
    if change == "catalog":
        report["seals"]["outer"] = report["seals"]["inner"]
    elif change == "reader":
        report["seals"]["outer"]["forward-wla1"] = report["seals"]["outer"][
            "forward-base"
        ]
    elif change == "omitted":
        del report["seals"]["inner"]["reverse-wla2"]
    elif change == "report":
        del report["contrasts"]["vd54"]
    elif change == "inventory":
        report["inventory"]["historical_drift"] = {}
    else:
        report["production_authorized_by_report"] = True
    raw = encode(report)
    path.write_bytes(raw)
    calls.clear()
    with pytest.raises(Invalid):
        experiment.run(*args, verify=sha(raw))
    assert not calls


@pytest.mark.parametrize("message", ["secret", "lp284_mode", "lp284_mode: secret"])
def test_cli_reports_only_closed_errors(message, monkeypatch, capsys):
    def failure(*a):
        raise Invalid(message)

    monkeypatch.setattr(experiment, "inventory", failure)
    assert experiment.main(["root", "binary", "float32", "--inventory"]) == 2
    out = capsys.readouterr()
    assert not out.out and out.err == (
        "lp284_mode\n" if message == "lp284_mode" else "lp284_invalid\n"
    )
