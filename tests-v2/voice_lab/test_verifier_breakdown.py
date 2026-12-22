"""WT463. A supplementary view cannot erase a historical failure."""

from copy import deepcopy
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_verifier_wire as rig
import verifier_breakdown as study

matrix = rig.matrix
campaign = rig.campaign
source = rig.source
archive = rig.archive


@pytest.fixture(scope="module")
def scored(source, archive):
    files, _, old = archive
    cache = dict(files)
    cache[study.replay.REPORT] = encode(dict(comparisons=old))
    return cache, study._summarize(source, cache), old


def test_all_arms_bind_the_original_veto_and_ignore_no_clock_failure(scored):
    _, reports, frozen = scored
    assert tuple(reports) == rig.PRIMARY
    for reader in reports:
        study._check(reports[reader], frozen[reader])
        assert reports[reader]["n"] == 8
        for arm in reports[reader]["arms"].values():
            parts = arm["groups"]
            assert (
                parts["time"]["all"]["n"] == 1 and not parts["time"]["all"]["success"]
            )
            assert parts["non_time"]["all"]["n"] == 7
            assert parts["f02"]["all"]["n"] == 2
            assert all(value.keys() == set(study.PARTS) for value in parts.values())
    assert b"fixture" not in encode(reports)


@pytest.mark.parametrize(
    "fault",
    [
        "extra",
        "veto",
        "count",
        "partition",
        "type",
        "text",
        "hold",
        "cross",
        "clock",
        "f02",
        "part",
        "latency",
        "parity",
    ],
)
def test_resealed_changed_panels_never_match_the_original(scored, fault):
    _, reports, frozen = scored
    first = deepcopy(reports["base"])
    n = first["arms"]["nano"]
    cells = n["groups"]["all"]
    p = cells["all"]
    if fault == "extra":
        first["trace"] = "fixture"
    elif fault == "veto":
        n["veto"] = {"fake": 1}
    elif fault == "count":
        cells["agree"]["n"] += 1
    elif fault == "partition":
        cells["disagree"]["witness_exact"] += 1
    elif fault == "type":
        p["success"] = True
    elif fault == "text":
        p["orders"]["forward"]["verifier_max_us"] = "fixture"
    elif fault == "hold":
        p["orders"]["forward"]["event"] = {}
    elif fault == "cross":
        p["cross"]["reply"]["both"] += 1
    elif fault == "clock":
        n["groups"]["time"]["all"]["success"] = 1
    elif fault == "f02":
        n["groups"]["f02"]["all"]["n"] = 0
    elif fault == "part":
        del cells["other"]
    elif fault == "latency":
        p["orders"]["reverse"]["verifier_total_us"] += 1
    elif fault == "parity":
        p["parity"]["different"] += 1
    else:
        pytest.fail()
    with pytest.raises(Invalid):
        study._check(first, frozen["base"])


def test_malformed_batch_cannot_be_replaced(source, scored):
    cache, _, _ = scored
    corrupt = dict(cache)
    old = corrupt[rig.NAMES[0]]
    corrupt[rig.NAMES[0]] = old.replace(b"\n", b"\n\n", 1)
    with pytest.raises(Invalid, match="wt474_lines"):
        study._summarize(source, corrupt)


@pytest.mark.parametrize(
    "fault", ["actions", "time", "empty_latency", "change", "drift"]
)
def test_rotating_complete_cells_cannot_erase_a_population(
    source, scored, monkeypatch, fault
):
    original = study.groups.report

    def rotated(*args):
        result = original(*args)
        p = result["arms"]["nano"]["groups"]
        if fault == "actions":
            p["action"] = deepcopy(p["all"])
        elif fault == "time":
            p["non_time"] = deepcopy(p["all"])
            empty = next(q for q in p["time"].values() if not q["n"])
            p["time"] = dict.fromkeys(study.PARTS, empty)
            assert not p["time"]["all"]["n"]
        elif fault == "empty_latency":
            a = p["f02"]
            dest = next(x for x in study.PARTS[1:] if not a[x]["n"])
            src = next(x for x in study.PARTS[1:] if a[x]["n"])
            a[src]["orders"]["forward"]["verifier_total_us"] -= 1
            a[dest]["orders"]["forward"]["verifier_total_us"] = 1
        elif fault == "drift":
            # Move an order total and the full total together. Their sum and
            # all subset denominators remain right, the original does not.
            a = p["f04"]
            src = next(x for x in study.PARTS[1:] if a[x]["n"])
            for part in [src, "all"]:
                a[part]["orders"]["forward"]["verifier_total_us"] += 1
        else:
            for name in ("all", "non_time"):
                a = p[name]
                src = next(
                    x
                    for x in study.PARTS[1:]
                    if a[x]["n"] > a[x]["cross"]["effect"]["changed_any"]
                )
                for part in [src, "all"]:
                    a[part]["cross"]["effect"]["changed_any"] += 1
        return result

    monkeypatch.setattr(study.groups, "report", rotated)
    reasons = {
        "drift": "wt463_changed",
        "change": "wt474_slice",
        "actions": "wt463_changed",
        "empty_latency": "wt463_counter",
        "time": "wt474_slice",
    }
    with pytest.raises(Invalid, match=reasons[fault]):
        study._summarize(source, scored[0])


def test_parity_cannot_be_resealed_in_a_balanced_partition(scored):
    _, reports, frozen = scored
    first = deepcopy(reports["base"])
    for name in ("all", "non_time"):
        cells = first["arms"]["nano"]["groups"][name]
        part = next(
            k
            for k in study.PARTS[1:]
            if cells[k]["n"] > cells[k]["parity"]["different"]
        )
        for key in ("all", part):
            cells[key]["parity"]["different"] += 1
    with pytest.raises(Invalid, match="wt463_parity"):
        study._check(first, frozen["base"])


def test_substitute_an_entire_valid_opposite_order(source, scored):
    cache = dict(scored[0])
    before = next(
        n for n in rig.NAMES if n.startswith("forward-") and n.endswith("nano.jsonl")
    )
    opposite = before.replace("forward-", "reverse-")
    assert cache[before] != cache[opposite]
    assert len(cache[before].splitlines()) == len(cache[opposite].splitlines())
    cache[before] = cache[opposite]
    with pytest.raises(Invalid):
        study._summarize(source, cache)


def trial(root, monkeypatch, scored, source):
    directory = root / study.replay.OUT
    directory.mkdir(mode=0o700)
    root.chmod(0o700)
    counter = []

    def check(folder, *, verify):
        assert folder == root and verify == study.PIN
        counter.append(verify)
        return verify

    monkeypatch.setattr(study, "_driver", lambda: {"fixture": True})
    monkeypatch.setattr(study.replay, "run", check)
    monkeypatch.setattr(study.replay, "_stored", lambda f, s: scored[0])
    monkeypatch.setattr(study.replay, "_snapshot", lambda r: [])
    monkeypatch.setattr(study.replay, "_load", lambda r: (source, {"secondary": 8}, {}))
    return counter


def test_reopen_verifies_twice_without_acquisition(
    scored, source, monkeypatch, tmp_path
):
    root = tmp_path.resolve()
    checks = trial(root, monkeypatch, scored, source)
    record = study.run(root)
    assert checks == [study.PIN] * 2
    assert record["comparisons"] == scored[1]
    assert record["evidence_for_release"] is False
    assert not record["clock_replaced"] and not record["new_tail_assumed"]


@pytest.mark.parametrize("what", ["root", "input", "driver", "pin"])
def test_changes_at_close_prevent_any_report(
    what, scored, source, monkeypatch, tmp_path, capsys
):
    root = tmp_path.resolve()
    checks = trial(root, monkeypatch, scored, source)

    def repeat(folder, *, verify):
        checks.append(verify)
        if len(checks) == 2:
            if what == "root":
                (folder / study.replay.OUT / "other").write_bytes(b"x")
            elif what == "input":
                monkeypatch.setattr(study.replay, "_snapshot", lambda r: [1])
            elif what == "driver":
                monkeypatch.setattr(study, "_driver", lambda: {"extra": "fixture"})
            elif what == "pin":
                return sha(b"different")
        return verify

    monkeypatch.setattr(study.replay, "run", repeat)
    assert study.main([str(root)]) == 2
    outer = capsys.readouterr()
    assert not outer.out and outer.err == "WT463 verification failed\n"
    assert checks == [study.PIN] * 2


def test_plan_bound_and_no_single_checkout_mode():
    assert (
        study.exp.digest(Path(study.__file__).parent / "VERIFIER_BREAKDOWN.md")
        == study.PLAN
    )
    with pytest.raises(Invalid, match="wt463_paths"):
        study._driver()


def test_cli_requires_two_reopens_before_summary(
    scored, source, monkeypatch, tmp_path, capsys
):
    root = tmp_path.resolve()
    checks = trial(root, monkeypatch, scored, source)
    assert study.main([str(root)]) == 0
    assert checks == [study.PIN] * 2
    outer = capsys.readouterr()
    assert not outer.err
    report = study.stage.record(outer.out.strip().encode(), "wt474_output")
    assert report["comparisons"] == scored[1]
    assert report["original_index"] == study.PIN
    assert report["evidence_for_release"] is False
