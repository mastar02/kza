"""Closed synthetic fixtures for FT56-M. No real endpoints or WAV files."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import initial_pair as pair
from test_initial_coverage import _inventory


@pytest.fixture(scope="module")
def inv():
    return _inventory([40, 82, 83])


def addressed(inv):
    positions = (2, 40, 82, 83)
    # Leave out position 40's second clip to match the BA15 one-clip contract.
    cases = {}
    a, b = [
        [dict(arm[i], clips=arm[i]["clips"][:1]) for i in positions] for arm in inv.arms
    ]
    for i, r in enumerate(a):
        cases[r["id"]] = dict(
            id=r["id"], sha256=r["sha256"], category="control" if i < 2 else "request"
        )
    return cases, a, tuple(deepcopy(x) for x in (a, b, b, a))


def test_counts_once_and_ignores_only_declared_timings(inv):
    cases, before, rows = addressed(inv)
    rows[3][1]["max_wake_ms"] += 1
    rows[2][1]["clips"][0]["shadow_ms"] += 1
    report = pair._ba_rows(cases, before, rows)
    assert report["changed_slots"] == [1, 2, 3]
    assert report["by_category"] == {
        "control": dict(
            scheduled=2, published=1, changed=1, positions=[1], changed_nonquiet=1
        ),
        "request": dict(
            scheduled=2, published=2, changed=2, positions=[2, 3], changed_nonquiet=1
        ),
    }


@pytest.mark.parametrize(
    "mix",
    (
        "change",
        "alias",
        "reference",
        "replica",
        "order",
        "wave",
        "loss",
        "mirror",
        "hidden",
    ),
)
def test_does_not_treat_any_drift_as_a_new_candidate(inv, mix):
    cases, previous, rows = addressed(inv)
    a, b, br, ar = rows
    if mix == "change":
        for r in (b, br):
            r[1]["clips"][0]["start"] -= 1
    if mix == "reference":
        previous[1] = dict(previous[1], peak=0.98)
    if mix == "alias":
        for r in (b, br):
            r[1]["id"] = "counterfeit"
    if mix == "replica":
        ar[0]["clips"] = a[1]["clips"]
    if mix == "order":
        for r in (b, br):
            r.reverse()
    if mix == "wave":
        next(iter(cases.values()))["sha256"] = "c" * 64
    if mix == "loss":
        for r in (b, br):
            r[1]["clips"] = []
    if mix == "mirror":
        br[1]["clips"][0]["command_tail"] = "unknown"
    if mix == "hidden":
        for r in (b, br):
            r[1]["clips"][0]["rms"] *= 2
    with pytest.raises(Invalid):
        pair._ba_rows(cases, previous, rows)


def design(inv):
    first = dict(repeats_match=True, variants_match=True)
    pins = [sha(s.encode()) for s in pair.VD]
    seal = sha("".join(p + "\n" for p in pins).encode())
    captures = {
        name: dict(sha256=p) for name, p in zip(pair.capture.RUNS, pins, strict=True)
    }
    return first, dict(captures=captures), seal


@pytest.mark.parametrize("fault", (None, "baseline", "streams", "runs", "flag"))
def test_requires_valid_original_then_exact_manifest_order(inv, fault):
    first, proof, seal = design(inv)
    baseline = sha(encode(first))
    old = inv.arms[1] if fault == "baseline" else inv.arms[0]
    if fault == "streams":
        seal = "c" * 64
    if fault == "runs":
        first["repeats_match"] = False
    root = Path("/alpha")
    folder = root / "test"

    def check(path, pin):
        assert path == folder / "builds"
        flag = "-" if fault == "flag" else "NEXA_LAB_FT56_W=1"
        data = (
            f"a {pair.SOURCE} {pair.BINARY} -\nb {pair.SOURCE} {pair.BINARY} {flag}\n"
        )
        if sha(data.encode()) != pin:
            raise Invalid("identity")

    with (
        patch.object(pair, "ORIGINAL", baseline),
        patch.object(pair.stage, "locked", side_effect=check),
        patch.object(
            pair.capture, "acquire", side_effect=[(first, (None, old)), (proof, None)]
        ),
        patch.object(pair.intervals, "inventory", return_value=inv) as inventory,
    ):
        if fault:
            with pytest.raises(Invalid):
                pair.design(root, folder, seal)
            return
        actual = pair.design(root, folder, seal)
        assert actual["results"]["changed_slots"] == [40, 82, 83, 280, 322, 323]
        inventory.assert_called_once_with(
            root,
            *pair.PINS,
            [folder / (s + ".jsonl") for s in pair.VD],
            sha(encode(proof)),
        )


@pytest.mark.parametrize(
    "suite,name,seal",
    [
        ("ba15", "rc56ftwc1", "a" * 64),
        ("vd54", "../rc56ftwc1", "a" * 64),
        ("vd54", "rc56ftwc1", "f" * 65),
        ("ba15", "rc56ftba1", "A" * 64),
    ],
)
def test_reject_alias_or_unpinned_streams_before_read(suite, name, seal, capsys):
    with patch.object(pair.stage, "private") as read:
        assert pair.main(["/fake", suite, name, seal]) == 2
        read.assert_not_called()
    out, err = capsys.readouterr()
    assert not out and err == '{"error":"ft56_pair_invalid"}\n'
