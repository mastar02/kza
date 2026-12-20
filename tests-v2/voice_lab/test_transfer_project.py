"""Exercise the FT58 seal with fabricated sources and no executable."""

from copy import deepcopy
from itertools import combinations
import json
from unittest.mock import patch

import pytest

from experiment import Invalid
import transfer_project as p


def _tables():
    names = p.readers.NAMES
    groups = (*names, *("+".join(g) for g in combinations(sorted(names), 2)))

    def arms(item):
        return {
            a: {
                s: {k: deepcopy(item) for k in p.clock.PRESETS}
                for s in ("forward", "reverse")
            }
            for a in groups
        }

    def bucket(n):
        return dict(
            scheduled=n,
            change=dict(n=1),
            qualified=dict(n=3),
            uncredited_change=dict(n=1),
        )

    def row():
        return dict(
            light_change=1,
            exposed_qualified=3,
            light_change_uncredited_or_control=1,
            credited_room=0,
        )

    return dict(
        projection=dict(
            **p.POLICY,
            columns=1,
            timing=2,
            outcomes=3,
            arms=arms(dict(request=row(), control=row())),
        ),
        overlay=dict(
            **p.POLICY,
            timing=2,
            outcomes=3,
            baseline=p.delivery_reads.BASELINE,
            tails=4,
            arms=arms(dict(request=bucket(222), control=bucket(982))),
        ),
        disputes=dict(
            **p.POLICY,
            arms=arms(dict(screened=dict(qualified_uncredited=2, strict_uncredited=2))),
        ),
        window=dict(**p.POLICY, columns=1, timing=2, frames=5),
        veto=dict(**p.POLICY, columns=1, tails=4, frames=5),
        timing=dict(**p.POLICY, columns=1, timing=2),
    )


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    path = tmp_path.resolve()
    path.chmod(0o700)
    binary = path / "tool"
    pins = {n: str(i + 1) * 64 for i, n in enumerate(p.readers.NAMES)}
    monkeypatch.setattr(p, "_source", lambda: {"version": 1})
    monkeypatch.setattr(p, "_read", lambda *_: (1, 2, 3, 4, 5, 6))
    monkeypatch.setattr(p.router, "_target", lambda b, k: (b, k))
    monkeypatch.setattr(p.router, "inspect", lambda *a: {"a": True})
    monkeypatch.setattr(p, "_report", lambda *_: _tables())
    return path, binary, pins


def test_recomputed_index_and_each_aggregate_are_mandatory(fixture):
    root, binary, pins = fixture
    pin = p.run(*fixture)
    out = root / "ft58-projection"
    index = (out / "index.json").read_bytes()
    assert p.sha(index) == pin
    meta = json.loads(index)
    assert meta["readers"] == pins and len(meta["files"]) == 6
    assert (
        meta["independent_validation"] is False
        and meta["physical_actions_measured"] is False
    )
    assert meta["production_authorized_by_report"] is False
    assert p.run(root, binary, dict(reversed(pins.items())), pin) == pin
    with pytest.raises(Invalid):
        p.run(*fixture)
    for name in meta["files"]:
        entry = out / name
        body = entry.read_bytes()
        entry.write_bytes(b"{}")
        with pytest.raises(Invalid):
            p.run(*fixture, pin)
        entry.write_bytes(body)
    assert p.run(*fixture, pin) == pin
    (out / "extra").touch()
    with pytest.raises(Invalid):
        p.run(*fixture, pin)
    assert (out / "index.json").read_bytes() == index


@pytest.mark.parametrize(
    "trouble", ["missing", "unknown", "repeated", "digest", "verify"]
)
def test_invalid_pins_never_route(fixture, trouble):
    root, binary, pins = fixture
    verify = None
    if trouble == "missing":
        del pins["q17"]
    if trouble == "unknown":
        pins["bad"] = pins.pop("q17")
    if trouble == "repeated":
        pins["nano"] = pins["turbo"]
    if trouble == "digest":
        pins["rnnte"] = "7" * 63
    if trouble == "verify":
        verify = True
    with patch.object(p.router, "_target") as f, pytest.raises(Invalid):
        p.run(root, binary, pins, verify)
    f.assert_not_called()
    assert not (root / "ft58-projection").exists()


@pytest.mark.parametrize("what", ["source", "incoming", "program", "mutated"])
def test_moving_inputs_preserve_nothing(fixture, monkeypatch, what):
    if what == "source":
        f = iter((1, 2))
        monkeypatch.setattr(p, "_source", lambda: next(f))
    if what == "incoming":
        f = iter((list(range(6)), list(range(1, 7))))
        monkeypatch.setattr(p, "_read", lambda *_: next(f))
    if what == "program":
        f = iter((1, 2))
        monkeypatch.setattr(p.router, "_target", lambda *_: next(f))
    if what == "mutated":
        monkeypatch.setattr(p, "_read", lambda *_: list(range(6)))

        def mutate(_, batch, __):
            batch[0] = 77
            return _tables()

        monkeypatch.setattr(p, "_report", mutate)
    with pytest.raises(Invalid):
        p.run(*fixture)
    assert not (fixture[0] / "ft58-projection").exists()


@pytest.mark.parametrize(
    "what",
    ["tail", "position", "release", "view", "arms", "value", "conflict", "population"],
)
def test_crossed_data_fail_before_publication(fixture, what):
    a = _tables()
    if what == "tail":
        a["overlay"]["tails"] = 0
    if what == "position":
        a["window"]["timing"] = 0
    if what == "release":
        a["timing"]["production_authorized_by_report"] = True
    if what == "view":
        a["projection"]["columns"] = 9
    if what == "arms":
        a["overlay"]["arms"].pop("nano")
    if what == "value":
        a["overlay"]["arms"]["nano"]["reverse"]["pause"]["control"]["change"]["n"] = 0
    if what == "conflict":
        a["disputes"]["arms"]["nano+turbo"]["forward"]["short"]["screened"][
            "strict_uncredited"
        ] = 0
    if what == "population":
        a["overlay"]["arms"]["q17"]["forward"]["short"]["request"]["scheduled"] = 123
    with patch.object(p, "_report", return_value=a), pytest.raises(Invalid):
        p.run(*fixture)
    assert not (fixture[0] / "ft58-projection").exists()


def test_invalid_report_prints_only_machine_code(fixture, capsys):
    root, _, pins = fixture
    args = [
        str(root),
        "--binary",
        "private path",
        *[a for k, v in pins.items() for a in ("--" + k, v)],
    ]
    with patch.object(p, "_read", side_effect=OSError("do not print this")):
        assert p.main(args) == 2
    out = capsys.readouterr()
    assert not out.out and out.err.strip() == '{"error":"ft58_invalid"}'
