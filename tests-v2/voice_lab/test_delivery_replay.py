"""Offline replay authentication with two fabricated PCM keys and three deliveries."""

from copy import deepcopy
from unittest.mock import patch

import pytest

import delivery_replay as r
from experiment import Invalid
import test_delivery_reads as source

demo = source.demo


# Exact appended lines of journey_pair.NATIVES, oldest first. The keys are
# native build revisions, distinct from the commits registering the pairs.
FJ2 = (
    b'    "8f404b413399de6fb5124f2330940f31fba43bae": "477067ff34b96f09ac7e5f7bb60e25aae6db306170517f50a939ae7909ea11c6",\n',
    b'    "13bec681ae1e19bf023122b3f7160223fdc76ed1": "f66419704da12b00323ae6d3f41de3beac818ce4f0a1cc67ba4cab0e780b9bd9",\n',
)
V58 = (
    b'    "59af7a2c12968b4b7d2fdfb8a8fb9c8954d2773c": "28650b9f4107ebaa3e93a1bbb0682127bf92f80e2f2a3cbbddfeed687e2fc759",\n',
    b'    "a067488047b99eb1ba7bd7180ad2c27fb72e2d82": "4ecfa53f069107e0b304078836b4f9c63b28efb3d432ea6543af7b50d08f2005",\n',
)
V59 = (
    b'    "c2e41544d5430d587d590a08aedc2d4df4e37d18": "f541ab5e4f29aad5d4472ab93fab171707afe21ac947e7ccd77a7bfea711608b",\n',
)
V60 = (
    b'    "d32e6ea456f6402a0a3a295907f4c492d6e8b526": "3292119c3b14014558b395c7af53079cf8e543f185ef17f805a20f7b6f9599dd",\n',
)


def _without(raw, additions):
    before, closing, after = raw.partition(b"}\nBATCHES = ")
    suffix = b"".join(additions)
    assert closing and before.endswith(suffix)
    return before.removesuffix(suffix) + closing + after


def _source_with(current, raw):
    return dict(current, modules=dict(current["modules"], journey_pair=r.sha(raw)))


def _before_wk475(current):
    # Original journey_run.py through 850569f1, including all NATIVES additions.
    return dict(
        current,
        modules=dict(
            current["modules"],
            journey_run="25bc106effe7fcaf2991d03947ac613107c9594d39746b564f7fbb4c145ad6fd",
        ),
    )


@pytest.fixture(scope="module")
def current():
    with patch.object(r.offline.exp, "source", return_value={"git": "1" * 40}):
        return r.offline._source()


def _without_wk475(raw):
    for addition in (
        b'SUBORDINATE_TEST = "journey::live_synthetic_p12"\n',
        b'''    return await _launch(binary, runtime, env, count, test)


async def subordinate(binary, runtime, env, count):
    """WK475 uses r1 rows inside a separately attested acquisition index."""
    return await _launch(binary, runtime, env, count, SUBORDINATE_TEST)


async def _launch(binary, runtime, env, count, test):
    require(type(count) is int and 1 <= count <= 80, "fj_batch")
    require(
        type(test) is str and test in (src.TEST, src.MARGIN_TEST, SUBORDINATE_TEST),
        "fj_binary",
    )
''',
    ):
        assert raw.count(addition) == 1
        raw = raw.replace(addition, b"", 1)

    return raw


def test_removing_only_the_two_wk475_additions_recreates_the_full_v60_inventory(
    current,
):
    raw = (r.offline.exp.LAB / "journey_run.py").read_bytes()
    assert r.sha(raw) == current["modules"]["journey_run"]
    v60 = deepcopy(current)
    v60["modules"]["journey_run"] = r.sha(_without_wk475(raw))
    assert v60 == _before_wk475(current)
    # Both inventories use the sealed reader's Git identity for this digest.
    v60["reader"]["git"] = r.PRODUCER
    assert r._digest(v60) == (
        "0a8a2d8016c3bbc285d66b3178f198c875a15a2746891c05b58c467057c16c97"
    )


def test_reader_source_accepts_only_the_exact_additions_to_the_fj2_registry(current):
    assert current["modules"]["journey_run"] == (
        "acfe452c13a26be3bf432a80ad534a5fb9ac55145094bde2470482341320f772"
    )
    legacy = _before_wk475(current)
    raw = (r.offline.exp.LAB / "journey_pair.py").read_bytes()
    with59 = _without(raw, V60)
    previous = _without(with59, V59)
    earlier = _without(previous, V58)
    producer = _without(earlier, FJ2)
    assert current["modules"]["journey_pair"] == r.sha(raw)
    assert (
        r.sha(raw) == "67126c37b1cd4a2aee0f2121352ffc8c09e86796d3ef8411771769e57c2e0fe3"
    )
    assert (
        r.sha(with59)
        == "b3c9dbd20db6a14a6a4932aa4517d3d981ffeb6ed97a9632cbe541b4b0b09df7"
    )
    assert (
        r.sha(previous)
        == "c93947db3ead56eaa579d394f5c2d53b49e07e6bb94d3338be13a3a14d9bfa78"
    )
    assert (
        r.sha(earlier)
        == "404db45cddc900f6e5235c8e1147635e697a97a9bce8a59b156dbe2b08dbbce4"
    )
    assert (
        r.sha(producer)
        == "5dff6cd870544467e4d503b99bb1f046f6f95d02cbf28d828530cbf79d354ae5"
    )
    assert (
        r._digest(r.offline.SPECS)
        == "3e1997d5745624d320e06dbbe9a227b748f7bebda9521a14eed2a6653d3c7a4d"
    )
    expected = _source_with(legacy, producer)
    expected["reader"] = dict(current["reader"], git=r.PRODUCER)
    assert r._digest(expected) == r.SOURCE
    for inventory in (
        current,
        legacy,
        _source_with(legacy, with59),
        _source_with(legacy, previous),
        _source_with(legacy, earlier),
        expected,
    ):
        original = deepcopy(inventory)
        assert r._producer_source(inventory) == expected
        assert inventory == original
        for module in ("journey_pair", "journey_run", "journey_signal", "unlisted"):
            mutation = deepcopy(inventory)
            mutation["modules"][module] = "0" * 64
            with pytest.raises(Invalid, match="ft59i_source"):
                r._producer_source(mutation)
        mutation = deepcopy(inventory)
        del mutation["reader"]["files"]["factor_reads"]
        with pytest.raises(Invalid, match="ft59i_source"):
            r._producer_source(mutation)


def test_wk475_rejects_every_older_registry_and_the_intermediate_runner(current):
    raw = (r.offline.exp.LAB / "journey_pair.py").read_bytes()
    for additions in (V60, V59, V58, FJ2):
        raw = _without(raw, additions)
        mixed = _source_with(current, raw)
        assert r._producer_source(_before_wk475(mixed)) == r._producer_source(current)
        original = deepcopy(mixed)
        with pytest.raises(Invalid, match="^ft59i_source$"):
            r._producer_source(mixed)
        assert mixed == original
    # bb4be8ba had the full registry but an intermediate launcher.
    intermediate = deepcopy(current)
    intermediate["modules"]["journey_run"] = (
        "a3c9802a062897ae6bc1260c1acaef8e099c1d26daa071cab82767c14eb723c5"
    )
    with pytest.raises(Invalid, match="^ft59i_source$"):
        r._producer_source(intermediate)


def _reject_altered_registry(current, raw, altered, full):
    assert altered != raw
    legacy = _before_wk475(current)
    for inventory in (legacy, current) if full else (legacy,):
        r._producer_source(_source_with(inventory, raw))
        with pytest.raises(Invalid, match="^ft59i_source$"):
            r._producer_source(_source_with(inventory, altered))


@pytest.mark.parametrize("full", [True, False])
@pytest.mark.parametrize("added", [FJ2, V58])
def test_partial_reordered_or_changed_registry_is_rejected(current, added, full):
    raw = (r.offline.exp.LAB / "journey_pair.py").read_bytes()
    if not full:
        raw = _without(_without(raw, V60), V59)
        if added == FJ2:
            raw = _without(raw, V58)
    a, b = added
    wrong_binary = b.replace(b.split(b'"')[3], a.split(b'"')[3])
    for replacement in (a, b, b + a, a + b + a, a + wrong_binary):
        altered = raw.replace(a + b, replacement)
        _reject_altered_registry(current, raw, altered, full)


@pytest.mark.parametrize(
    "change",
    [
        "wrong_build",
        "wrong_executable",
        "duplicated",
        "reordered",
        "missing_predecessor",
    ],
)
@pytest.mark.parametrize(
    "previous,current_entry,full",
    [(V58, V59, False), (V58, V59, True), (V59, V60, True)],
)
def test_last_registry_entry_must_match_the_whole_inventory(
    current, change, previous, current_entry, full
):
    raw = (r.offline.exp.LAB / "journey_pair.py").read_bytes()
    if not full:
        raw = _without(raw, V60)
    (entry,) = current_entry
    prior = previous[-1]
    replacement = {
        "wrong_build": prior
        + entry.replace(entry.split(b'"')[1], prior.split(b'"')[1]),
        "wrong_executable": prior
        + entry.replace(entry.split(b'"')[3], prior.split(b'"')[3]),
        "duplicated": prior + entry + entry,
        "reordered": entry + prior,
        "missing_predecessor": entry,
    }[change]
    altered = raw.replace(prior + entry, replacement)
    _reject_altered_registry(current, raw, altered, full)


@pytest.fixture
def archive(monkeypatch, demo):
    return _archive(monkeypatch, demo, {"reader": {"git": r.PRODUCER}})


def _archive(monkeypatch, demo, version):
    root, data = demo
    cases, pcm, ledger, _ = data
    monkeypatch.setattr(r.offline, "_source", lambda: deepcopy(version))
    monkeypatch.setattr(r, "SOURCE", r._digest(version))
    monkeypatch.setattr(r, "LEDGER", r._digest(ledger))
    raw = dict(zip(pcm, ("", "Nexa"), strict=True))
    monkeypatch.setattr(r.native, "load", lambda *_: raw.copy())
    monkeypatch.setattr(r, "ORIGINAL", r._digest(raw))
    col = {
        k: dict(status="ok" if text else "empty", text=text, tokens=None)
        for k, text in raw.items()
    }
    monkeypatch.setattr(r, "SCORE", r._digest(r.offline._score(cases, ledger, col)))
    result = source.measure(pcm)
    result["passes"][1][0]["read"].update(text="Nexa", status="ok")
    with patch.object(r.vd, "_infer", return_value=result):
        pins = {"rnnte": r.offline.run(root, "rnnte")}
    version["reader"]["git"] = "1" * 40
    return root, pins, data, version


@pytest.mark.parametrize("first", ["v60", "wk475"])
@pytest.mark.parametrize("last", ["v60", "wk475"])
def test_replay_detects_drift_between_equally_authorized_inventories(
    current, monkeypatch, demo, first, last
):
    inventories = {"wk475": current, "v60": _before_wk475(current)}
    sealed = r._producer_source(deepcopy(current))
    assert sealed == r._producer_source(deepcopy(inventories["v60"]))
    root, pins, (cases, _, ledger, baseline), _ = _archive(monkeypatch, demo, sealed)
    # Copy each snapshot independently even when both reads return equal bytes.
    snapshots = [deepcopy(inventories[key]) for key in (first, last)]
    with patch.object(r.offline, "_source", side_effect=snapshots) as read:
        if first == last:
            assert r.load(root, pins)[:3] == (cases, ledger, baseline)
        else:
            with pytest.raises(Invalid, match="^ft59i_version$"):
                r.load(root, pins)
    assert read.call_count == 2
    assert snapshots == [inventories[first], inventories[last]]


def test_exact_same_native_observation_vs_two_orders(archive):
    root, pins, (cases, pcm, ledger, baseline), _ = archive
    with (
        patch.object(r.vd, "_infer") as infer,
        patch.object(r.vd, "_runtime") as runtime,
    ):
        a, b, c, d = r.load(root, pins)
        infer.assert_not_called()
        runtime.assert_not_called()
    assert list(a.items()) == list(cases.items()) and b == ledger and c == baseline
    assert list(d) == ["turbo", "rnnte"]
    assert d["turbo"][0] is d["turbo"][1]
    assert d["rnnte"][0] != d["rnnte"][1]
    assert d["turbo"][0] == d["rnnte"][1]
    assert list(d["rnnte"][1]) == list(pcm)
    assert d["turbo"][0][next(iter(pcm))]["status"] == "empty"


@pytest.mark.parametrize(
    "issue",
    [
        "source",
        "version",
        "ledger",
        "original",
        "score",
        "baseline",
        "empty",
        "unplanned",
        "repeated",
        "pinned",
        "context",
        "passes",
        "aggregate",
        "bad_read",
        "late_read",
        "order",
        "foreign",
    ],
)
def test_resealed_or_drifting_inputs_never_rescue_a_read(archive, issue, monkeypatch):
    root, pins, (cases, pcm, ledger, baseline), version = archive
    folder = root / "ft59r-rnnte"
    if issue == "source":
        version["reader"]["other"] = "unexpected"
    if issue == "version":
        versions = iter([version, {"reader": {"git": r.PRODUCER}}])
        monkeypatch.setattr(r.offline, "_source", lambda: next(versions))
    if issue in ("original", "ledger", "score"):
        monkeypatch.setattr(r, issue.upper(), "b" * 64)
    if issue == "baseline":
        baseline.clear()
    if issue == "empty":
        pins.clear()
    if issue == "unplanned":
        pins["turbo"] = pins.pop("rnnte")
    if issue == "repeated":
        pins["cohere"] = pins["rnnte"]
    if issue == "pinned":
        pins["rnnte"] = "a" * 64
    if issue == "context":
        monkeypatch.setattr(r.offline, "CONTEXT", {"rnnte": "b" * 64})
    if issue == "passes":
        (folder / "passes.json").write_bytes(b"{}")
    if issue == "aggregate":
        (folder / "reverse.json").write_bytes(b"{}")
    if issue == "bad_read":
        monkeypatch.setattr(r.native, "load", lambda *_: dict.fromkeys(pcm, "dummy"))
    if issue == "late_read":
        raw = r.native.load()
        it = iter((raw, dict.fromkeys(pcm, "dummy")))
        monkeypatch.setattr(r.native, "load", lambda *_: next(it))
    if issue == "order":
        raw = r.native.load()
        monkeypatch.setattr(r.native, "load", lambda *_: dict(reversed(raw.items())))
    if issue == "foreign":
        (folder / "new").touch()
    with pytest.raises(Invalid) as exc:
        r.load(root, pins)
    if issue == "version":
        assert str(exc.value) == "ft59i_version"
    assert "dummy" not in str(exc.value)
