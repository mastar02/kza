"""RT55-U synthetic receipts and reconstruction. No model weights required."""

import sys
from types import SimpleNamespace

import pytest
from experiment import Invalid
from hybrid_run import encode, sha
import private_spanish_run as run
import private_spanish_score as score


def samples():
    return [
        SimpleNamespace(slot=i, request=i < 12) for i in [*range(20), 82, 83, 162, 163]
    ]


def arm():
    return dict(
        status="ok",
        ns=300000000,
        base=True,
        rates=True,
        literal=True,
        pair=None,
        invalid=False,
        prepare=None,
        native=None,
        replay_ms=150,
    )


def call(i, replica):
    other = arm()
    other["pair"] = [2, 0, 1, 2, 2, 0, 1, 4]
    other["native"] = dict(
        offset_ns=50000000,
        ns=125000000,
        warm=True,
        loaded=True,
        returned=True,
        late=False,
    )
    return dict(
        slot=samples()[i].slot,
        order="AB" if (i + replica) % 2 else "BA",
        A=arm(),
        B=other,
        equal=True,
    )


def rows(replica=1):
    items = [call(i, replica) for i in range(24)]
    return items if replica == 1 else items[::-1]


def test_first_pair_and_incomplete_observations_remain_visible():
    items = rows()
    items[0]["B"].update(
        ns=900000000,
        prepare=dict(
            offset_ns=100,
            ns=20000000,
            warm=False,
            loaded=True,
            returned=True,
            late=False,
        ),
    )
    items[1]["B"].update(
        status="deadline",
        base=False,
        rates=False,
        literal=False,
        pair=None,
        native=None,
        replay_ms=None,
    )
    items[1]["equal"] = None
    items[2]["B"].update(literal=False)
    items[2]["equal"] = False
    items[3]["B"]["pair"] = [0] * 8
    result = score.report(samples(), items, 1)
    assert result["overall"]["B"]["prepare_ms"]["n"] == 1
    assert result["after_first_pair"]["B"]["prepare_ms"]["n"] == 0
    assert result["overall"]["delta_ms"] == dict(n=23, p50=0, p95=0, p99=600)
    assert result["overall"]["B"]["delivered"] == 23
    assert result["overall"]["B"]["rpc"]["deadline"] == 1
    assert result["overall"]["B"]["literal"] == 22
    assert result["overall"]["same"] == 22
    assert result["overall"]["changed"] == result["overall"]["unknown"] == 1
    assert result["views"]["requests"]["delivered"] == 11
    assert result["views"]["requests"]["lead160"]["infinitive_off"] == 10
    assert result["views"]["off_literal"]["plain"]["literal_off"] == 4
    assert result["views"]["controls"]["lead160"]["formula"] == 0


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(slot=True),
        lambda r: r.update(slot=2),
        lambda r: r.update(order="BA"),
        lambda r: r.update(equal=1),
        lambda r: r.update(raw="fixture"),
        lambda r: r["A"].update(unknown=0),
        lambda r: r["A"].update(ns=False),
        lambda r: r["B"].update(rates=False),
        lambda r: r["B"].update(invalid=True),
        lambda r: r["B"].update(literal=False),
        lambda r: r["B"].update(status="unknown"),
        lambda r: r["A"].update(status="busy"),
        lambda r: r["B"].update(pair=[0] * 7),
        lambda r: r["B"].update(pair=[0] * 9),
        lambda r: r["B"].update(pair=[False] + [0] * 7),
        lambda r: r["B"].update(pair=[0] * 7 + [4]),
        lambda r: r["B"].update(pair=[2, 1, 1, 2] + [0] * 4),
        lambda r: r["B"].update(pair=[0] * 4 + [1, 0, 1, 1]),
        lambda r: r["B"].update(pair=[2, 0, 0, 1] + [0] * 4),
        lambda r: r["B"].update(pair=[1, 4, 3, -1] + [0] * 4),
        lambda r: r["B"].update(native=None),
        lambda r: r["B"]["native"].update(returned=False),
        lambda r: r["B"]["native"].update(loaded=False),
        lambda r: r["B"]["native"].update(warm=False),
        lambda r: r["B"]["native"].update(late=True),
        lambda r: r["B"]["native"].update(ns=500000000),
        lambda r: r["B"]["native"].update(offset_ns=-1),
        lambda r: r["B"]["native"].update(offset_ns=300000000),
        lambda r: r["B"].update(prepare=r["B"]["native"]),
        lambda r: r["A"].update(native=r["B"]["native"]),
        lambda r: r.update(A=r["B"]),
    ],
)
def test_reject_overclaim_or_extra_fields(change):
    items = rows()
    change(items[0])
    with pytest.raises(Invalid):
        score.report(samples(), items, 1)


def test_contrast_does_not_hide_disagreement_or_missing_pairs():
    a, b = rows(), rows(2)
    a[1]["B"]["pair"] = None
    b[-3]["B"]["pair"] = None
    b[-4]["B"]["pair"] = [0] * 8
    a[4]["B"]["pair"] = b[-5]["B"]["pair"] = None
    x = run._receipt({}, samples(), a, 1)
    y = run._receipt({}, samples(), b, 2)
    assert score.contrast(x, y) == dict(
        both=21, changed=1, only_first=1, only_second=1, absent=1
    )
    with pytest.raises(Invalid):
        score.contrast(y, x)
    with pytest.raises(Invalid):
        score.report(samples(), b, 1)
    with pytest.raises(Invalid):
        score.report(samples(), a, True)
    with pytest.raises(Invalid):
        score.report(samples(), a[1:], 1)
    y["identity"]["variant"] = 1
    with pytest.raises(Invalid):
        score.contrast(x, y)


def test_serialized_recheck_fails_if_edited_even_with_a_new_digest(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    identity = {"fixture": 1}
    value = run._receipt(identity, samples(), rows(), 1)

    def read(obj):
        path = run._path(root, 1)
        data = encode(obj)
        path.write_bytes(data)
        path.chmod(0o600)
        return run.verify(root, identity, samples(), 1, sha(data))

    assert read(value) == value
    with pytest.raises(Invalid):
        read({**value, "replica": True})
    with pytest.raises(Invalid):
        read({**value, "independent_validation": True})
    with pytest.raises(Invalid):
        read({**value, "identity": {}})
    with pytest.raises(Invalid):
        read({**value, "observations": []})
    value["overall"]["same"] -= 1
    with pytest.raises(Invalid):
        read(value)
    with pytest.raises(Invalid):
        run.verify(root, identity, samples(), 1, "0" * 64)
    with pytest.raises(Invalid):
        run.verify(root, identity, samples(), 1, "")
    with pytest.raises(Invalid):
        run._path(root, False)
    with pytest.raises(Invalid):
        run.run(root, [], 1)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    state = SimpleNamespace(
        root=root,
        paths=[root / name for name in ("a1", "b1", "b2", "a2")],
        selected=samples(),
        calls=[],
        checks=[],
        version=sha(b"synthetic worker"),
        variant=0,
        during=None,
    )

    def select(base, paths):
        assert base == root and paths == state.paths
        state.checks.append("bank")
        return state.selected, dict(selection="fixture")

    def context(base):
        assert base == root
        state.checks.append("context")
        return dict(sources_sha256=state.version), ("same assets",)

    async def worker(base, selected, replica):
        assert base == root and selected is state.selected
        state.calls.append(replica)
        result = rows(replica)
        result[0]["A"]["ns"] += state.variant
        if state.variant and replica == 2:
            result[-1]["B"]["pair"] = [0] * 8
        if state.during:
            state.during()
        return result

    monkeypatch.setattr(run, "select", select)
    monkeypatch.setattr(run, "context", context)
    monkeypatch.setitem(
        sys.modules, "private_spanish_uds", SimpleNamespace(worker=worker)
    )
    return state


@pytest.mark.parametrize("series", [None, "ft56b"])
def test_cli_acquire_verify_compare_without_changing_the_bank(
    lab, monkeypatch, capsys, series
):
    monkeypatch.syspath_prepend(run.exp.ROOT / "workers/nexa-ml/src")
    for name, value in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
    }.items():
        monkeypatch.setenv(name, value)
    target = lab.root
    args = [str(lab.root), "--paths", *map(str, lab.paths)]
    if series:
        target = lab.root / "rt55-uds-ft56b"
        target.mkdir(mode=0o700)
        args += ["--series", series]
    pins = []
    for i in (1, 2):
        replica = [*args, "--replica", str(i)]
        assert run.main(replica) == 0
        pin = capsys.readouterr().out.strip()
        pins.append(pin)
        path = target / f"rt55-uds-{i}.json"
        expected = run._receipt(
            dict(sources_sha256=lab.version, inputs=dict(selection="fixture")),
            samples(),
            rows(i),
            i,
        )
        assert run.store.locked(path, pin) == encode(expected)
        assert run.main([*replica, "--verify", pin]) == 0
        assert capsys.readouterr().out.strip() == pin
        assert run.main(replica) == 2
        assert capsys.readouterr().err == "rt55u_failed\n"
        assert path.read_bytes() == encode(expected)
    assert run.main([*args, "--compare", *pins]) == 0
    result = dict(both=24, changed=0, only_first=0, only_second=0, absent=0)
    assert capsys.readouterr().out == encode(result).decode()
    assert lab.calls == [1, 2]


def test_two_series_never_cross_or_touch_original_receipts(lab):
    root, paths = lab.root, lab.paths
    original = [run.run(root, paths, i) for i in (1, 2)]
    pins = {}
    for variant, series in enumerate(("ft56b", "x" * 24), 1):
        (root / f"rt55-uds-{series}").mkdir(mode=0o700)
        lab.variant = variant
        pins[series] = [run.run(root, paths, i, series=series) for i in (1, 2)]
    all_pins = {pin for pair in [original, *pins.values()] for pin in pair}
    assert len(all_pins) == 6
    contrast = dict(both=24, changed=1, only_first=0, only_second=0, absent=0)
    for series, (first, second) in pins.items():
        compared = run.run(root, paths, pins=[first, second], series=series)
        assert compared == encode(contrast).decode().strip()
        assert run.run(root, paths, 1, [first], series=series) == first
        assert run.run(root, paths, 2, [second], series=series) == second
        with pytest.raises(Invalid, match="ac7_seal"):
            run.run(root, paths, 1, original[:1], series=series)
        for other, foreign in pins.items():
            if series != other:
                with pytest.raises(Invalid, match="ac7_seal"):
                    run.run(root, paths, pins=[first, foreign[1]], series=series)
    baseline = run.run(root, paths, pins=original)
    assert baseline == encode(dict(contrast, changed=0)).decode().strip()
    assert lab.calls == [1, 2] * 3


@pytest.mark.parametrize(
    "bad",
    [
        "",
        ".",
        "..",
        "/tmp",
        "../other",
        "a/b",
        "a.b",
        "FT56",
        "ft56b\n",
        "b-2",
        "1",
        "x" * 25,
        "ñ",
        True,
        1,
    ],
)
def test_series_is_a_token_and_never_a_path(lab, bad):
    with pytest.raises(Invalid, match="rt55u_series"):
        run.run(lab.root, lab.paths, 1, series=bad)
    assert not lab.checks and not lab.calls and not list(lab.root.iterdir())


@pytest.mark.parametrize("kind", ["missing", "public", "file", "link"])
def test_preexisting_private_directory_before_bank_or_worker(lab, kind):
    target = lab.root / "rt55-uds-ft56b"
    if kind == "public":
        target.mkdir()
        target.chmod(0o755)
    elif kind == "file":
        target.touch(mode=0o600)
    elif kind == "link":
        target.symlink_to(lab.root, target_is_directory=True)
    for options in (
        dict(replica=1),
        dict(replica=1, pins=["0" * 64]),
        dict(pins=["0" * 64] * 2),
    ):
        with pytest.raises(Invalid):
            run.run(lab.root, lab.paths, series="ft56b", **options)
    assert not lab.checks and not lab.calls
    assert target.exists() is (kind != "missing")


@pytest.mark.parametrize("change", ["source", "directory"])
def test_no_publication_into_drifted_series(lab, change):
    target = lab.root / "rt55-uds-ft56b"
    target.mkdir(mode=0o700)

    def drift():
        if change == "source":
            lab.version = sha(b"changed")
        else:
            target.rename(lab.root / "moved")
            target.mkdir(mode=0o700)

    lab.during = drift
    with pytest.raises(Invalid, match="rt55u_drift|rt55u_directory"):
        run.run(lab.root, lab.paths, 1, series="ft56b")
    assert lab.calls == [1] and not list(lab.root.rglob("*.json"))


def test_pin_alone_cannot_rebind_an_older_runtime(lab):
    pin = run.run(lab.root, lab.paths, 1)
    lab.version = sha(b"another revision")
    with pytest.raises(Invalid, match="rt55u_reconstruct"):
        run.run(lab.root, lab.paths, 1, [pin])
    assert lab.calls == [1] and sha(run._path(lab.root, 1).read_bytes()) == pin


def test_missing_series_receipt_never_falls_back_to_matching_root_pin(lab):
    pins = [run.run(lab.root, lab.paths, i) for i in (1, 2)]
    target = lab.root / "rt55-uds-ft56b"
    target.mkdir(mode=0o700)
    assert run.run(lab.root, lab.paths, 1, series="ft56b") == pins[0]
    with pytest.raises(Invalid):
        run.run(lab.root, lab.paths, 2, pins[1:], series="ft56b")
    with pytest.raises(Invalid):
        run.run(lab.root, lab.paths, pins=pins, series="ft56b")
    assert lab.calls == [1, 2, 1] and not run._path(target, 2).exists()
