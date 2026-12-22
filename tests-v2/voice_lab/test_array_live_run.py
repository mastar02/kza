"""AR429 paired synthetic playback, no audio, model or live service."""

from copy import deepcopy
import pytest

import array_live_run as lab
from experiment import Invalid
from hybrid_run import encode, sha


def _doc():
    files = {a + "/" + k: v for a in lab.ARMS for k, v in lab.clock.OLD.items()}
    for arm in ("live", "redo"):
        files[arm + "/observed.jsonl"] = sha(b"alternate")
    return dict(
        schema="ar429-synthetic-v1", driver=lab.SOURCE, binary=lab.TEST, files=files
    )


@pytest.mark.parametrize(
    "field",
    [
        "driver",
        "binary",
        "schema",
        "extra",
        "plan",
        "trajectory",
        "baseline",
        "repeat",
        "missing",
        "candidate",
        "empty",
        "malformed",
    ],
)
def test_hashes_and_assignment_to_all_arms(field):
    doc = _doc()
    files = doc["files"]
    assert lab._index(encode(doc)) == files
    if field == "missing":
        files.pop("back/observed.jsonl")
    elif field == "malformed":
        files["live/observed.jsonl"] = files["redo/observed.jsonl"] = True
    elif field == "empty":
        doc["files"] = {}
    elif field in ("plan", "trajectory", "baseline", "repeat", "candidate"):
        key = dict(
            plan="base/plan.json",
            trajectory="redo/trajectories.jsonl",
            baseline="base/observed.jsonl",
            repeat="back/observed.jsonl",
            candidate="live/observed.jsonl",
        )[field]
        files[key] = sha(b"change")
    else:
        doc[field] = "a"
    with pytest.raises(Invalid):
        lab._index(encode(doc))


def _synthetic():
    observations = [dict(index=i, observed=dict(publications=[])) for i in range(1392)]
    observations[12]["observed"]["publications"] = [
        dict(
            room="living",
            clipped=False,
            recovered=False,
            receipt=dict(kind=1, rms=0.04, score=0.55, command_tail="quiet"),
        )
    ]
    return observations


def test_separate_records_without_transferring_a_receipt():
    rows = _synthetic()
    plain, meta = lab._strip(rows)
    prior = rows[12]["observed"]["publications"][0]
    assert meta[12] == [prior["receipt"]]
    assert "receipt" not in plain[12]["observed"]["publications"][0]
    assert meta[13] == [] and plain[13] == rows[13]
    assert rows == _synthetic()


@pytest.mark.parametrize(
    "change",
    [
        dict(score=True),
        dict(score=0),
        dict(kind=4),
        dict(rms=-0.0),
        dict(rms=float("inf")),
        dict(command_tail="extra"),
        dict(unsupported=0),
    ],
)
def test_invalid_trial_receipt_cannot_be_erased_before_validation(change):
    rows = _synthetic()
    rows[12]["observed"]["publications"][0]["receipt"].update(change)
    with pytest.raises(Invalid, match="ar369_meta"):
        lab._strip(rows)


def _example():
    trial = dict(sample=1, rotation=0, profile="impact")
    slot = dict(
        events=[
            dict(
                winner=1,
                covered=[True, False, False, False],
                solo=False,
                ambiguous=True,
                recovered=False,
                clipped=False,
                start=38400,
                samples=39680,
            )
        ]
    )
    base = dict(
        signals=[0, 0, 0, 0],
        counts=[dict(detected=1, yielded=int(i != 1)) for i in range(4)],
        events=lab._role_events(slot),
        receipts=[dict(kind=1)],
    )
    return dict(trials=[trial]), base, deepcopy(base)


def test_role_coverage_and_counts_including_empty_selection():
    grid, a, b = _example()
    assert a["events"][0]["full"] is False
    assert lab._pairs(grid, [a], [b])[1] == []
    b["counts"][1]["yielded"] += 1
    b.update(events=[], receipts=[])
    rows, changes = lab._pairs(grid, [a], [b])
    assert (
        rows[0]["request"]
        and rows[0]["before"] == a["events"]
        and rows[0]["after"] == []
    )
    assert changes[0]["after"]["counts"] == [dict(detected=1, yielded=1)] * 4
    assert changes[0]["before"]["receipts"] == a["receipts"]
    assert changes[0]["after"]["receipts"] == []
    a.update(events=[], receipts=[])
    rows, changes = lab._pairs(grid, [a], [b])
    assert rows[0]["before"] == [] and len(changes) == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["counts"][1].update(detected=2),
        lambda r: r["signals"].__setitem__(3, 1),
    ],
)
def test_reject_drift_in_earlier_stages(mutate):
    grid, a, b = _example()
    mutate(b)
    with pytest.raises(Invalid, match="ar429_detection_drift"):
        lab._pairs(grid, [a], [b])


def test_unchanged_ordinal_receipt_is_still_bound_if_another_changes():
    grid, a, b = _example()
    for z in (a, b):
        z["events"].append(dict(z["events"][0], role=2))
        z["receipts"].append(dict(kind=1))
    b["events"][1].update(role=3)
    b["receipts"][0]["score"] = 0.76
    rows, changes = lab._pairs(grid, [a], [b])
    result = lab._diagnostics(changes, dict(veto=["duplicate"], changed=[0]))
    assert result["receipt_drift"] == [0] and result["counter_drift"] == []
    assert result["veto"] == ["duplicate", "receipt_drift"]
    assert "veto" not in result["report"]


def test_unexplained_counters_with_no_selection_are_visible_and_vetoed():
    grid, a, b = _example()
    for z in (a, b):
        z.update(events=[], receipts=[])
    b["counts"][2]["yielded"] = 0
    _, changes = lab._pairs(grid, [a], [b])
    result = lab._diagnostics(changes, dict(veto=[], changed=[]))
    assert result["counter_drift"] == [0] and result["receipt_drift"] == []
    assert result["veto"] == ["counter_drift"]
    with pytest.raises(Invalid, match="ar429_alignment"):
        lab._diagnostics(changes, dict(veto=[], changed=[0]))


def _root(path, monkeypatch):
    root = path.resolve()
    root.chmod(0o700)
    old = {k: sha(k.encode()) for k in lab.lab.ARTIFACTS}
    monkeypatch.setattr(lab.clock, "OLD", old)
    for arm in lab.ARMS:
        d = root / ("ar429-" + arm)
        d.mkdir(mode=0o700)
        for f in lab.lab.ARTIFACTS:
            data = (
                b"alternate"
                if arm in ("live", "redo") and f == "observed.jsonl"
                else f.encode()
            )
            lab.store.publish(d / f, data)
    raw = encode(_doc())
    lab.store.publish(root / lab.INDEX, raw)
    return root, sha(raw)


@pytest.mark.parametrize("pin", [None, True, "0" * 63, "A" * 64, "0" * 64 + "\n"])
def test_wrong_acquisition_type_or_encoding_cannot_open_an_input(
    tmp_path, monkeypatch, pin
):
    root, _ = _root(tmp_path, monkeypatch)
    monkeypatch.setattr(lab, "_source", lambda: {})

    def unexpected(*args):
        pytest.fail("no comparison before pin validation")

    monkeypatch.setattr(lab, "_compare", unexpected)
    with pytest.raises(Invalid, match="^vd54d_pin$"):
        lab.run(root, pin)
    assert not (root / lab.OUT).exists()


@pytest.mark.parametrize(
    "change",
    [
        "receipt",
        "control",
        "replica",
        "inventory",
        "index",
        "version",
        "comparison",
        "pin",
    ],
)
def test_same_checkout_and_identical_inputs_required_to_reopen(
    tmp_path, monkeypatch, change
):
    root, pin = _root(tmp_path, monkeypatch)
    source = dict(driver="test")
    monkeypatch.setattr(lab, "_source", lambda: source.copy())

    def compare(loc, one, two):
        assert loc == root and one["observed.jsonl"] == b"observed.jsonl"
        assert two["observed.jsonl"] == b"alternate"
        return dict(veto=["publication_lost"])

    monkeypatch.setattr(lab, "_compare", compare)
    seal = lab.run(root, pin)
    report = root / lab.OUT / lab.NAME
    assert lab.run(root, pin, verify=seal) == seal
    raw = lab.store.locked(report, seal)
    doc = lab.store.record(raw, "example")
    assert doc["acquisition"] == pin
    assert doc["synthetic_only"] and not doc["production_authorized_by_report"]
    assert not doc["independent_validation"] and not doc["physical_actions_measured"]
    assert doc["veto"] == ["publication_lost"]
    with pytest.raises(Invalid, match="ar429_existing"):
        lab.run(root, pin)
    if change == "receipt":
        report.write_bytes(b"other")
        seal = sha(b"other")
    elif change == "control":
        (root / "ar429-base" / "observed.jsonl").write_bytes(b"alternate")
    elif change == "replica":
        (root / "ar429-redo" / "observed.jsonl").write_bytes(b"changed")
    elif change == "inventory":
        lab.store.publish(root / "ar429-back" / "extra", b"extra")
    elif change == "index":
        (root / lab.INDEX).write_bytes(b"changed")
    elif change == "version":
        source.update(driver="second")
    elif change == "comparison":
        monkeypatch.setattr(lab, "_compare", lambda *_: dict(veto=[]))
    else:
        pin = sha(b"different")
    marked = report.read_bytes()
    with pytest.raises(Invalid):
        lab.run(root, pin, verify=seal)
    assert report.read_bytes() == marked
