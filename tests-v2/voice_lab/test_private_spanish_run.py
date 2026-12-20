"""RT55-U synthetic receipts and reconstruction. No model weights required."""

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
