"""WN10-D selection and sealed historical rebinding without ML or gRPC imports."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import private_literal_rpc_inputs as data


def inventory():
    return [
        (bank, i, 5120 + 1280 * (i % 84))
        for bank, n in (("ba15", 1152), ("wn4v", 384), ("fj1", 1204))
        for i in range(n)
    ]


def test_original_and_agenda_are_fixed_without_git_or_vote_selection():
    assert sha(encode(data.direct._source())) == data.ORIGINAL
    assert data.exp.digest(data.exp.LAB / "PRIVATE_LITERAL_RPC.md") == data.PLAN
    keys = inventory()
    picked = [keys[i] for i in data.selection(keys)]
    assert len(set(picked)) == len(picked) == 28
    assert Counter(b for b, _, _ in picked) == {"ba15": 13, "wn4v": 9, "fj1": 6}
    reversed_keys = keys[::-1]
    assert picked == [reversed_keys[i] for i in data.selection(reversed_keys)]
    for bench, expected in [("ba15", (0, 4, 6, 7)), ("wn4v", ("off", "room_off"))]:
        ledger = data.ledger._order(bench)
        selected = [ledger[p][2:] for b, p, _ in picked if b == bench]
        for item in expected:
            assert selected.count((item, "request")) == 2
            lengths = [
                n
                for b, p, n in keys
                if b == bench and ledger[p][2:] == (item, "request")
            ]
            got = [
                n
                for b, p, n in picked
                if b == bench and ledger[p][2:] == (item, "request")
            ]
            assert sorted(got) == [min(lengths), max(lengths)]
        assert Counter(tag for _, tag in selected if tag != "request") == Counter(
            data.CONTROL
        )
    fj = sorted((n, p) for b, p, n in keys if b == "fj1")
    assert sorted((n, p) for b, p, n in picked if b == "fj1") == [
        fj[1203 * k // 5] for k in range(6)
    ]


@pytest.mark.parametrize(
    "bad",
    [
        ("ba15", 0, 5120),
        ("wn4v", 384, 5120),
        ("fj1", True, 5120),
        ("unknown", 0, 5120),
        ("ba15", 0, 5119),
        ("fj1", 1, 112001),
    ],
)
def test_reject_duplicate_unknown_short_long_or_unavailable_stratum(bad):
    with pytest.raises(Invalid):
        data.selection([*inventory(), bad])
    with pytest.raises(Invalid):
        data.selection(inventory()[:1500])


def test_two_direct_replicas_reconstructed_even_when_checkout_changes(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    n = 2
    pin = "f" * 64
    clips = [np.full(5120, j / 32768, dtype="<f4") for j in range(n)]
    slots = [("ba15", i, data.data.prior.inputs.key(c), c) for i, c in enumerate(clips)]
    refs = [[1, 2], [0, 0]]
    runtime = dict(python="test")
    origin = data.direct._source()
    identity = dict(
        checkout=data.PRODUCER,
        source=origin,
        resources=runtime,
        pin=pin,
        prior=data.data.SIGNATURE,
    )
    raw = [
        [[b, p, token, len(c)], refs[i], 100 + i]
        for i, (b, p, token, c) in enumerate(slots)
    ]
    monkeypatch.setattr(data.direct, "_source", lambda: deepcopy(origin))
    monkeypatch.setattr(data.data, "SIZE", n)
    monkeypatch.setattr(data.direct, "_worker", lambda: (None, runtime))
    monkeypatch.setattr(data.direct, "_original", lambda _, s, p: refs[s[1]])
    monkeypatch.setattr(data.data, "verified", lambda *args: (slots, [None] * n))
    monkeypatch.setattr(data, "selection", lambda _: range(n))
    monkeypatch.setattr(data.exp, "source", lambda: pytest.fail("no child process"))
    monkeypatch.setattr(data.direct, "_run", lambda *a: pytest.fail("no model"))
    reports = [data.direct._report(identity, slots, refs, raw, i, 500) for i in (1, 2)]

    def write(a, b):
        keys = []
        for name, report in zip(data.direct.FILES, [a, b], strict=True):
            f = root / name
            body = encode(report)
            f.write_bytes(body)
            f.chmod(0o600)
            keys.append(sha(body))
        return keys

    pins = write(*reports)
    samples, source = data.references(root, pin, pins)
    assert samples[0] == data.Sample("ba15", 0, clips[0].tobytes(), (1, 2))
    assert samples[1].expected == (0, 0)
    assert source["checkout"] == data.PRODUCER
    with pytest.raises(Invalid):
        data.references(root, pin, pins[::-1])
    for key, value in (
        ("checkout", "a" * 40),
        ("source", {}),
        ("resources", {}),
        ("pin", "1" * 64),
    ):
        altered = deepcopy(reports)
        altered[1]["identity"][key] = value
        with pytest.raises(Invalid):
            data.references(root, pin, write(*altered))
    altered = deepcopy(reports[1])
    altered["rows"][0][1] = [2, 1]
    with pytest.raises(Invalid):
        data.references(root, pin, write(reports[0], altered))
    altered = data.direct._report(identity, slots, refs, altered["rows"], 2, 500)
    with pytest.raises(Invalid):
        data.references(root, pin, write(reports[0], altered))
