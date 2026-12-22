"""AR380. Synthetic-only, fixed byte protocol between Python and the meter."""

from copy import deepcopy
import hashlib
import os
from types import SimpleNamespace

import pytest

import array_meter_wire as d
from experiment import Invalid


def record(n=19, winner=1, at=15, delivery=None, expected=7):
    raw = b"".join(
        d.FRAME.pack(*([0.25] * 4), *([0.75] * 4), (1 << winner) if i == at else 0)
        for i in range(n)
    )
    return dict(
        signal=raw,
        winner=winner,
        at=at,
        delivery=n if delivery is None else delivery,
        expected=expected,
    )


def runner(body):
    magic, count = d.HEADER.unpack_from(body)
    assert magic == b"AR380v1\n"
    out = bytearray(d.HEADER.pack(b"AR380r1\n", count))
    pos = d.HEADER.size
    for _ in range(count):
        (n,) = d.SIZE.unpack_from(body, pos)
        pos += 4
        row = body[pos : pos + 33 * n]
        pos += 33 * n
        out.extend(d.SIZE.pack(n))
        for i in range(n):
            for role in range(4):
                out.append(7 if i >= 18 and row[(i - 3) * 33 + 32] & (1 << role) else 0)
    assert pos == len(body)
    return bytes(out)


def test_order_does_not_leak_and_short_delivery_suppresses_late_objection(monkeypatch):
    rows = [
        record(),
        record(n=18, expected=0),
        record(n=33, at=29, winner=3, delivery=32, expected=1),
    ]
    old = deepcopy(rows)
    sent = []

    def execute(_, body):
        sent.append(body)
        return runner(body)

    monkeypatch.setattr(d, "_run", execute)
    bits, doc = d.compare(None, rows)
    assert rows == old and bits == [7, 0, 1]
    assert len(sent) == 2 and sent[0] != sent[1]
    for packet, order, label in zip(
        sent, (rows, rows[::-1]), ("forward", "reverse"), strict=True
    ):
        assert packet == b"AR380v1\n\x03\0\0\0" + b"".join(
            d.SIZE.pack(len(x["signal"]) // 33) + x["signal"] for x in order
        )
        assert doc[label] == dict(
            cases=3, frames=70, request=d.sha(packet), response=d.sha(runner(packet))
        )


@pytest.mark.parametrize(
    "kind",
    [
        "role",
        "type",
        "extra",
        "n",
        "float",
        "mask",
        "bits",
        "late",
        "trigger",
        "capacity",
        "empty",
    ],
)
def test_corrupt_late_position_never_reaches_meter(kind, monkeypatch):
    x = record()
    if kind == "role":
        x["winner"] = 4
    if kind == "type":
        x["expected"] = True
    if kind == "extra":
        x["name"] = "not-sent"
    if kind == "n":
        x["signal"] += bytes(1)
    if kind == "mask":
        x["signal"] = x["signal"][:-1] + b"\x10"
    if kind == "float":
        x["signal"] = x["signal"][:-33] + d.FRAME.pack(*([0.1] * 7), float("nan"), 0)
    if kind == "bits":
        x["expected"] = 6
    if kind == "late":
        x["delivery"] = 18
    if kind == "trigger":
        x["winner"] = 2
    if kind == "capacity":
        monkeypatch.setattr(d, "LIMIT", 37)
    if kind == "empty":
        x["signal"] = b""
    with pytest.raises(Invalid):
        d._pass([record(), x], pytest.fail)


@pytest.mark.parametrize(
    "kind", ["magic", "count", "size", "value", "early", "elsewhere", "tail", "cut"]
)
def test_returned_masks_are_legal_only_at_first_crossing_plus_three(kind):
    def run(packet):
        out = bytearray(runner(packet))
        if kind == "magic":
            out[0] = 0
        if kind == "count":
            out[8] = 3
        if kind == "size":
            out[12] = 20
        if kind == "value":
            out[-3] = 5
        if kind == "early":
            out[-7] = 1
        if kind == "elsewhere":
            out[-2] = 1
        if kind == "tail":
            out.append(0)
        if kind == "cut":
            out.pop()
        return bytes(out)

    with pytest.raises(Invalid):
        d._pass([record()], run)


def test_reference_and_reverse_are_independently_required(monkeypatch):
    n = 0

    def mutate(_, body):
        nonlocal n
        n += 1
        raw = runner(body)
        return raw if n == 1 else raw[:-3] + b"\x03\0\0"

    monkeypatch.setattr(d, "_run", mutate)
    with pytest.raises(Invalid, match="ar380_order"):
        d.compare(None, [record()])
    with pytest.raises(Invalid, match="ar380_reference"):
        d.compare(None, [record()])


@pytest.mark.parametrize(
    "kind",
    [
        "valid",
        "stderr",
        "exit",
        "mode",
        "replaced",
        "link",
        "digest",
        "directory",
        "timeout",
    ],
)
def test_descriptor_binds_only_the_local_build(tmp_path, monkeypatch, kind):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "ar380-native"
    folder.mkdir(mode=0o700)
    p = folder / "ar380-1"
    p.write_bytes(b"double")
    p.chmod(0o700)
    monkeypatch.setattr(d, "PIN", hashlib.sha256(p.read_bytes()).hexdigest())
    if kind == "mode":
        p.chmod(0o755)
    if kind == "digest":
        p.write_bytes(b"other")
    if kind == "link":
        p.rename(root / "sibling")
        p.symlink_to(root / "sibling")
    if kind == "directory":
        p.unlink()
        p.mkdir()
    calls = []

    def invoke(argv, **kw):
        (fd,) = kw["pass_fds"]
        assert argv == [f"/proc/self/fd/{fd}"] and kw["input"] == b"packet"
        assert os.path.samestat(os.fstat(fd), p.lstat()) and kw["env"] == {
            "LC_ALL": "C"
        }
        calls.append(1)
        if kind == "timeout":
            raise d.subprocess.TimeoutExpired("double", 1)
        if kind == "replaced":
            p.rename(root / "retired")
            p.write_bytes(b"double")
            p.chmod(0o700)
        return SimpleNamespace(
            returncode=int(kind == "exit"),
            stdout=b"ok",
            stderr=b"!" if kind == "stderr" else b"",
        )

    monkeypatch.setattr(d.subprocess, "run", invoke)
    if kind == "valid":
        assert d._run(root, b"packet") == b"ok"
    else:
        with pytest.raises(Invalid):
            d._run(root, b"packet")
    assert len(calls) == int(kind in {"valid", "stderr", "exit", "replaced", "timeout"})
