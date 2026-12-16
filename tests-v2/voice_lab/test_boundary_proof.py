"""Integrity checks for the EA2 proof. No models, network or home state."""

import json
from copy import deepcopy

import pytest

import boundary_proof as p
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{}",
        b'{"key":1,"key":2}\n',
        b'{"sub":{"k":true,"k":1}}\n',
        b'{"a":true }\n',
        b"[]\n",
        b"{}\n" * 1297,
    ],
)
def test_require_exact_rows(body):
    with pytest.raises(Invalid):
        p.records(body, True)
    assert p.records(b'{"a":1 }\n', False) == [{"a": 1}]


def test_mock_pin_binds_exact_bytes_and_strict_json_types():
    data = encode({"s": 1})
    row = dict(
        input_sha256=list(bytes.fromhex(sha(data))), concurrency=4, suggestion=None
    )
    p.bind_receipts(data, [row], None)
    for changed in (data[:-1], data + b" ", b""):
        with pytest.raises(Invalid):
            p.bind_receipts(changed, [row], None)
    for bad in (
        dict(row, suggestion="turn_on"),
        dict(row, concurrency=1),
        dict(row, concurrency=4.0),
        {k: v for k, v in row.items() if k != "suggestion"},
        dict(row, input_sha256=[float(n) for n in row["input_sha256"]]),
    ):
        with pytest.raises(Invalid):
            p.bind_receipts(data, [bad], None)


def test_receipt_files_include_every_profile_and_producer(tmp_path):
    expected = {"commit": b"a" * 40 + b"\n", "input": b"9" * 64 + b"\n"}
    expected.update({f"a-{s}.jsonl": encode(s) for s in sorted(p.MODES)})
    for name, data in expected.items():
        (tmp_path / name).write_bytes(data)
    raw = b"".join(f"{sha(data)}  {name}\n".encode() for name, data in expected.items())
    (tmp_path / "output.pins").write_bytes(raw)

    def check(arms=("a",), ref="a" * 40):
        return p.receipt_files(tmp_path, arms, sha(raw), ref, "9" * 64)

    assert len(check()) == 3
    with pytest.raises(Invalid):
        check(["a", "b"])
    with pytest.raises(Invalid):
        check(ref="b" * 40)
    (tmp_path / "a-silent.jsonl").write_bytes(b"changed")
    with pytest.raises(Invalid):
        check()


def test_matrix_matches_missing_delivery_and_shared_reads(tmp_path, monkeypatch):
    k = "tune-ea2-0001"
    cases = [dict(id=k)]
    arms = {
        "a": [dict(clip=None)],
        "b": [dict(clip={"pcm": "x"})],
        "c": [dict(clip={"pcm": "x"})],
    }
    row = dict(id=k, clip=0, reads=[{}, {}], cpu_ms=1, latency_ms=2, reread_ms=3)
    groups = {"a": [], "b": [row], "c": [deepcopy(row)]}
    monkeypatch.setattr(p.audit, "read", lambda *args: b"")
    monkeypatch.setattr(p.br, "crop", lambda *args: (dict(start=1, end=4), b""))
    monkeypatch.setattr(p.br.turbo, "_read", lambda *args: None)
    assert p.matrix(tmp_path, cases, arms, groups) == 1
    for more in ({"a": [row]}, {"b": []}, {"c": [dict(row, cpu_ms=4)]}):
        with pytest.raises(Invalid):
            p.matrix(tmp_path, cases, arms, groups | more)


def test_transitions_count_losses_even_with_net_gains():
    cases = [dict(request=i < 3, item=0 if i < 2 else 2) for i in range(4)]
    a = [dict(success=True), {}, {}, {}]
    b = [{}, dict(success=True), dict(success=True), dict(admitted=True)]
    r = p.transitions(cases, a, b)
    assert r["requests"]["success"] == dict(neither=0, gained=2, lost=1, both=0)
    assert r["off_here"]["success"]["gained"] == 1
    assert r["controls"]["admitted"]["gained"] == 1
    assert p.latencies([dict(a=i) for i in range(100)], "a") == dict(
        n=100, p50=49, p95=94, p99=98
    )


def test_replay_allows_only_the_later_git_id():
    old = "9" * 40
    before = dict(
        source=dict(checkout=dict(git=old, dirty=False), files={"x": "a"}),
        result={"orders": 1},
    )
    pin = sha(encode(before))
    after = deepcopy(before)
    after["source"]["checkout"]["git"] = "a" * 40
    p.check_original(after, old, pin)
    assert before != after
    for obj in [
        dict(after, result={"orders": 2}),
        dict(after, source=dict(after["source"], files={"x": "b"})),
    ]:
        with pytest.raises(Invalid, match="ea2_original_audit"):
            p.check_original(obj, old, pin)
    with pytest.raises(Invalid, match="ea2_original_audit"):
        p.check_original(after, old, None)


def test_publish_verify_and_reject_path_or_change(tmp_path, monkeypatch):
    out = tmp_path / "ea2-proof-r1.json"
    args = ["rc38ea2r1", "2" * 64, "a" * 40]
    opts = [str(tmp_path), str(out), "--reads", *args, "--house", *args]
    monkeypatch.setattr(p.exp, "source", lambda: dict(clean=True))
    result = {"synthetic": True}
    monkeypatch.setattr(p, "adjudicate", lambda *a: result)
    assert p.main(opts) == 0
    pin = sha(out.read_bytes())
    assert json.loads(out.read_bytes()) == result
    assert p.main(opts) == 2
    assert p.main([*opts, "--verify", pin]) == 0
    result["changed"] = True
    assert p.main([*opts, "--verify", pin]) == 2
    assert p.main([*opts[:3], "../bad", *opts[4:]]) == 2
    link = out.with_name("ea2-proof-link.json")
    link.symlink_to(out)
    for bad in (link, out.parent.parent / out.name, tmp_path / "ea2-wrong.json"):
        with pytest.raises(Invalid, match="ea2_paths"):
            p.run(tmp_path, args, args, bad, pin)
    assert sha(out.read_bytes()) == pin
