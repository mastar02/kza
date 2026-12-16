"""Only synthetic canonical EA2 deliveries can enter the paired report."""

import struct

import pytest

import boundary_audit as audit
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha


def trial(name):
    return [name, "rc38ea2" + name + "1", "c" * 40, "9" * 64]


@pytest.mark.parametrize("mode", ["small", "link", "symlink", "empty", "absent"])
def test_read_rejects_invalid_files(tmp_path, mode):
    p = tmp_path / "data"
    q = tmp_path / "input"
    q.write_bytes(b"abc")
    assert audit.read(q, 3) == b"abc"
    if mode == "link":
        p.hardlink_to(q)
    if mode == "symlink":
        p.symlink_to(q)
    if mode == "small":
        p.write_bytes(b"abcd")
    if mode == "empty":
        p.touch()
    with pytest.raises(Invalid, match="ea2_input"):
        audit.read(p, 3)


def test_lines_seals_encoding_count_and_pin(tmp_path):
    p = tmp_path / "data"
    body = encode(dict(b=2, a=True)) * 1296
    p.write_bytes(body)
    assert audit.lines(p, sha(body)) == [dict(b=2, a=True)] * 1296
    with pytest.raises(Invalid, match="ea2_pin"):
        audit.lines(p, "0" * 64)
    for raw in (body.rstrip(), body.splitlines()[0], body.replace(b"2", b"2 ", 1)):
        p.write_bytes(raw)
        with pytest.raises(Invalid, match="ea2_encoding"):
            audit.lines(p, sha(raw))


@pytest.mark.parametrize(
    ("i", "value"), [(0, "a"), (0, "../b"), (1, "x/../b"), (2, "1" * 39), (3, "x" * 64)]
)
def test_files_rejects_bad_or_duplicate_arm(tmp_path, i, value):
    bad = trial("b")
    bad[i] = value
    with pytest.raises(Invalid, match="ea2_arguments"):
        audit.files(tmp_path, [trial("a"), bad])
    with pytest.raises(Invalid, match="ea2_arms"):
        audit.files(tmp_path, [trial("a")])


def test_readings_bind_commit_and_both_copies(tmp_path):
    body = encode(7) * 1296
    trials, inputs = audit.files(tmp_path, [trial("a"), trial("b")])
    for name in trials:
        trials[name]["sha256"] = sha(body)
        inputs[name].write_bytes(b"c" * 40 + b"\n")
        inputs[name + "-a"].write_bytes(body)
        inputs[name + "-b"].write_bytes(body)
    rows = audit.readings(trials, inputs)
    assert rows == {"a": [7] * 1296, "b": [7] * 1296}
    inputs["b-b"].write_bytes(body + b" ")
    with pytest.raises(Invalid, match="ea2_pin"):
        audit.readings(trials, inputs)
    inputs["b"].write_bytes(b"a" * 40 + b"\n")
    with pytest.raises(Invalid, match="ea2_ref"):
        audit.readings(trials, inputs)


def test_pcm_signed_scale_and_clip():
    body = to_wave(struct.pack("<4h", 3, -32768, 16384, -1))
    case = dict(sha256=sha(body), samples=4)
    clip = dict(start=1, end=3, pcm=sha(struct.pack("<2f", -1, 0.5)))
    audit.check_pcm(body, case, [None, clip])
    with pytest.raises(Invalid, match="ea2_pcm"):
        audit.check_pcm(body, case, [dict(clip, start=0)])
    for other in (body[1:], b"riff" + body[4:]):
        with pytest.raises(Invalid, match="ea2_wav"):
            audit.check_pcm(other, dict(case, sha256=sha(other)), [])


@pytest.mark.parametrize("start,end", [(False, 4), (0, True), (0, 5), (-4, 4), (0, 0)])
def test_pcm_rejects_clamped_slice_even_if_digest_matches(start, end):
    body = to_wave(bytes(8))
    case = dict(sha256=sha(body), samples=4)
    pcm = struct.pack("<4f", 0.0, 0.0, 0.0, 0.0)
    clip = dict(start=start, end=end, pcm=sha(pcm[4 * start : 4 * end]))
    with pytest.raises(Invalid, match="ea2_pcm"):
        audit.check_pcm(body, case, [clip])


def test_boundary_veto_cannot_add_or_release_or_replace():
    def arm(tail, end=3):
        return dict(clip=dict(tail=tail, end=end) if tail else None)

    a = [arm(t) for t in (None, "quiet", "unknown", "continued")]
    b = [arm(t) for t in (None, "continued", "continued", "continued")]
    assert audit.invariant(a, b) == 2
    for changed in (a[1:], [arm("quiet")], [arm("continued", 4)], [arm(None)]):
        with pytest.raises((Invalid, ValueError)):
            audit.invariant([arm("continued")], changed)
    with pytest.raises(Invalid):
        audit.invariant([arm(None)], [arm("continued")])


def test_report_sealed_and_read_only_on_verify(tmp_path, monkeypatch):
    p = tmp_path / "ea2-report.json"
    monkeypatch.setattr(audit, "evaluate", lambda *args: dict(ok=True))
    pin = audit.run(tmp_path, [], p)
    assert audit.run(tmp_path, [], p, pin) == pin
    with pytest.raises(Invalid, match="ea2_exists"):
        audit.run(tmp_path, [], p)
    with pytest.raises(Invalid, match="ea2_output"):
        audit.run(tmp_path, [], p.parent / "bad")
    with pytest.raises(Invalid, match="ea2_report"):
        audit.run(tmp_path, [], p, "0" * 64)
    monkeypatch.setattr(audit, "evaluate", lambda *args: dict(ok=False))
    with pytest.raises(Invalid, match="ea2_drift"):
        audit.run(tmp_path, [], p, pin)
    assert p.read_bytes() == encode(dict(ok=True))
