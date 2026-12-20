"""SS98-U. Generated signals, native-schema events and fixed digests only."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import separation_measure as lab
import test_separation_cross as fixture

vd86 = fixture.vd86
ba1 = fixture.ba1
A, B, C = ("a" * 64, "b" * 64, "c" * 64)


def _capture(folder, names, contents):
    folder.mkdir(mode=0o700)
    lab.store.publish(folder / "build", lab.native.BUILD)
    pins = []
    for name, raw in zip(names, contents, strict=True):
        lab.store.publish(folder / (name + ".jsonl"), raw)
        pins.append(sha(raw))
    return pins


def _setup(root, monkeypatch, suite, slots, events, views, candidate):
    root.chmod(0o700)
    folder = root / ("ss98-" + suite + "-clean")
    folder.mkdir(mode=0o700)
    for order in lab.adapter.ORDERS:
        (folder / order).mkdir(mode=0o700)
    lab.store.publish(folder / "index.json", b"{}")

    def checked(path, name, arm, anchor, pin):
        assert (path, name, arm, anchor, pin) == (root, suite, "clean", A, B)
        return slots, events, views, dict(counts={"weak": len(candidate)})

    monkeypatch.setattr(lab.adapter, "verified", checked)
    monkeypatch.setattr(lab.adapter, "_stamps", lambda *args: 1)
    if suite == "vd86":
        baseline = lab.cross._keys(events)
        record = encode(
            dict(
                executable_declared_by_launcher=dict(
                    revision=lab.native.REVISION, sha256=lab.native.BINARY
                ),
                result=dict(
                    repeats_match=True,
                    captures=dict(forward=baseline, reverse=baseline),
                ),
            )
        )
        monkeypatch.setattr(lab.adapter, "_proof", lambda *args: (None, A, []))
        monkeypatch.setattr(lab.onset, "_input", lambda *args: (None, None, record, []))
    return _capture(
        root / (folder.name + "-capture"),
        lab.adapter.ORDERS,
        fixture.fixtures._streams(candidate),
    )


@pytest.fixture()
def study(tmp_path, monkeypatch, vd86):
    root = tmp_path.resolve()
    inputs = fixture._trial(vd86)
    pins = _setup(root, monkeypatch, "vd86", *inputs)
    return (root, "vd86", "clean", A, B, pins)


def test_both_orders_on_identity_bind_all_1536_and_no_transcription(study, capsys):
    root, suite, arm, base, pin, streams = study
    argv = [str(root), suite, arm, base, pin, *streams]
    assert lab.main(argv + ["--verify", C]) == 1
    assert capsys.readouterr() == ("", "ss98_measure_failure\n")
    assert lab.main(argv) == 0
    path = root / "ss98-vd86-clean-measure" / lab.onset.SUMMARY
    raw = path.read_bytes()
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    assert str(root).encode() not in raw
    slots, original, views, rows, data = lab.verified(*study, verify=sha(raw))
    assert len(slots) == len(original) == len(views) == len(rows) == 1536
    assert data["identical_wave_positions"] == data["result"]["readable"] == 25
    assert (
        data["result"]["repeats_match"] and not data["result"]["asr_content_measured"]
    )
    assert data["native_control"] == "vd86_verified_both_orders"
    assert lab.main(argv + ["--verify", sha(raw)]) == 0
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    for extra in ([], ["--verify", sha(raw), "--verify", sha(raw)], ["--verify", C]):
        assert lab.main(argv + extra) == 1
        assert capsys.readouterr() == ("", "ss98_measure_failure\n")
    assert path.read_bytes() == raw
    body = encode(dict(json.loads(raw), production_authorized_by_report=True))
    path.write_bytes(body)
    with pytest.raises(Invalid):
        lab.verified(*study, verify=sha(body))


@pytest.mark.parametrize(
    "bad",
    [
        "wrongbuild",
        "buildlink",
        "loglink",
        "missing",
        "added",
        "append",
        "reordered",
        "foreign",
        "path",
        "suite",
        "truncated",
        "upper",
        "invalid",
        "mutate",
        "source",
    ],
)
def test_unsafe_or_stale_input_creates_no_report(study, monkeypatch, bad):
    root, *_, pins = study
    folder = root / "ss98-vd86-clean-capture"
    build = folder / "build"
    log = folder / "forward.jsonl"
    args = list(study)
    if bad == "wrongbuild":
        build.write_bytes(
            lab.native.BUILD.replace(lab.native.BINARY.encode(), A.encode())
        )
    if bad in {"buildlink", "loglink"}:
        p = build if bad == "buildlink" else log
        tmp = root / "elsewhere"
        p.rename(tmp)
        p.symlink_to(tmp)
    if bad == "missing":
        build.unlink()
    if bad == "added":
        (folder / "extra").touch(mode=0o600)
    if bad == "append":
        log.write_bytes(log.read_bytes() + b"!")
    if bad == "reordered":
        pins.reverse()
    if bad == "foreign":
        pins[1] = C
    if bad == "path":
        args[2] = "../clean"
    if bad == "suite":
        args[1] = "vd54"
    if bad == "truncated":
        pins.pop()
    if bad == "upper":
        args[4] = B.upper()
    if bad == "invalid":
        pins[1] = False
    if bad in {"mutate", "source"}:
        old = lab.cross.validated

        def wrapped(*args):
            dest = log if bad == "mutate" else root / "ss98-vd86-clean" / "index.json"
            dest.write_bytes(dest.read_bytes() + b"!")
            return old(*args)

        monkeypatch.setattr(lab.cross, "validated", wrapped)
    with pytest.raises(Invalid):
        lab.evaluate(*args)
    assert not (root / "ss98-vd86-clean-measure").exists()


def test_unfiltered_wave_must_always_have_same_trace(vd86):
    _, original, _, changed = fixture._trial(vd86)
    rows = [changed.get(i) for i in range(len(original))]
    assert lab._identity(original, rows) == 25
    r = next(iter(changed.values()))
    r["trace"][0][0] = 0.012
    with pytest.raises(Invalid):
        lab._identity(original, rows)


@pytest.mark.parametrize("issue", ["build", "one_order", "non_repeat"])
def test_identity_requires_the_sealed_native_both_ways(study, monkeypatch, issue):
    obj = json.loads(lab.onset._input(None, None, None)[2])
    if issue == "build":
        obj["executable_declared_by_launcher"]["sha256"] = C
    elif issue == "one_order":
        obj["result"]["captures"]["reverse"]["asr_input_sha256"] = C
    else:
        obj["result"]["repeats_match"] = False
    monkeypatch.setattr(
        lab.onset, "_input", lambda *args: (None, None, encode(obj), [])
    )
    with pytest.raises(Invalid):
        lab.evaluate(*study)


@pytest.mark.parametrize("first", [True, False])
def test_hole_is_not_an_unpublished_input(first):
    row = dict(sha256=A)
    with pytest.raises(Invalid, match="ss98_alignment"):
        lab._identity([None if first else row], [row if first else None])


def test_control_requires_all_three_fresh_splits(tmp_path, monkeypatch, ba1):
    root = tmp_path.resolve()
    slots, events, views, _, matrix = ba1
    events = deepcopy(events)
    candidates = {
        i: dict(deepcopy(r), id=lab.cross.label(i)) for i, r in enumerate(events)
    }
    monkeypatch.setattr(lab.cross.inputs, "MATRIX", matrix)
    pins = _setup(root, monkeypatch, "ba1", slots, events, views, candidates)
    splits = lab.prefix.SPLITS
    streams = [
        b"".join(
            encode(r)
            for r, (c, _, _) in zip(events, slots, strict=True)
            if c["split"] == s
        )
        for s in splits
    ]
    control = root / "ss98-ba1-reference"
    pins += _capture(control, splits, streams)
    args = (root, "ba1", "clean", A, B)
    with pytest.raises(Invalid):
        lab.evaluate(*args, pins[:2])
    data = lab.verified(*args, pins)[-1]
    assert data["native_control"] == "ft85_verified_against_vd86_build"
    assert data["identical_wave_positions"] == 1204
    assert data["result"]["readable"] == 1204
    events[2] = fixture.idle(slots[2][0])
    with pytest.raises(Invalid):
        lab.evaluate(*args, pins)
    assert not (root / "ss98-ba1-clean-measure").exists()
