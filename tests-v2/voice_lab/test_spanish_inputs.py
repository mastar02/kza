"""Synthetic WAVs and sealed SI1 fixtures only. No speech engine or services."""

import hashlib
import json
import os
import struct
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import experiment as exp
import pytest
import spanish_inputs as sc
import test_solo_island_inputs as fake
from corpus import FRAME as F
from test_solo_island_score import empty, segment


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(rows):
    return sha(
        b"".join(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
            for row in rows
        )
    )


def fixture(root, monkeypatch, split="tune", voiced_second=False):
    fake.setup(root, monkeypatch, split, voiced_second=voiced_second)
    manifest = root / split / "manifest.jsonl"
    cases = {c["id"]: c for c in map(json.loads, manifest.read_text().splitlines())}

    # Only the two-wave substitute for the full known grid is injected.
    # SI1 validates its real file inventory, VAD and both capture records.
    def mini_grid(rows):
        assert rows == cases
        return split

    monkeypatch.setattr(sc.score, "_manifest", mini_grid)
    layout, sequence = [], []
    for i, (key, case) in enumerate(cases.items()):
        bounds, clips = [], []
        if i == 0 or voiced_second:
            bounds = [dict(start=6 * F, end=20 * F)]
            pcm = b"".join(
                struct.pack("<h", 1024 + 512 * i if 12 <= j < 16 else j + 8) * F
                for j in range(6, 20)
            )
            clips = [bounds[0] | dict(pcm_s16le_sha256=sha(pcm))]
        layout.append(dict(id=key, sha256=case["sha256"], clips=bounds))
        sequence.append(dict(id=key, clips=clips))
    monkeypatch.setitem(sc.SEGMENTS, split, digest(layout))
    return cases, sequence


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
@pytest.mark.parametrize("voiced_second", [False, True])
def test_same_si1_grid_empty_wave_and_voice_without_wake(
    tmp_path, monkeypatch, split, voiced_second
):
    root = tmp_path.resolve()
    expected, sequence = fixture(root, monkeypatch, split, voiced_second)
    files = {
        p.relative_to(root).as_posix(): sha(p.read_bytes())
        for p in root.rglob("*")
        if p.is_file()
    }
    assert len(files) == 14
    cases, cuts, pins = sc.load(root, split)
    assert list(cuts) == list(cases) == list(expected) and cases == expected
    assert pins == dict(
        files=files,
        segments_sha256=sc.SEGMENTS[split],
        sequence_sha256=digest(sequence),
    )
    assert json.loads(json.dumps(pins)) == pins
    assert sc.load(root, split) == (cases, cuts, pins)
    for i, (key, group) in enumerate(cuts.items()):
        assert type(group) is tuple
        if i and not voiced_second:
            assert group == ()
            continue
        (cut,) = group
        assert (cut.start, cut.end) == (6 * F, 20 * F)
        assert type(cut.pcm) is bytes and len(cut.pcm) == 2 * (cut.end - cut.start)
        assert sha(cut.pcm) == sequence[i]["clips"][0]["pcm_s16le_sha256"]
        assert "pcm" not in repr(cut)
        with pytest.raises(FrozenInstanceError):
            cut.end += 1


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_full_synthetic_grid_and_mixed_wake_evidence(monkeypatch, split):
    cases, _, choices, _ = empty(split)
    a, b, c, d = list(cases)[:4]
    choices[a] = segment(((12, 16), (37, 45)), (37,))
    choices[b] = segment(((2, 9),), ())
    choices[c] = segment(((12, 37),), (30,))
    choices[d] = segment(((20, 27),), (18,))
    assert [x.reason for group in choices.values() for x in group] == [
        "absent",
        "initial",
        "prefix_short",
        "late",
        "prefix_collision",
    ]
    spans = {a: [(6, 20), (31, 49)], b: [(0, 13)], c: [(6, 41)], d: [(14, 31)]}
    expected = [
        dict(
            id=k,
            sha256=v["sha256"],
            clips=[dict(start=lo * F, end=hi * F) for lo, hi in spans.get(k, [])],
        )
        for k, v in cases.items()
    ]
    monkeypatch.setitem(sc.SEGMENTS, split, digest(expected))
    views, pin = sc._layout(cases, choices, split)
    assert list(views) == expected and pin == digest(expected)
    # A plausible later boundary still belongs to a different experiment.
    choices[a] = segment(((12, 17), (37, 45)), (37,))
    with pytest.raises(exp.Invalid, match="sc1_segments"):
        sc._layout(cases, choices, split)


def test_no_si1_transcription_or_native_hypothesis_selects_a_cut(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    cases, _ = fixture(root, monkeypatch, voiced_second=True)
    original = sc.inputs.load

    def acoustic_only(*args):
        bank, _, decisions = original(*args)
        return bank, None, decisions

    monkeypatch.setattr(sc.inputs, "load", acoustic_only)

    def forbidden(*_args, **_kwargs):
        pytest.fail("access to decoder")

    for name in ("verified_reads", "invoke", "inventory"):
        monkeypatch.setattr(sc.si, name, forbidden)
    prior = sc.load(root, "tune")
    assert prior[0] == cases and all(prior[1].values())
    # Unrelated artifacts next to the banks are not part of the inventory.
    (root / "reads.jsonl").write_bytes(b"not valid json")
    (root / "segments.jsonl").write_bytes(b"not valid json")
    assert sc.load(root, "tune") == prior


@pytest.mark.parametrize(
    "attack",
    [
        "overlap",
        "start",
        "end",
        "type",
        "evidence",
        "missing",
        "extra",
        "order",
        "case",
        "unknown",
        "sample",
    ],
)
def test_wrong_cut_or_wave_cannot_reach_extraction(monkeypatch, attack):
    cases, _, decisions, _ = empty()
    key = next(iter(cases))
    (item,) = segment()
    decisions[key] = [item]
    allowed = tuple(sc.si.segments(cases, decisions))
    monkeypatch.setitem(sc.SEGMENTS, "tune", digest(allowed))
    assert sc._layout(cases, decisions, "tune")[0] == allowed
    if attack == "overlap":
        decisions[key].append(item)
    elif attack == "start":
        decisions[key] = [
            replace(item, cut=replace(item.cut, start=item.cut.start + 1))
        ]
    elif attack == "end":
        decisions[key] = [replace(item, cut=replace(item.cut, end=item.cut.end + 1))]
    elif attack == "type":
        decisions[key] = [
            replace(item, cut=replace(item.cut, onset=float(item.cut.onset)))
        ]
    elif attack == "evidence":
        decisions[key] = [replace(item, evidence=None)]
    elif attack == "missing":
        decisions.popitem()
    elif attack == "extra":
        decisions["unregistered"] = []
    elif attack == "order":
        decisions = dict(reversed(decisions.items()))
    elif attack == "case":
        cases = dict(reversed(cases.items()))
    elif attack == "unknown":
        decisions[key] = [replace(item, reason="new")]
    elif attack == "sample":
        cases[key]["samples"] += 1
    with pytest.raises(exp.Invalid):
        sc._layout(cases, decisions, "tune")


def test_sequence_is_sensitive_to_order_empty_groups_bounds_and_pcm():
    a = sc.Cut(0, F, b"\0\0" * F)
    b = sc.Cut(F, 2 * F, b"\1\0" * F)
    expected = sc._sequence({"a": (a, b), "b": ()})
    for different in (
        {"a": (a, b)},
        {"a": (a,), "b": ()},
        {"a": (a, b), "c": ()},
        {"a": (b, a), "b": ()},
        {"b": (), "a": (a, b)},
        {"a": (a, replace(b, start=2 * F, end=3 * F)), "b": ()},
        {"a": (a, replace(b, pcm=b"\2" + b.pcm[1:])), "b": ()},
        {"a": (a, b, b), "b": ()},
    ):
        assert sc._sequence(different) != expected


def synthetic_wav(directory):
    import wave

    path = directory / "fixed.wav"
    payload = (
        struct.pack("<hhhh", -32768, -1, 0, 32767) * (F // 4)
        + b"\xff\x7f" * F
        + b"\x00\x80" * F
    )
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(payload)
    return path, payload


def test_multicut_pcm_is_bit_exact_and_never_bridges_the_gap(tmp_path):
    bank = tmp_path.resolve()
    path, pcm = synthetic_wav(bank)
    pin = exp.digest(path)
    cases = {"fixed": dict(id="fixed", sha256=pin, samples=3 * F)}
    views = [
        dict(
            id="fixed",
            sha256=pin,
            clips=[dict(start=0, end=F), dict(start=2 * F, end=3 * F)],
        )
    ]
    cuts = sc._extract(bank, cases, views, {path: pin}, sc.inputs._stamps([path]))
    a, b = cuts["fixed"]
    assert a.pcm == pcm[: 2 * F] and b.pcm == pcm[4 * F :]
    assert struct.unpack_from("<hhhh", a.pcm) == (-32768, -1, 0, 32767)
    for start, end in [
        (1, F),
        (0, F + 1),
        (F, F),
        (F, 0),
        (0, 4 * F),
        (-F, 0),
        (False, F),
    ]:
        with pytest.raises(exp.Invalid, match="sc1_sample_bounds"):
            sc._slice(memoryview(pcm), dict(start=start, end=end))


@pytest.mark.parametrize(
    "change", [0, 4, 8, 12, 16, 20, 22, 24, 28, 32, 34, 36, 40, "long", "short"]
)
def test_reject_noncanonical_headers_even_with_paired_bytes(tmp_path, change):
    bank = tmp_path.resolve()
    path, _ = synthetic_wav(bank)
    raw = bytearray(path.read_bytes())
    if change == "long":
        raw.extend(b"\0")
    elif change == "short":
        raw.pop()
    else:
        raw[change] ^= 1
    path.write_bytes(raw)
    fd = os.open(bank, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(exp.Invalid, match="sc1_(length|wave_format)"):
            sc._pcm(fd, path.name, 3 * F, sha(raw), sc.inputs._stamps([path])[path])
    finally:
        os.close(fd)


@pytest.mark.parametrize("change", ["short", "altered", "during"])
def test_verify_the_very_bytes_read_and_close_descriptor(tmp_path, monkeypatch, change):
    bank = tmp_path.resolve()
    path, _ = synthetic_wav(bank)
    real_read = os.read
    handles = []

    def changed(fd, n):
        handles.append(fd)
        data = real_read(fd, n)
        if change == "short":
            return data[:-1]
        if change == "altered":
            return data[:-1] + bytes([data[-1] ^ 1])
        os.utime(path, ns=(1, 1))
        return data

    fd = os.open(bank, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with monkeypatch.context() as local:
            local.setattr(sc.os, "read", changed)
            with pytest.raises(exp.Invalid, match="sc1_(changed_wave|wave_digest)"):
                sc._pcm(
                    fd,
                    path.name,
                    3 * F,
                    exp.digest(path),
                    sc.inputs._stamps([path])[path],
                )
    finally:
        os.close(fd)
    assert len(handles) == 1
    with pytest.raises(OSError):
        os.fstat(handles[0])


@pytest.mark.parametrize(
    "split", ["blind", "stale", "../tune", "tune/", "", True, None]
)
def test_split_before_any_read(tmp_path, monkeypatch, split):
    monkeypatch.setattr(
        sc.inputs, "_inventory", lambda *_: pytest.fail("unregistered path")
    )
    with pytest.raises(exp.Invalid, match="sc1_split"):
        sc.load(tmp_path.resolve(), split)


def test_canonical_external_directory_only(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    real = root / "lab"
    real.mkdir()
    alias = root / "alias"
    alias.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(
        sc.inputs, "_inventory", lambda *_: pytest.fail("unregistered path")
    )
    for wrong in [
        Path("."),
        str(real),
        real / ".." / "lab",
        alias,
        real / "not-present",
    ]:
        with pytest.raises(exp.Invalid, match="sc1_root"):
            sc.load(wrong, "tune")
    (real / ".git").mkdir()
    with pytest.raises(exp.Invalid, match="path_inside_git"):
        sc.load(real, "tune")


@pytest.mark.parametrize(
    "fault",
    [
        "symlink",
        "hardlink",
        "parent",
        "extra",
        "missing",
        "header",
        "cache",
        "foreign_index",
    ],
)
def test_preexisting_paths_and_aliases_stop_before_replay(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()
    fixture(root, monkeypatch)
    path = root / "tune/tune-0-000-0.wav"
    copy = root / "other"
    if fault == "symlink":
        path.rename(copy)
        path.symlink_to(copy)
    elif fault == "hardlink":
        copy.hardlink_to(path)
    elif fault == "parent":
        path.parent.rename(copy)
        path.parent.symlink_to(copy, target_is_directory=True)
    elif fault == "extra":
        (path.parent / "extra.wav").write_bytes(b"extra")
    elif fault == "missing":
        path.unlink()
    elif fault == "header":
        path.write_bytes(b"x" + path.read_bytes()[1:])
    elif fault == "cache":
        (root / "rc24b-cache-tune/inference.json").write_bytes(b"cache")
    else:
        index = root / fake.ll.BATCH / "h90-tune/input.pins"
        index.write_text(f"{'a'*64}  {copy}\n")
    monkeypatch.setattr(sc.inputs, "load", lambda *_: pytest.fail("unsealed bank"))
    with pytest.raises(exp.Invalid):
        sc.load(root, "tune")


@pytest.mark.parametrize(
    "fault", ["same_bytes", "symlink", "hardlink", "modified", "parent"]
)
def test_substitution_after_acoustic_check_prevents_any_new_pcm_read(
    tmp_path, monkeypatch, fault
):
    root = tmp_path.resolve()
    fixture(root, monkeypatch)
    path = root / "tune/tune-0-000-0.wav"
    other = root / "replacement"
    load = sc.inputs.load

    def change(*args):
        result = load(*args)
        if fault == "same_bytes":
            other.write_bytes(path.read_bytes())
            other.replace(path)
        elif fault == "symlink":
            path.rename(other)
            path.symlink_to(other)
        elif fault == "hardlink":
            other.hardlink_to(path)
        elif fault == "modified":
            os.utime(path, ns=(1, 1))
        else:
            path.parent.rename(other)
            path.parent.symlink_to(other, target_is_directory=True)
        monkeypatch.setattr(sc.os, "read", lambda *_: pytest.fail("foreign PCM read"))
        return result

    monkeypatch.setattr(sc.inputs, "load", change)
    with pytest.raises(exp.Invalid):
        sc.load(root, "tune")


@pytest.mark.parametrize(
    "fault", ["same_bytes", "alias", "one_more", "cache", "inactive_wave"]
)
def test_recheck_all_inputs_after_last_audio_slice(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()
    fixture(root, monkeypatch)
    prior = sc._sequence

    def change(cuts):
        answer = prior(cuts)
        path = root / "rc24b-cache-tune/native.jsonl"
        tmp = root / "tmp"
        if fault == "same_bytes":
            tmp.write_bytes(path.read_bytes())
            tmp.replace(path)
        elif fault == "alias":
            tmp.hardlink_to(path)
        elif fault == "one_more":
            (root / "tune/new.wav").touch()
        elif fault == "cache":
            os.utime(root / "rc24b-cache-tune/inference.json", ns=(1, 1))
        else:
            os.utime(root / "tune/tune-0-001-0.wav", ns=(1, 1))
        return answer

    monkeypatch.setattr(sc, "_sequence", change)
    with pytest.raises(exp.Invalid):
        sc.load(root, "tune")


def test_unexpected_read_error_has_no_path_payload_or_partial_output(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    fixture(root, monkeypatch)

    def error(*_):
        raise OSError(f"{root}/SECRET")

    monkeypatch.setattr(sc, "_pcm", error)
    with pytest.raises(exp.Invalid) as exc:
        sc.load(root, "tune")
    assert str(exc.value) == "sc1_input" and exc.value.__suppress_context__
    assert capsys.readouterr() == ("", "")
