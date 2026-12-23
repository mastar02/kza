"""HX926. Tiny generated WAVs and in-memory HX904 representative tables."""

import io
import os
import struct
import wave

import numpy as np
import pytest

import ct2_reads
from experiment import Invalid
from hybrid_run import encode, sha
import temporal_reads_nano as nano
import temporal_reads_pcm as lab

F = 1280
TUNE = "tune-2-057-1"
GUARD = "guard-2-047-3"
HOLDOUT = "holdout-1-034-3"


def _pin(rows):
    return sha(encode(rows))


def _signal(frames, seed=1):
    x = np.random.default_rng(seed).integers(-32768, 32768, frames * F, dtype="<i2")
    x[:5] = [-32768, -1, 0, 1, 32767]
    return x


def _wav(x):
    data = io.BytesIO()
    with wave.open(data, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "none"))
        w.writeframes(x.tobytes())
    return data.getvalue()


def _path(root, name):
    return root / name.split("-")[0] / f"{name}.wav"


def _write(root, name, x):
    path = _path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_wav(x))
    return path


def _bytes(x):
    return struct.pack(f"<{len(x)}f", *(int(v) / 32768 for v in x))


def _row(name, x, start=0, n=F):
    return [
        sha(_bytes(x[start : start + n])),
        name,
        sha(_wav(x)),
        len(x),
        start,
        start + n,
    ]


@pytest.fixture
def small(tmp_path):
    root = tmp_path.resolve()
    a, b = _signal(4), _signal(4, 2)
    _write(root, TUNE, a)
    _write(root, GUARD, b)
    return root, [_row(TUNE, a), _row(GUARD, b, F, F // 2)]


def test_rebuild_exact_bytes_once_per_wave_in_first_use_order(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    a, b, c = _signal(409), _signal(4, 2), _signal(2, 3)
    for name, x in ((TUNE, a), (GUARD, b), (HOLDOUT, c)):
        _write(root, name, x)
    rows = [
        _row(TUNE, a),
        _row(GUARD, b, F, F // 2),
        _row(TUNE, a, 3 * F, 112000),
        _row(HOLDOUT, c, F, F),
    ]
    expected = [
        _bytes(a[:F]),
        _bytes(b[F : F + 640]),
        _bytes(a[3 * F : 3 * F + 112000]),
        _bytes(c[F:]),
    ]
    read = lab._wave
    opened = []

    def count(path, *args):
        opened.append(path.stem)
        return read(path, *args)

    monkeypatch.setattr(lab, "_wave", count)
    pin = _pin(rows)
    actual = lab.load(root, rows, pin)
    assert opened == [TUNE, GUARD, HOLDOUT]
    assert list(actual) == [r[0] for r in rows]
    assert _pin(rows) == pin
    for x, raw in zip(actual.values(), expected, strict=True):
        assert type(x) is np.ndarray and x.ndim == 1 and x.flags.c_contiguous
        assert x.dtype.str == "<f4" and not x.flags.writeable
        assert x.tobytes() == raw
        with pytest.raises(ValueError):
            x.setflags(write=True)
    assert [k for k, _ in ct2_reads._plan(actual, "reverse")] == list(reversed(actual))
    assert list(nano.batches(actual)[0]) == [rows[0][0], rows[-1][0]]


def test_exact_pin_includes_order_and_lf(small):
    root, rows = small
    other = rows[::-1]
    for pin in (_pin(rows), sha(encode(other)[:-1]), "g" * 64, None):
        with pytest.raises(Invalid, match="^hx926_pin$"):
            lab.load(root, other, pin)
    assert list(lab.load(root, other, _pin(other))) == [r[0] for r in other]


def test_max_catalog_structure_and_count_bound_without_opening_files():
    rows = []
    for i in range(4608):
        start = i // 100 * F
        rows.append(
            [f"{i:064x}", TUNE, "e" * 64, 96 * F, start, start + (i % 100 + 1) * 640]
        )
    assert len(lab._plan(rows, _pin(rows))[("tune", TUNE)][2]) == len(rows)
    for bad in ([], rows[:1], rows + rows[:1], tuple(rows), None):
        with pytest.raises(Invalid, match="^hx926_count$"):
            lab._plan(bad, _pin(rows))


@pytest.mark.parametrize(
    "name",
    [
        "tune-3-000-0",
        "tune-2-058-0",
        "tune-0-000-2",
        "guard-3-000-0",
        "guard-0-048-0",
        "guard-0-000-4",
        "holdout-2-000-0",
        "holdout-0-035-0",
        "holdout-0-000-4",
        "blind-0-001-1",
        "../tune-0-000-0",
        "tune-0-001-0/abc",
        "tune-0-00-0",
        "tune-0-０００-1",
        "tune-0-000-0\n",
        None,
    ],
)
def test_bad_last_id_rejected_before_any_read(small, monkeypatch, name):
    root, rows = small
    rows[-1][1] = name
    monkeypatch.setattr(lab, "_wave", pytest.fail)
    with pytest.raises(Invalid, match="^hx926_id$"):
        lab.load(root, rows, _pin(rows))


@pytest.mark.parametrize(
    "index,value,reason",
    [
        (0, "0" * 63, "digest"),
        (2, "A" * 64, "digest"),
        (3, 4.0 * F, "range"),
        (3, 410 * F, "range"),
        (3, 4 * F + 1, "range"),
        (4, False, "range"),
        (4, -F, "range"),
        (4, 640, "range"),
        (5, True, "range"),
        (5, F, "range"),
        (5, 5 * F, "range"),
        (5, F + 641, "range"),
        (5, 2 * F, "pcm"),
        (3, 5 * F, "size"),
        (2, "0" * 64, "wav"),
        (0, "f" * 64, "pcm"),
    ],
)
def test_resealed_invalid_geometry_or_identity(small, index, value, reason):
    root, rows = small
    rows[1][index] = value
    with pytest.raises(Invalid, match=f"^hx926_{reason}$"):
        lab.load(root, rows, _pin(rows))


def test_repetition_and_shape_are_not_json_equivalence(small):
    root, rows = small
    for item, reason in (
        (tuple(rows[0]), "row"),
        (rows[0][:-1], "row"),
        (rows[0], "digest"),
        ([rows[1][0], TUNE, rows[1][2], 4 * F, 0, F], "wave"),
        ([rows[1][0], TUNE, rows[0][2], 5 * F, 0, F], "wave"),
        ([rows[1][0], TUNE, rows[0][2], 88 * F, 0, 88 * F], "range"),
    ):
        bad = [rows[0], item]
        with pytest.raises(Invalid, match=f"^hx926_{reason}$"):
            lab.load(root, bad, _pin(bad))


def test_only_frame_aligned_repetitions_make_the_cut_ambiguous(tmp_path):
    root = tmp_path.resolve()
    x = _signal(4)
    x[640:F] = x[:640]
    for duplicate in (False, True):
        if duplicate:
            x[3 * F : 3 * F + 640] = x[:640]
        _write(root, TUNE, x)
        rows = [_row(TUNE, x, F, F), _row(TUNE, x, 0, 640)]
        if duplicate:
            with pytest.raises(Invalid, match="^hx926_ambiguous$"):
                lab.load(root, rows, _pin(rows))
        else:
            assert len(lab.load(root, rows, _pin(rows))) == 2


@pytest.mark.parametrize("offset", [0, 4, 16, 20, 22, 24, 28, 32, 34, 36, 40])
def test_resealed_noncanonical_riff_is_rejected(small, offset):
    root, rows = small
    path = _path(root, GUARD)
    blob = bytearray(path.read_bytes())
    blob[offset] ^= 1
    path.write_bytes(blob)
    rows[1][2] = sha(blob)
    with pytest.raises(Invalid, match="^hx926_header$"):
        lab.load(root, rows, _pin(rows))


@pytest.mark.parametrize(
    "fault", ["link", "hardlink", "directory", "split", "root", "absent"]
)
def test_only_regular_sources_in_the_selected_tree(small, fault):
    root, rows = small
    alias = root / "alternate"
    path = _path(alias, TUNE)
    source = _path(root, TUNE)
    if fault == "root":
        alias.symlink_to(root, target_is_directory=True)
    elif fault == "split":
        alias.mkdir()
        path.parent.symlink_to(source.parent, target_is_directory=True)
    else:
        path.parent.mkdir(parents=True)
        if fault == "hardlink":
            os.link(source, path)
        elif fault == "link":
            path.symlink_to(source)
        elif fault == "directory":
            path.mkdir()
    reason = {"root": "path", "split": "path", "absent": "source"}.get(fault, "file")
    with pytest.raises(Invalid, match=f"^hx926_{reason}$"):
        lab.load(alias, rows, _pin(rows))


def test_wave_is_rechecked_when_the_last_one_is_read(small, monkeypatch):
    root, rows = small
    read = lab._wave

    def rewrite(path, *args):
        if path.stem == GUARD:
            _write(root, TUNE, _signal(4, 42))
        return read(path, *args)

    monkeypatch.setattr(lab, "_wave", rewrite)
    with pytest.raises(Invalid, match="^hx926_changed$"):
        lab.load(root, rows, _pin(rows))


def test_whole_wave_identity_includes_samples_after_the_interval(small):
    root, rows = small
    path = _path(root, TUNE)
    blob = bytearray(path.read_bytes())
    blob[-1] ^= 1
    path.write_bytes(blob)
    with pytest.raises(Invalid, match="^hx926_wav$"):
        lab.load(root, rows, _pin(rows))


def test_schedule_pin_is_rechecked_after_reads(small, monkeypatch):
    root, rows = small
    read = lab._wave

    def reorder(path, *args):
        if path.stem == GUARD:
            rows.reverse()
        return read(path, *args)

    monkeypatch.setattr(lab, "_wave", reorder)
    with pytest.raises(Invalid, match="^hx926_pin$"):
        lab.load(root, rows, _pin(rows))


def test_same_inode_size_and_timestamp_still_requires_final_content_check(
    small, monkeypatch
):
    root, rows = small
    read = lab._wave
    original_stamp = lab._stamp

    def coarse_stamp(info):
        return (*original_stamp(info)[:3], 0, 0)

    def rewrite(path, *args):
        if path.stem == GUARD:
            target = _path(root, TUNE)
            with target.open("r+b") as f:
                f.seek(-1, 2)
                old = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([old ^ 1]))
        return read(path, *args)

    monkeypatch.setattr(lab, "_stamp", coarse_stamp)
    monkeypatch.setattr(lab, "_wave", rewrite)
    with pytest.raises(Invalid, match="^hx926_changed$"):
        lab.load(root, rows, _pin(rows))
