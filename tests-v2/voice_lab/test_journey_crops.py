"""FJ1-R crop controls. Tiny artificial signed ramps in disposable directories."""

from copy import deepcopy
from hashlib import sha256
import io
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import wave

import pytest

from experiment import Invalid
from journey_crops import locate

F = 1280
FRAMES = (-32768, 32767, -7, 19, 3, -101)
ID = "tune-0-000-0"


def _frame(x):
    # An odd-valued witness catches accidental S16 rounding of the delayed copy.
    return [x, 1, -1, 0] + [x] * (F - 4)


def _pcm(frames, scale=32768):
    # Independent of the NumPy conversion in the reader.
    return b"".join(
        struct.pack("<f", value / scale) for x in frames for value in _frame(x)
    )


def _file(root, frames=FRAMES):
    target = root / "tune" / f"{ID}.wav"
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        stream.writeframes(b"".join(struct.pack(f"<{F}h", *_frame(x)) for x in frames))
    raw = buf.getvalue()
    target.write_bytes(raw)
    return dict(
        id=ID,
        split="tune",
        sha256=sha256(raw).hexdigest(),
        samples=F * len(frames),
        onset=F + 27,
        end=5 * F - 13,
    )


@pytest.fixture
def bank():
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        (root / "tune").mkdir()
        yield root, _file(root)


def _pub(pcm, room="escritorio", kind=1):
    return dict(
        event="publication",
        us=11,
        body=dict(
            room=room,
            kind=kind,
            samples=len(pcm) // 4,
            rate=16000,
            pcm_sha256=sha256(pcm).hexdigest(),
        ),
    )


def _row(*events, scene="solo"):
    return dict(case=dict(id=ID, scene=scene), events=list(events))


def _missing(status):
    return dict(
        status=status,
        begin=None,
        end=None,
        leading_lost=None,
        trailing_lost=None,
        complete=False,
    )


def _unique(b, e, left=0, right=0):
    return dict(
        status="unique",
        begin=b,
        end=e,
        leading_lost=left,
        trailing_lost=right,
        complete=not (left or right),
    )


def test_event_indices_all_modes_untouched_order_and_disjoint_marks(bank):
    root, case = bank
    row = _row(
        _pub(_pcm(FRAMES)),
        {"event": "asr_end", "body": {"text": "canary"}},
        _pub(_pcm(FRAMES[:1]), kind=2),
        _pub(_pcm(FRAMES[2:4]), kind=3),
        {"event": "feed_end"},
        _pub(_pcm(FRAMES[-1:]), kind=4),
        _pub(_pcm(FRAMES[1:5]), kind=5),
    )
    prior = deepcopy(row)
    width = case["end"] - case["onset"]
    assert locate(root, case, row) == {
        0: _unique(0, 6 * F),
        2: _unique(0, F, right=width),
        3: _unique(2 * F, 4 * F, F - 27, F - 13),
        5: _unique(5 * F, 6 * F, left=width),
        6: _unique(F, 5 * F),
    }
    assert row == prior


def test_both_signed_limits_delay_scaling_and_truncation_at_eof(bank):
    root, case = bank
    case.update(onset=2 * F + 23, end=6 * F - 39)
    delayed = bytes(F * 4) + _pcm(FRAMES[:-1], 65536)
    row = _row(
        _pub(delayed, "living"),
        _pub(delayed[4 * F * 4 :], "living"),
        _pub(_pcm(FRAMES), "living"),
        _pub(delayed, "escritorio"),
        _pub(_pcm(FRAMES)),
        scene="delayed",
    )
    assert locate(root, case, row) == {
        0: _unique(0, 6 * F, right=F - 39),
        1: _unique(4 * F, 6 * F, F - 23, F - 39),
        2: _missing("absent"),
        3: _missing("absent"),
        4: _unique(0, 6 * F),
    }


@pytest.mark.parametrize(
    "scene,room", [("solo", "escritorio"), ("delayed", "living"), ("tie", "living")]
)
def test_every_frame_interval_against_half_open_sample_sets(bank, scene, room):
    root, case = bank
    delay = F if scene == "delayed" else 0
    pcm = bytes(F * 4) + _pcm(FRAMES[:-1], 65536) if delay else _pcm(FRAMES)
    spans = [(a * F, b * F) for a in range(6) for b in range(a + 1, 7)]
    row = _row(*(_pub(pcm[a * 4 : b * 4], room) for a, b in spans), scene=scene)
    for left, right in (
        (0, F),
        (F, 4 * F),
        (2 * F - 1, 4 * F + 1),
        (5 * F, 6 * F),
        (6 * F - 1, 6 * F),
    ):
        case.update(onset=left, end=right)
        result = locate(root, case, row)
        marked = range(left + delay, right + delay)
        for i, (a, b) in enumerate(spans):
            assert result[i] == _unique(
                a, b, sum(x < a for x in marked), sum(x >= b for x in marked)
            )


def test_tie_is_not_a_second_match_inside_a_room(bank):
    root, case = bank
    pcm = _pcm(FRAMES[1:5])
    assert locate(root, case, _row(_pub(pcm), _pub(pcm, "living"), scene="tie")) == {
        0: _unique(F, 5 * F),
        1: _unique(F, 5 * F),
    }


@pytest.mark.parametrize(
    "scene,room", [("solo", "living"), ("delayed", "cocina"), ("tie", "hall")]
)
def test_never_attribute_a_silent_room_or_search_another(bank, scene, room):
    root, case = bank
    row = _row(_pub(bytes(6 * F * 4), room), _pub(_pcm(FRAMES), room), scene=scene)
    assert locate(root, case, row) == dict.fromkeys((0, 1), _missing("absent"))


def test_repeated_region_is_not_resolved_by_the_mark_or_publication_order(bank):
    root, _ = bank
    frames = (-3, 9, 2, 7, 2, 7)
    case = _file(root, frames)
    case.update(onset=2 * F, end=4 * F)
    hit = _pub(_pcm(frames[2:4]))
    row = _row(hit, _pub(_pcm(frames[1:4])), deepcopy(hit))
    assert locate(root, case, row) == {
        0: _missing("ambiguous"),
        1: _unique(F, 4 * F),
        2: _missing("ambiguous"),
    }


def test_no_guessing_partial_frames_off_grid_hashes_or_shadow_padding(bank):
    root, case = bank
    pcm = _pcm(FRAMES)
    crop = pcm[4 * F : 4 * F * 3]
    row = _row(
        _pub(crop[:-4]),
        _pub(pcm[4 : 4 + 4 * F]),
        _pub(bytes(4 * F * 4) + crop + bytes(4 * F * 4), kind=5),
        _pub(crop, kind=5),
    )
    assert locate(root, case, row) == {
        0: _missing("unaligned"),
        1: _missing("absent"),
        2: _missing("absent"),
        3: _unique(F, 3 * F, right=2 * F - 13),
    }


@pytest.mark.parametrize(
    "mutation",
    [
        "changed",
        "missing",
        "linked",
        "symlink",
        "truncated",
        "longer",
        "rate",
        "encoding",
        "channels",
        "size",
    ],
)
def test_even_without_publications_recheck_the_original_opened_file(bank, mutation):
    root, case = bank
    row = _row()
    assert locate(root, case, row) == {}
    path = root / "tune" / f"{ID}.wav"
    if mutation == "missing":
        path.unlink()
    elif mutation in ("linked", "symlink"):
        copy = path.rename(path.with_suffix(".moved"))
        if mutation == "linked":
            path.hardlink_to(copy)
        else:
            path.symlink_to(copy)
    else:
        data = bytearray(path.read_bytes())
        if mutation == "truncated":
            del data[-2:]
        elif mutation == "longer":
            data.extend(b"\0\0")
        else:
            data[
                dict(rate=24, encoding=20, channels=22, size=40, changed=-1)[mutation]
            ] ^= 1
        path.write_bytes(data)
        # Even a matching SHA cannot rescue an impossible WAV container.
        if mutation != "changed":
            case["sha256"] = sha256(data).hexdigest()
    with pytest.raises(Invalid) as error:
        locate(root, case, row)
    assert ID not in str(error.value) and str(root) not in str(error.value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("room", "elsewhere"),
        ("samples", False),
        ("samples", 0),
        ("samples", -1),
        ("samples", 1280.0),
        ("rate", 16000.0),
        ("rate", 8000),
        ("pcm_sha256", None),
        ("pcm_sha256", "A" * 64),
        ("pcm_sha256", "a" * 63),
    ],
)
def test_invalid_publication_fails_closed(bank, field, value):
    root, case = bank
    row = _row(_pub(_pcm(FRAMES)))
    row["events"][0]["body"][field] = value
    with pytest.raises(Invalid):
        locate(root, case, row)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "../canary"),
        ("split", "blind"),
        ("onset", True),
        ("samples", 6 * F + 1),
        ("end", 6 * F + 1),
        ("onset", 5 * F),
        ("sha256", "a" * 64),
    ],
)
def test_invalid_binding_is_not_scored_as_absent(bank, field, value):
    root, case = bank
    row = _row()
    case[field] = value
    if field == "id":
        row["case"]["id"] = value
    with pytest.raises(Invalid):
        locate(root, case, row)


def test_unknown_or_crossed_condition_fails_closed(bank):
    root, case = bank
    with pytest.raises(Invalid):
        locate(root, case, _row(scene="other"))
    row = _row()
    row["case"]["id"] = "tune-0-000-1"
    with pytest.raises(Invalid):
        locate(root, case, row)


@pytest.mark.parametrize("split", ["holdout", "guard"])
def test_bank_path_is_selected_by_the_bound_case(bank, split):
    root, case = bank
    key = f"{split}-1-015-3"
    (root / split).mkdir()
    (root / "tune" / f"{ID}.wav").rename(root / split / f"{key}.wav")
    case.update(id=key, split=split)
    row = _row(_pub(_pcm(FRAMES)))
    row["case"]["id"] = key
    assert locate(root, case, row) == {0: _unique(0, 6 * F)}
    with pytest.raises(Invalid):
        locate(root, case | dict(split="tune"), row)
