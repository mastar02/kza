"""HF211-B. Full synthetic metadata grid with files only at the two offered positions."""

from copy import deepcopy
import json

import numpy as np
import pytest

import dsp_windows as lab
from experiment import Invalid
from hybrid_run import encode, sha
import voice_design_bank as vd

F = 1280
N = 120 * F
ARMS = ("raw", "web1", "web2", "sp12", "sp24")
VIEWS = ("raw", "web1", "sp12")
SLOTS = tuple(
    v * 80 + line * 2 + profile
    for v in range(3)
    for line in (0, 1, 2, 3, 7, 8, 12, 13, 14, 20, 24, 28)
    for profile in (0, 1)
)


def _offers(position):
    if position == 0:
        return dict(web1=(0, 48 * F + 640), sp12=(F, 50 * F), both=(0, 50 * F))
    if position == 215:
        return dict.fromkeys(("web1", "sp12", "both"), (N - 14 * F, N))
    return {}


@pytest.fixture(scope="module")
def grid():
    rows, entries, files, expected = [], [], {}, {}
    marks = dict(
        samples=N,
        onset=30 * F + 320,
        active_onset=31 * F,
        active_end=49 * F,
        end=50 * F + 320,
    )
    for slot in SLOTS:
        for source in ("native", "bed", "fan"):
            offers = _offers(len(rows))
            choices, waves, views, data = {}, {}, {}, {}
            for arm in ARMS:
                j = len(entries)
                alias = f"blind-hf204-{j:04d}"
                # Unopened entries still bind the exact index and mode.
                pcm_pin = sha(encode(j))
                wav_pin = sha(encode(alias))
                if offers and arm in VIEWS:
                    codes = (np.arange(N, dtype="<i4") * 31 + j).astype("<i2")
                    codes[:5] = [-32768, -1, 0, 1, 32767]
                    data[arm] = codes.tobytes()
                    files[alias] = vd.to_wave(data[arm])
                    pcm_pin, wav_pin = sha(data[arm]), sha(files[alias])
                if arm in VIEWS:
                    waves[arm] = wav_pin
                entries.append(
                    dict(
                        id=alias,
                        slot=slot,
                        mode=f"{source}_{arm}",
                        history=30,
                        sha256=wav_pin,
                        pcm_sha256=pcm_pin,
                        **marks,
                    )
                )
            for policy in ("web1", "sp12", "both"):
                if policy not in offers:
                    choices[policy] = dict(reason="blocked", start=None, end=None)
                    continue
                start, end = offers[policy]
                choices[policy] = dict(reason="offer", start=start, end=end)
                views[policy] = {}
                for arm in VIEWS:
                    # HF208 producer's original path, used only as a test oracle.
                    raw = data[arm][2 * start : 2 * end]
                    f32 = vd._decode(raw).astype("<f4", copy=False).tobytes()
                    key = sha(f32)
                    expected.setdefault(key, f32)
                    views[policy][arm] = dict(
                        start=start, end=end, closed=None, key=key
                    )
            rows.append(
                dict(
                    slot=slot,
                    source=source,
                    choices=choices,
                    marks=marks,
                    waves=waves,
                    views=views,
                )
            )
    return encode(rows), encode(entries), files, expected


@pytest.fixture
def trial(tmp_path, grid):
    root = tmp_path.resolve()
    root.chmod(0o700)
    rows, entries, files, expected = grid
    folder = root / "hf204-dsp"
    folder.mkdir(mode=0o700)
    for order in ("forward", "reverse"):
        (folder / order).mkdir(mode=0o700)
        for alias, body in files.items():
            p = folder / order / (alias + ".wav")
            p.write_bytes(body)
            p.chmod(0o600)
    return root, json.loads(rows), json.loads(entries), expected


def test_both_copies_each_offer_in_original_order_without_using_producer_decode(
    trial, monkeypatch
):
    root, rows, entries, expected = trial
    assert len(rows) == 216 and len(entries) == 1080 and len(expected) == 12
    assert tuple(rows[0]["views"])[0] == "both"  # canonical JSON sorts object keys
    before = deepcopy((rows, entries))
    monkeypatch.setattr(vd, "_decode", lambda *_: pytest.fail("producer path"))
    pcm = lab.rebuild(root, rows, entries)
    assert (rows, entries) == before
    assert list(pcm) == list(expected)
    limits = (48 * F + 640, 49 * F, 64_000, 17_920)
    assert [x.size for x in pcm.values()] == [n for n in limits for _ in VIEWS]
    assert [k for k, _ in lab.ct2_reads._plan(pcm, "reverse")] == list(
        reversed(expected)
    )
    for key, x in pcm.items():
        assert type(x.base) is bytes and x.base == x.tobytes() == expected[key]
        assert x.dtype.str == "<f4" and x.ndim == 1 and not x.flags.writeable
        with pytest.raises(ValueError):
            x.setflags(write=True)


def test_single_policy_still_requires_all_views_and_no_offer_opens_nothing(
    trial, monkeypatch
):
    root, rows, entries, expected = trial
    rows[-1]["choices"] = rows[-2]["choices"]
    rows[-1]["views"] = {}
    for policy, reason in (("sp12", "missing"), ("both", "unpaired")):
        del rows[0]["views"][policy]
        rows[0]["choices"][policy] = dict(reason=reason, start=None, end=None)
    assert list(lab.rebuild(root, rows, entries)) == list(expected)[:3]
    # Even the policy that found a span using only web1 must read sp12
    # on the identical interval. A partial measurement is not a pair.
    del rows[0]["views"]["web1"]["sp12"]
    with pytest.raises(Invalid, match="hf211b_views"):
        lab.rebuild(root, rows, entries)
    rows[0]["choices"] = rows[1]["choices"]
    rows[0]["views"] = {}
    monkeypatch.setattr(lab.stage, "locked", lambda *_: pytest.fail("unexpected read"))
    assert lab.rebuild(root, rows, entries) == {}


@pytest.mark.parametrize("level", ("type", "root", "bank", "forward", "reverse"))
def test_require_private_input_tree_at_every_level(trial, level):
    root, rows, entries, _ = trial
    if level == "type":
        with pytest.raises(Invalid, match="hf211b_root"):
            lab.rebuild(str(root), rows, entries)
        return
    folder = root / lab.FOLDER
    path = {"root": root, "bank": folder}.get(level, folder / level)
    path.chmod(0o750)
    try:
        with pytest.raises(Invalid, match="ac7_private"):
            lab.rebuild(root, rows, entries)
    finally:
        path.chmod(0o700)


@pytest.mark.parametrize(
    "bad,code",
    [
        ("less", "grid"),
        ("extra", "grid"),
        ("reverse", "row"),
        ("repeat", "row"),
        ("slot", "row"),
        ("alias", "entry"),
        ("swapped", "entry"),
        ("history", "entry"),
        ("mode", "entry"),
        ("entry_slot", "entry"),
        ("wrong_arms", "row"),
        ("marks", "marks"),
        ("position", "marks"),
        ("samples", "entry"),
        ("extra_field", "entry"),
        ("missing", "views"),
        ("unoffered", "views"),
        ("unused", "link"),
        ("not_closed", "part"),
        ("shift", "part"),
        ("pointer", "part"),
        ("reason", "choice"),
        ("hidden", "absent"),
        ("policy", "row"),
        ("part", "part"),
    ],
)
def test_complete_schedule_checked_before_any_reads(grid, tmp_path, bad, code):
    rows, entries = json.loads(grid[0]), json.loads(grid[1])
    row = rows[-1]
    part = row["views"]["both"]["sp12"]
    if bad == "less":
        entries.pop()
    elif bad == "extra":
        rows.append(row)
    elif bad == "reverse":
        rows.reverse()
    elif bad == "repeat":
        rows[-1] = rows[-2]
    elif bad == "slot":
        rows[0]["slot"] = False
    elif bad == "alias":
        entries[-1]["id"] = entries[-2]["id"]
    elif bad == "swapped":
        entries[-2], entries[-1] = entries[-1], entries[-2]
    elif bad == "history":
        entries[-1]["history"] = 30.0
    elif bad == "mode":
        entries[-1]["mode"] = "bed_sp24"
    elif bad == "entry_slot":
        entries[0]["slot"] = False
    elif bad == "wrong_arms":
        row["waves"]["web2"] = row["waves"]["web1"]
    elif bad == "marks":
        row["marks"]["onset"] += 1
    elif bad == "position":
        row["marks"]["active_end"] -= 320
        for entry in entries[-5:]:
            entry["active_end"] -= 320
    elif bad == "samples":
        entries[-1]["samples"] = float(N)
    elif bad == "extra_field":
        entries[-1]["text"] = "invented"
    elif bad == "missing":
        del row["views"]["both"]["web1"]
    elif bad == "unoffered":
        rows[-2]["views"]["web1"] = row["views"]["web1"]
    elif bad == "unused":
        rows[-2]["waves"]["raw"] = row["waves"]["raw"]
    elif bad == "not_closed":
        part["closed"] = False
    elif bad == "shift":
        part["end"] -= 640
    elif bad == "pointer":
        part["start"] = float(part["start"])
    elif bad == "reason":
        row["choices"]["both"]["reason"] = "invented"
    elif bad == "hidden":
        rows[-2]["choices"]["both"]["start"] = 0
    elif bad == "policy":
        del row["choices"]["sp12"]
    else:
        del part["key"]
    with pytest.raises(Invalid, match=f"^hf211b_{code}$"):
        lab.rebuild(tmp_path.resolve(), rows, entries)


@pytest.mark.parametrize(
    "start,end",
    [
        (True, 20 * F),
        (0, 20.0 * F),
        (-F, 20 * F),
        (640, 20 * F),
        (0, 20 * F + 1),
        (0, 17_280),
        (0, 64_640),
        (N - 14 * F, N + 640),
    ],
)
def test_invalid_span_even_if_all_pointers_agree(grid, tmp_path, start, end):
    rows, entries = json.loads(grid[0]), json.loads(grid[1])
    for item in (rows[0]["choices"]["web1"], *rows[0]["views"]["web1"].values()):
        item.update(start=start, end=end)
    with pytest.raises(Invalid, match="^hf211b_span$"):
        lab.rebuild(tmp_path.resolve(), rows, entries)


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize(
    "bad,code",
    [
        ("swap", "ac7_seal"),
        ("missing", "ac7_private"),
        ("mode", "ac7_private"),
        ("link", "ac7_outside"),
        ("directory", "ac7_private"),
    ],
)
def test_each_copy_must_remain_private_and_identical(trial, order, bad, code):
    root, rows, entries, _ = trial
    parent = root / "hf204-dsp" / order
    p = parent / "blind-hf204-1078.wav"
    if bad == "swap":
        p.write_bytes((parent / "blind-hf204-1076.wav").read_bytes())
    elif bad == "missing":
        p.unlink()
    elif bad == "mode":
        p.chmod(0o644)
    elif bad == "link":
        p.unlink()
        p.symlink_to(
            root
            / "hf204-dsp"
            / ("reverse" if order == "forward" else "forward")
            / p.name
        )
    else:
        parent.chmod(0o755)
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.rebuild(root, rows, entries)


@pytest.mark.parametrize("bad", ["format", "truncated", "wrong_pcm_hash"])
def test_resealed_wave_still_requires_canonical_format_and_raw_digest(trial, bad):
    root, rows, entries, _ = trial
    entry = entries[0]
    for order in lab.ORDERS:
        p = root / lab.FOLDER / order / (entry["id"] + ".wav")
        data = p.read_bytes()
        if bad == "format":
            data = data[:24] + (8000).to_bytes(4, "little") + data[28:]
        elif bad == "truncated":
            data = vd.to_wave(data[44:-2])
        p.write_bytes(data)
        entry["sha256"] = rows[0]["waves"]["raw"] = sha(data)
        entry["pcm_sha256"] = sha(data if bad == "wrong_pcm_hash" else data[44:])
    with pytest.raises(Invalid, match="^hf211b_wave$"):
        lab.rebuild(root, rows, entries)


def test_half_lsb_resealed_key_is_not_the_exact_view(trial):
    root, rows, entries, expected = trial
    part = rows[0]["views"]["web1"]["raw"]
    before = np.frombuffer(expected[part["key"]], "<f4")
    forged = before.copy()
    forged[3] += 0.5 / 32768
    assert (forged * 32768).astype("<i2").tobytes() == (before * 32768).astype(
        "<i2"
    ).tobytes()
    part["key"] = sha(forged)
    assert part["key"] not in expected
    with pytest.raises(Invalid, match="^wt102_pcm$"):
        lab.rebuild(root, rows, entries)


def test_reused_key_does_not_skip_the_last_covered_view(trial):
    root, rows, entries, _ = trial
    views = rows[-1]["views"]
    views["both"]["sp12"]["key"] = views["web1"]["raw"]["key"]
    with pytest.raises(Invalid, match="^hf211b_reuse$"):
        lab.rebuild(root, rows, entries)
