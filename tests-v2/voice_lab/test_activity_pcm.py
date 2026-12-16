"""AC5-V. Synthetic PCM and signed-grid doubles in memory only."""

from dataclasses import replace

import numpy as np
import pytest

import activity_pcm as ac
from experiment import Invalid
from hybrid_run import encode, sha

F = ac.sc.FRAME


def frozen(x):
    return np.frombuffer(x.tobytes(), dtype=x.dtype)


def source(values=(), frames=29):
    x = np.zeros(frames * F, dtype="<i2")
    x[: len(values)] = values
    return frozen(x.astype("<f4") / np.float32(32768))


def test_quiet_divides_before_rounding_to_even_on_both_sides_of_zero():
    units = [-32768, -32767, -56, -40, -24, -9, -8, -7, 0, 7, 8, 9, 24, 40, 56, 32767]
    x = source(units)
    quiet = ac.variant(x, "quiet", "neutral")
    expected = source([-2048, -2048, -4, -2, -2, -1, 0, 0, 0, 0, 0, 1, 2, 2, 4, 2048])
    assert quiet.tobytes() == expected.tobytes()
    assert ac.variant(x, "native", "neutral").tobytes() == x.tobytes()


@pytest.mark.parametrize("level", ac.LEVELS)
@pytest.mark.parametrize("profile", ac.PROFILES)
@pytest.mark.parametrize("silent", [False, True])
def test_all_profiles_preserve_duration_and_own_exact_immutable_storage(
    level, profile, silent
):
    values = np.zeros(74 * F, dtype="<i2")
    if not silent:
        values[::1024] = -32768
        values[1::1024] = 32767
        values[-4:] = [-8, 24, 31, 40]
    x = source(values, 74)
    original = sha(x)
    result = ac.variant(x, level, profile)
    repeated = ac.variant(x, level, profile)
    assert result.dtype.str == "<f4" and result.shape == (74 * F,)
    assert result.flags.c_contiguous and type(result.base) is bytes
    assert not result.flags.writeable
    with pytest.raises(ValueError):
        result.setflags(write=True)
    assert not np.shares_memory(result, x)
    assert not np.shares_memory(result, repeated)
    assert result.tobytes() == repeated.tobytes()
    assert sha(x) == original
    base = x if level == "native" else source([round(int(v) / 16) for v in values], 74)
    expected = base if profile == "neutral" else ac.signal.transform(base, profile)[0]
    assert result.tobytes() == expected.tobytes()
    assert not silent or result.tobytes() == bytes(result.nbytes)


def test_alias_mutable_or_noncanonical_inputs_are_rejected():
    x = source([1, -1, 2, -2], 60)
    alias = x.copy()
    alias.flags.writeable = False
    larger = np.frombuffer(x.tobytes() + bytes(4), "<f4", count=x.size)
    for bad in (
        None,
        x.copy(),
        alias,
        larger,
        x[::2],
        x[None, :],
        frozen(x.astype(">f4")),
        frozen(x.astype("<f8")),
        x.view("<i4"),
        x[:-1],
        source(frames=28),
        source(frames=75),
    ):
        with pytest.raises(Invalid):
            ac.variant(bad, "native", "neutral")
    for sample in (np.nan, np.inf, -np.inf, 1.0, -1.001, 0.5 / 32768, -0.0):
        bad = x.copy()
        bad[-1] = sample
        with pytest.raises(Invalid):
            ac.variant(frozen(bad), "quiet", "peak")


@pytest.mark.parametrize(
    "args",
    [
        ("", "neutral"),
        ("quiet", "native"),
        ("native", "hp100 "),
        ("Native", "peak"),
        ("quiet", np.str_("hp100")),
        (False, "neutral"),
        ("native", None),
    ],
)
def test_only_literal_settings_are_accepted(args):
    with pytest.raises(Invalid, match="ac5_variant"):
        ac.variant(source(), *args)


def fingerprint(rows):
    return sha(encode([{k: r[k] for k in ("suite", *ac.q.FIELDS)} for r in rows]))


@pytest.fixture(scope="module")
def fixture_bank():
    # Reuse two immutable backing buffers to exercise the full population
    # without allocating hundreds of MiB. The keys bind intervals by ordinal,
    # even when the bytes are the same.
    whole, clip = source([9], 75), source([9], 29)
    waves, keys, rows, expected = [], [], [], {}
    whole_pin, clip_pin = sha(whole), sha(clip)
    for suite, (cur, h90, unique) in ac.SIZES.items():
        for j in range(ac.sc.SIZES[suite]):
            row = dict(
                suite=suite,
                id=f"{suite}-{j}",
                request=bool(j % 2),
                expected="none",
                text="sintético",
                pair=j // 2,
                profile="fixture",
                voice_index=0,
                whole=len(waves),
                cur=[],
                h90=[],
            )
            waves.append(whole)
            keys.append(whole_pin)
            rows.append(row)
            if j >= unique:
                continue
            i = len(waves)
            expected[i] = f"lectura {i}" if j else ""
            waves.append(clip)
            keys.append(clip_pin)
            item = dict(
                index=i, kind=1, complete=bool(j % 3), turbo=expected[i], shadow=""
            )
            if j < cur:
                row["cur"].append(item.copy())
            if j >= unique - h90:
                row["h90"].append(dict(item, kind=5, shadow="otra"))
    meta = dict(
        **ac.q._summary(rows, waves),
        contract_sha256=ac.sc.CONTRACT,
        protocol_sha256=ac.sc.PROTOCOL,
        q17_contract_sha256=ac.q.PIN,
        grid_sha256=fingerprint(rows),
        pcm_sha256=sha(encode(keys)),
        rows_sha256=sha(encode(rows)),
    )
    return ac.q.Inputs(tuple(waves), tuple(keys), tuple(rows), meta), expected


@pytest.fixture
def signed(fixture_bank, monkeypatch):
    data, expected = fixture_bank
    monkeypatch.setattr(ac.sc, "GRID", data.meta["grid_sha256"])
    monkeypatch.setattr(ac, "META", sha(encode(data.meta)))
    monkeypatch.setattr(ac, "INDICES", sha(encode(sorted(expected))))
    return data, expected


def test_full_matrix_preserves_blank_text_shared_slots_and_first_appearance(signed):
    data, expected = signed
    assert data.meta["publications"] == 1366
    assert data.meta["reused"] == 391
    texts = ac.inventory(data)
    assert len(texts) == 975
    assert list(texts) == sorted(expected)
    assert texts == expected and texts[1] == ""
    assert set(texts).isdisjoint(r["whole"] for r in data.rows)
    assert all(data.pcm[r["whole"]].size > 74 * F for r in data.rows)


def test_protocol_seals_metadata_and_indices_are_independent(signed, monkeypatch):
    data, _ = signed
    with pytest.raises(Invalid, match="ac5_inventory"):
        ac.inventory(replace(data, meta=dict(data.meta, samples=0)))
    with pytest.raises(Invalid, match="ac5_inventory"):
        ac.inventory(replace(data, keys=("0" * 64, *data.keys[1:])))
    with pytest.raises(Invalid, match="ac5_inventory"):
        ac.inventory(replace(data, rows=data.rows[::-1]))
    monkeypatch.setattr(ac, "INDICES", "0" * 64)
    with pytest.raises(Invalid, match="ac5_indices"):
        ac.inventory(data)


@pytest.mark.parametrize("i", [0, 1])
def test_actual_bytes_of_wholes_and_clips_are_bound_individually(signed, i):
    data, _ = signed
    waves = list(data.pcm)
    x = waves[i].copy()
    x[-1] = 1 / 32768
    waves[i] = frozen(x)
    with pytest.raises(Invalid, match="ac5_keys"):
        ac.inventory(replace(data, pcm=tuple(waves)))


@pytest.mark.parametrize(
    "change",
    [
        {"index": True},
        {"index": -1},
        {"index": 0},
        {"index": 99999},
        {"complete": 0},
        {"turbo": None},
        {"shadow": False},
        {"kind": True},
        {"kind": 2},
        {"unknown": 0},
    ],
)
def test_self_resealed_publication_must_still_match_the_contract(
    signed, monkeypatch, change
):
    data, _ = signed
    row = data.rows[0]
    forged = dict(row, cur=[row["cur"][0] | change])
    rows = (forged, *data.rows[1:])
    meta = dict(data.meta, rows_sha256=sha(encode(rows)))
    monkeypatch.setattr(ac, "META", sha(encode(meta)))
    with pytest.raises(Invalid):
        ac.inventory(replace(data, rows=rows, meta=meta))


@pytest.mark.parametrize("change", ["text", "complete", "extra", "tuple", "crossed"])
def test_shared_or_missing_delivery_rejected_even_when_totals_look_plausible(
    signed, monkeypatch, change
):
    data, _ = signed
    rows = list(data.rows)
    j = next(i for i, r in enumerate(rows) if r["cur"] and r["h90"])
    row = rows[j]
    clip = row["h90"][0]
    replacement = {
        "text": [dict(clip, turbo=clip["turbo"] + " ")],
        "complete": [dict(clip, complete=not clip["complete"])],
        "extra": [clip, clip],
        "tuple": (clip,),
        "crossed": [dict(clip, index=rows[j - 1]["cur"][0]["index"])],
    }[change]
    rows[j] = dict(row, h90=replacement)
    meta = dict(data.meta, rows_sha256=sha(encode(rows)))
    monkeypatch.setattr(ac, "META", sha(encode(meta)))
    with pytest.raises(Invalid):
        ac.inventory(replace(data, rows=tuple(rows), meta=meta))


@pytest.mark.parametrize(
    "field",
    ["protocol_sha256", "contract_sha256", "grid_sha256", "q17_contract_sha256"],
)
def test_crossed_source_even_with_a_new_outer_digest(signed, monkeypatch, field):
    data, _ = signed
    meta = data.meta | {field: "a" * 64}
    monkeypatch.setattr(ac, "META", sha(encode(meta)))
    with pytest.raises(Invalid, match="ac5_inventory"):
        ac.inventory(replace(data, meta=meta))


def test_integer_grid_labels_and_native_key_types_are_not_coerced(signed, monkeypatch):
    data, _ = signed
    alias = np.str_(data.keys[0])
    with pytest.raises(Invalid, match="ac5_inventory"):
        ac.inventory(replace(data, keys=(alias, *data.keys[1:])))
    rows = (dict(data.rows[0], pair=False), *data.rows[1:])
    meta = dict(data.meta, rows_sha256=sha(encode(rows)))
    monkeypatch.setattr(ac, "META", sha(encode(meta)))
    with pytest.raises(Invalid, match="sc2_labels"):
        ac.inventory(replace(data, rows=rows, meta=meta))


@pytest.mark.parametrize("bad", ["duration", "format", "unit"])
def test_profile_cannot_change_the_output_contract(bad, monkeypatch):
    x = source([8, 24])
    wrong = x.copy()
    wrong[1] = 0.5 / 32768
    output = {"duration": x[:-1], "format": x.view("<i4"), "unit": wrong}[bad]
    monkeypatch.setattr(ac.signal, "transform", lambda value, profile: (output, 1.0))
    with pytest.raises(Invalid):
        ac.variant(x, "native", "hp100")


def _resealed(signed, rows, monkeypatch):
    # Deliberately re-sign the synthetic row sequence only. The pinned
    # label grid, PCM, ordinal set and publication totals stay independent.
    data, _ = signed
    meta = dict(data.meta, rows_sha256=sha(encode(rows)))
    monkeypatch.setattr(ac, "META", sha(encode(meta)))
    return replace(data, rows=tuple(rows), meta=meta)


@pytest.mark.parametrize("arm", ["cur", "h90"])
def test_one_shared_slot_cannot_replace_another_in_the_same_arm(
    signed, monkeypatch, arm
):
    data, expected = signed
    rows = list(data.rows)
    shared = [j for j, r in enumerate(rows) if r["cur"] and r["h90"]]
    first, other = shared[0], shared[2]
    clip = rows[first][arm][0]
    assert clip["index"] != rows[other][arm][0]["index"]
    rows[first] = rows[first] | {arm: [clip, dict(clip, shadow="different")]}
    rows[other] = rows[other] | {arm: []}
    ac.sc._check_rows(rows, len(data.pcm))
    indices = [c["index"] for r in rows for a in ac.q.ARMS for c in r[a]]
    assert len(indices) == 1366 and set(indices) == expected.keys()
    forged = _resealed(signed, rows, monkeypatch)
    with pytest.raises(Invalid, match="^ac5_duplicate$"):
        ac.inventory(forged)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("labels", "sc2_labels"),
        ("future", "sc2_index"),
        ("missing", "ac5_publications"),
        ("extra_field", "ac5_row"),
    ],
)
def test_row_contract_even_after_resigning(signed, monkeypatch, fault, code):
    data, _ = signed
    rows = list(data.rows)
    first, second = rows[:2]
    if fault == "labels":
        rows[0] = dict(first, id=second["id"])
        rows[1] = dict(second, id=first["id"])
    elif fault == "future":
        rows[0] = dict(first, cur=second["cur"])
    elif fault == "missing":
        j = next(i for i, r in enumerate(rows) if r["cur"] and r["h90"])
        rows[j] = dict(rows[j], h90=[])
    else:
        rows[0] = dict(first, private="never-return-this-value")
    with pytest.raises(Invalid, match=f"^{code}$"):
        ac.inventory(_resealed(signed, rows, monkeypatch))
