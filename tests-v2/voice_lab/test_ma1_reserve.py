"""MA1. Generated boundary witnesses only, with the speech executable disabled."""

import subprocess
import wave
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

import ma1_reserve as ma
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected external invocation")

    monkeypatch.setattr(ma, "_tool", forbidden)
    monkeypatch.setattr(
        ma, "subprocess", SimpleNamespace(run=forbidden, DEVNULL=subprocess.DEVNULL)
    )


def test_exact_grid_order_labels_and_pairing():
    cases = list(ma.grid())
    assert len(cases) == len({c["id"] for c in cases}) == 640
    plans = (
        "off on off on off on room_off room_on room_on yellow forty time state "
        "off off off off on on off"
    ).split()
    families = (
        "rival_verb negation past correction negation rival_name past negation "
        "rival_name negation past quoted rival_name quoted rival_name negation "
        "state_word quoted correction rival_name"
    ).split()
    for i, case in enumerate(cases):
        voice, r = divmod(i, 160)
        item, profile = divmod(r, 4)
        pair = item % 20
        request = item < 20
        assert case["id"] == f"blind-0-{700 + 40 * voice + item}-{profile}"
        assert (case["voice_index"], case["item"], case["pair"]) == (voice, item, pair)
        assert case["voice"].split()[0] == ("Paulina", "Mónica", "Flo", "Rocko")[voice]
        assert case["profile"] == ("normal", "far", "brisk", "pause")[profile]
        assert case["rate"] == (164, 154, 169, 159)[voice] + (24 if profile == 2 else 0)
        assert case["pause_ms"] == (600 if profile == 3 else 0)
        assert case["request"] is request
        assert case["action"] is (request and pair not in (11, 12))
        assert case["expected"] == (plans[pair] if request else "none")
        assert case["category"] == ("request" if request else families[pair])
        assert case["room"] == "escritorio" and case["suite"] == "ma1"
        assert case["seed"] == 2026121620000 + 1000 * voice + 10 * pair + profile
        assert (
            case["onset"]
            == 40960 + (113 + 71 * voice + 277 * pair + 320 * profile) % 1280
        )
        if not request:
            positive = cases[i - 80]
            for k in ("pair", "voice", "profile", "rate", "seed", "onset"):
                assert case[k] == positive[k]
            assert case["text"] != positive["text"]
    assert cases[0]["text"] == "Nexa, apagá la luz."
    assert cases[80]["text"] == "Nexa, pagá la luz."
    assert cases[64]["text"] == "Nexa, apagad la luz."
    assert cases[144]["text"] == "Nexa, apagada la luz."


def test_plan_and_recipe_rechecked_before_first_case(tmp_path, monkeypatch):
    bad = tmp_path / "plan.md"
    bad.write_bytes(ma.DOC.read_bytes() + b" ")
    with monkeypatch.context() as patch:
        patch.setattr(ma, "DOC", bad)
        with pytest.raises(Invalid, match="ma1_plan"):
            next(ma.grid())
    monkeypatch.setattr(ma, "RECIPE", "0" * 64)
    with pytest.raises(Invalid, match="ma1_recipe"):
        next(ma.grid())


@pytest.mark.parametrize(
    "bad",
    [
        "| ",
        "| 0",
        "| 0 | off | Nexa, -o intruder | control | Nexa, nada. |",
        "| 0 | off | Nexa, apagá la luz. | control | Nexa, --help |",
    ],
)
def test_short_or_unsafe_table_is_rejected_before_recipe_use(
    tmp_path, monkeypatch, bad
):
    lines = ma.DOC.read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("| 0 |"))
    lines[first] = bad
    plan = tmp_path / "test.md"
    plan.write_text("\n".join(lines))
    monkeypatch.setattr(ma, "DOC", plan)
    monkeypatch.setattr(ma, "PROTOCOL", sha(plan.read_bytes()))
    with pytest.raises(Invalid, match=r"\Ama1_table\Z"):
        ma.recipe()


@pytest.mark.parametrize(
    "text",
    [", final", "-v, final", "Nexa", "Nexa, ", "Nexa,  ", "Nexa, -o", "Nexa,  --help"],
)
def test_validate_both_pause_parts_before_the_first_call(text):
    case = list(ma.grid())[3] | {"text": text}
    synth = Mock(return_value=signal(0.25))
    with pytest.raises(Invalid, match=r"\Ama1_table\Z"):
        ma.render(case, synth)
    synth.assert_not_called()


@pytest.mark.parametrize(
    "phrase",
    [
        "",
        "  ",
        "-o",
        "  --help",
        "[[rate 300]]",
        "a\x00b",
        "Nexa,\napagá.",
        "Nexa\tprendé",
    ],
)
def test_native_boundary_only_takes_nonempty_plain_text(tmp_path, phrase):
    ma.subprocess.run = Mock()
    with pytest.raises(Invalid, match=r"\Ama1_table\Z"):
        ma._synthesize(tmp_path, ma.VOICES[0][0], 164, phrase)
    ma.subprocess.run.assert_not_called()
    assert not list(tmp_path.iterdir())


def signal(value):
    # Quiet margins contain nonzero witnesses below the edge threshold.
    x = np.full(405, 0.001, dtype="<f4")
    x[13:382] = value
    x[13], x[381] = -value, value / 2
    x.flags.writeable = False
    return x


def test_pause_crops_both_edges_before_exactly_9600_zeros_and_normal_mix():
    case = list(ma.grid())[4 * 4 + 3]
    first, second = signal(0.125), signal(-0.25)
    synth = Mock(side_effect=[first, second])
    row, wav = ma.render(case, synth)
    assert synth.call_args_list == [
        call(case["voice"], 164, "Nexa"),
        call(case["voice"], 164, "apagame la luz, porfa."),
    ]
    source = np.concatenate([first[13:382], np.zeros(9600, "<f4"), second[13:382]])
    assert row["source_sha256"] == sha(source.tobytes())
    assert row["source_start"] == case["onset"]
    assert row["source_end"] == row["end"] == case["onset"] + 369 * 2 + 9600
    normal, expected = ma.ks._mix(case | {"profile": "normal"}, source)
    assert row == normal | {"profile": "pause"} and wav == expected
    assert np.any(np.frombuffer(wav, "<i2", offset=44).reshape(-1, 1280), axis=1).all()
    ma._row(case, row)


def test_one_active_sample_per_part_is_the_inclusive_lower_bound():
    case = list(ma.grid())[3]
    impulse = np.zeros(320, dtype="<f4")
    impulse[27] = 0.125
    row, _ = ma.render(case, Mock(return_value=impulse))
    assert row["end"] - row["source_start"] == 9602
    ma._row(case, row)


@pytest.mark.parametrize("p", [0, 1, 2])
def test_continuous_profiles_preserve_original_margins(p):
    case = list(ma.grid())[p]
    src = signal(0.125)
    synth = Mock(return_value=src)
    row, wav = ma.render(case, synth)
    synth.assert_called_once_with(case["voice"], case["rate"], case["text"])
    assert row["source_sha256"] == sha(src) and row["sha256"] == sha(wav)
    assert row["source_start"] == case["onset"] - 13
    assert row["source_end"] == row["source_start"] + 405
    assert row["end"] == row["source_start"] + 382
    tail = row["source_end"] + (137 * 16 if p in (1, 2) else 0)
    assert row["samples"] == ((tail + 1279) // 1280 + 66) * 1280
    ma._row(case, row)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("ok", None),
        ("stereo", "ma1_format"),
        ("rate", "ma1_format"),
        ("width", "ma1_format"),
        ("short", "ma1_format"),
        ("truncated", "ma1_samples"),
        ("zero", "hf2_empty"),
        ("missing", "ma1_native"),
    ],
)
def test_file_only_call_and_strict_mono_s16le(tmp_path, fault, reason):
    case = next(ma.grid())
    samples = np.resize(
        np.array([-8192, 4096], dtype="<i2"), 319 if fault == "short" else 320
    )
    if fault == "zero":
        samples.fill(0)

    def fake(command, **opts):
        dest = Path(command[2])
        assert dest.parent.parent == tmp_path and dest.name == "voice.wav"
        assert command == [
            "/usr/bin/say",
            "-o",
            str(dest),
            "--data-format=LEI16@16000",
            "-v",
            case["voice"],
            "-r",
            "164",
            case["text"],
        ]
        null = subprocess.DEVNULL
        assert opts == dict(
            check=True, timeout=25, stdin=null, stdout=null, stderr=null
        )
        if fault == "missing":
            return
        with wave.open(str(dest), "wb") as w:
            w.setnchannels(2 if fault == "stereo" else 1)
            w.setsampwidth(1 if fault == "width" else 2)
            w.setframerate(8000 if fault == "rate" else 16000)
            w.writeframes(samples.tobytes())
        if fault == "truncated":
            dest.write_bytes(dest.read_bytes()[:-1])

    ma.subprocess.run = Mock(side_effect=fake)
    args = tmp_path, case["voice"], case["rate"], case["text"]
    if reason:
        with pytest.raises(Invalid, match=reason):
            ma._synthesize(*args)
    else:
        pcm = ma._synthesize(*args)
        assert pcm.dtype == np.float32 and not pcm.flags.writeable
        np.testing.assert_array_equal(pcm, samples.astype("<f4") / 32768)
    ma.subprocess.run.assert_called_once()
    assert not list(tmp_path.iterdir())


def test_full_manifest_is_closed_ordered_and_binds_reused_sources():
    # Exercise all 640 rows without materializing 640 WAVs. Only seals are fake.
    rows = {}
    for case in ma.grid():
        onset = case["onset"]
        pause = case["profile"] == "pause"
        start = onset if pause else onset - 13
        end = onset + (9600 + 2 * 369 if pause else 369)
        stop = end if pause else end + 23
        slot = [case[k] for k in ("voice", "rate", "text", "pause_ms")]
        rows[case["id"]] = dict(
            case,
            source_start=start,
            source_end=stop,
            end=end,
            clipped=0,
            samples=ma.ks._samples(stop, case["profile"] in ("far", "brisk")),
            source_sha256=sha(encode(slot)),
            sha256=sha(case["id"].encode()),
        )
    ma.validate_grid(rows)
    first, far, *_ = rows
    missing = rows.copy()
    missing.pop(first)
    with pytest.raises(Invalid, match="ma1_count"):
        ma.validate_grid(missing)
    with pytest.raises(Invalid, match="ma1_order"):
        ma.validate_grid(dict(reversed(rows.items())))
    for patch, reason in [
        ({"sha256": rows[first]["sha256"]}, "ma1_duplicate"),
        ({"source_sha256": "f" * 64}, "ma1_source"),
        ({"end": rows[far]["end"] - 1}, "ma1_source"),
        ({"samples": rows[far]["samples"] + 1280}, "ma1_geometry"),
        ({"clipped": 1}, "ma1_geometry"),
        ({"clipped": False}, "ma1_row"),
        ({"action": 1}, "ma1_row"),
        ({"expected": "on"}, "ma1_row"),
        ({"extra": None}, "ma1_row"),
    ]:
        with pytest.raises(Invalid, match=reason):
            ma.validate_grid(rows | {far: rows[far] | patch})


@pytest.fixture
def mini(tmp_path, monkeypatch):
    # The first request and its paired control, each with all four profiles.
    cases = list(ma.grid())
    pair = cases[:4] + cases[80:84]

    def generated(root, voice, rate, phrase):
        data = signal(0.125).copy()
        witness = bytes.fromhex(sha(encode([voice, rate, phrase])))
        data[20:52] = np.frombuffer(witness, dtype="u1") / 2048
        data.flags.writeable = False
        return data

    monkeypatch.setattr(ma, "grid", lambda: iter(pair))
    monkeypatch.setattr(ma, "COUNT", 8)
    monkeypatch.setattr(ma, "_tool", Mock(return_value=("git", "code", ma.RECIPE)))
    monkeypatch.setattr(ma, "_synthesize", Mock(side_effect=generated))
    root = tmp_path.resolve()
    return root, root / "ma1-bank-a"


def test_two_clean_freezes_pair_exactly_and_verification_never_synthesizes(mini):
    root, a = mini
    b = root / "ma1-bank-b"
    pins = [ma.freeze(root, out) for out in (a, b)]
    assert pins[0] == pins[1]
    # One base synthesis for normal/far, another for brisk, and two parts
    # of pause. Only "Nexa" is shared by both texts within each run.
    counts = Counter(c.args[1:] for c in ma._synthesize.call_args_list)
    assert len(counts) == 7 and set(counts.values()) == {2}
    assert ma._tool.call_count == 4
    ma._tool.side_effect = ma._synthesize.side_effect = AssertionError("verify")
    rows, inventory = ma.verify(root, a, pins[0])
    assert ma.verify(root, b, pins[1]) == (rows, inventory)
    names = ["manifest.jsonl", *(key + ".wav" for key in rows)]
    assert len(names) == 9
    assert inventory == sha(
        b"".join(f"{sha((a / n).read_bytes())}  {n}\n".encode() for n in names)
    )
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes()
    with pytest.raises(Invalid, match="ma1_exists"):
        ma.freeze(root, a)


@pytest.fixture
def frozen(mini, monkeypatch):
    # Two genuine mixes suffice for the independent, resealed mutations.
    # Keep the ordinary row first and the cropped pause last.
    cases = list(ma.grid())
    monkeypatch.setattr(ma, "grid", lambda: iter((cases[0], cases[3])))
    monkeypatch.setattr(ma, "COUNT", 2)
    root, out = mini
    pin = ma.freeze(root, out)
    rows, _ = ma.verify(root, out, pin)
    return root, out, pin, list(rows.values())


def reseal(out, rows):
    raw = b"".join(map(encode, rows))
    (out / "manifest.jsonl").write_bytes(raw)
    return sha(raw)


@pytest.mark.parametrize("fault", ["prefix", "suffix", "only_one_active_sample"])
def test_resealed_pause_requires_two_nonempty_cropped_parts(frozen, fault):
    root, out, _, rows = frozen
    row = rows[-1]
    assert row["profile"] == "pause"
    if fault == "prefix":
        row["source_start"] -= 1
    elif fault == "suffix":
        row["end"] -= 1
    else:
        row["source_end"] = row["end"] = row["onset"] + 9601
        row["samples"] = ma.ks._samples(row["end"], False)
    with pytest.raises(Invalid, match=r"\Ama1_geometry\Z"):
        ma.verify(root, out, reseal(out, rows))


@pytest.mark.parametrize("fault", ["digital_gap", "positive_clip", "negative_clip"])
def test_resealed_wave_requires_nonempty_frames_and_no_clips(frozen, fault):
    root, out, _, rows = frozen
    row = rows[-1]
    path = out / (row["id"] + ".wav")
    pcm = np.frombuffer(path.read_bytes(), dtype="<i2", offset=44).copy()
    if fault == "digital_gap":
        pcm[1280:2560] = 0
    else:
        pcm[-1] = 32767 if fault == "positive_clip" else -32768
    wav = ma.io.to_wave(pcm.tobytes())
    path.write_bytes(wav)
    row["sha256"] = sha(wav)
    with pytest.raises(Invalid, match=r"\Ama1_wave\Z"):
        ma.verify(root, out, reseal(out, rows))


def test_silent_frame_check_uses_the_existing_aligned_grid(frozen):
    root, out, _, rows = frozen
    row = rows[-1]
    path = out / (row["id"] + ".wav")
    pcm = np.frombuffer(path.read_bytes(), dtype="<i2", offset=44).copy()
    pcm[640:1920] = 0
    pcm[639] = pcm[1920] = 1
    wav = ma.io.to_wave(pcm.tobytes())
    path.write_bytes(wav)
    row["sha256"] = sha(wav)
    ma.verify(root, out, reseal(out, rows))


@pytest.mark.parametrize("bad", [None, [], {}, {"id": []}, {"id": None}, {"id": ""}])
def test_invalid_grid_row_never_reaches_synthesis(mini, monkeypatch, bad):
    cases = list(ma.grid())
    cases[0] = bad
    monkeypatch.setattr(ma, "grid", lambda: iter(cases))
    with pytest.raises(Invalid, match=r"\Ama1_row\Z"):
        ma.freeze(*mini)
    ma._synthesize.assert_not_called()
    assert not mini[1].exists()


@pytest.mark.parametrize(
    "bad,reason", [([], "ma1_encoding"), ({}, "ma1_row"), ({"id": []}, "ma1_row")]
)
def test_malformed_manifest_row_fails_before_indexing(frozen, bad, reason):
    root, out, _, rows = frozen
    rows[-1] = bad
    with pytest.raises(Invalid, match=rf"\A{reason}\Z"):
        ma.verify(root, out, reseal(out, rows))


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("pin", "ma1_manifest"),
        ("extra", "ma1_files"),
        ("missing", "ma1_files"),
        ("changed", "ma1_wave"),
        ("header", "ma1_wave"),
        ("mode", "ks1_file"),
        ("encoding", "ma1_encoding"),
        ("duplicate", "ma1_count"),
    ],
)
def test_verification_binds_exact_inventory_bytes_and_modes(frozen, fault, reason):
    root, out, pin, rows = frozen
    wav = out / (rows[0]["id"] + ".wav")
    if fault == "pin":
        pin = "0" * 64
    elif fault == "extra":
        (out / "extra").touch()
    elif fault == "missing":
        wav.unlink()
    elif fault in ("changed", "header"):
        raw = bytearray(wav.read_bytes())
        raw[24 if fault == "header" else -1] ^= 1
        wav.write_bytes(raw)
        if fault == "header":
            rows[0]["sha256"] = sha(raw)
            pin = reseal(out, rows)
    elif fault == "mode":
        wav.chmod(0o644)
    elif fault == "encoding":
        path = out / "manifest.jsonl"
        raw = path.read_bytes().rstrip(b"\n")
        path.write_bytes(raw)
        pin = sha(raw)
    elif fault == "duplicate":
        rows[-1] = rows[0]
        pin = reseal(out, rows)
    with pytest.raises(Invalid, match=reason):
        ma.verify(root, out, pin)


def test_replacement_during_read_invalidates_snapshot(frozen, monkeypatch):
    root, out, pin, _ = frozen
    read = ma.ks._private

    def replace_manifest(path):
        data = read(path)
        if path.name == "manifest.jsonl":
            other = root / "copy"
            ma.io.publish(other, data)
            other.replace(path)
        return data

    monkeypatch.setattr(ma.ks, "_private", replace_manifest)
    with pytest.raises(Invalid, match="ma1_changed"):
        ma.verify(root, out, pin)


def test_drift_after_all_waves_leaves_no_manifest(mini):
    ma._tool.side_effect = ["before", "after"]
    with pytest.raises(Invalid, match="ma1_drift"):
        ma.freeze(*mini)
    assert len(list(mini[1].glob("*.wav"))) == 8
    assert not (mini[1] / "manifest.jsonl").exists()


@pytest.mark.parametrize("last", [False, True])
def test_late_collision_never_overwrites_or_claims_success(mini, monkeypatch, last):
    root, out = mini
    publish = ma.io.publish
    name = "manifest.jsonl" if last else next(ma.grid())["id"] + ".wav"

    def collision(path, raw):
        if path.name == name:
            assert len(list(out.glob("*.wav"))) == (8 if last else 0)
            publish(path, b"earlier writer")
        publish(path, raw)

    monkeypatch.setattr(ma.io, "publish", collision)
    with pytest.raises(FileExistsError):
        ma.freeze(root, out)
    assert (out / name).read_bytes() == b"earlier writer"
    assert (out / "manifest.jsonl").exists() is last


def test_cli_rejects_foreign_paths_and_dangling_marker_before_setup(mini, capsys):
    root, out = mini
    assert ma.main([str(root), str(root / "private-canary")]) == 1
    assert capsys.readouterr() == ("", "ma1_path\n")
    alias = root / "ma1-bank-b"
    alias.symlink_to(root / "private-canary")
    assert ma.main([str(root), str(alias)]) == 1
    assert capsys.readouterr() == ("", "ma1_path\n")
    assert alias.is_symlink() and not alias.exists()
    (root / ".git").symlink_to(root / "missing")
    assert ma.main([str(root), str(out)]) == 1
    assert capsys.readouterr() == ("", "ma1_marker\n")
    ma._tool.assert_not_called()
    ma._synthesize.assert_not_called()
    assert not out.exists()


@pytest.mark.parametrize(
    "failure,reason",
    [
        (Invalid("ma1_table"), "ma1_table"),
        (Invalid("ma1_platform"), "ma1_platform"),
        (Invalid("ma1_geometry"), "ma1_geometry"),
        (Invalid("ma1_wave: private-canary"), "ma1_failed"),
        (Invalid("ma1_marker\nprivate-canary"), "ma1_failed"),
        (Invalid("ma1_wave", "private-canary"), "ma1_failed"),
        (Invalid(["ma1_path"]), "ma1_failed"),
        (Invalid("ma1_unregistered"), "ma1_failed"),
        (ValueError("ma1_wave"), "ma1_failed"),
        (OSError("private-canary"), "ma1_failed"),
    ],
)
def test_cli_exposes_only_exact_known_preparation_errors(mini, capsys, failure, reason):
    ma._tool.side_effect = failure
    assert ma.main(list(map(str, mini))) == 1
    assert capsys.readouterr() == ("", reason + "\n")
    ma._synthesize.assert_not_called()
    assert not mini[1].exists()
