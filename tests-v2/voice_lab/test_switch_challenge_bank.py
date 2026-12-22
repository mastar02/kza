"""IN614. Synthetic doubles only, including Piper and the ONNX session."""

from collections import Counter
from itertools import product
import json
import stat

import numpy as np
import pytest

import delivery_group_coverage as scoring
import measure
import recognize
import switch_challenge_bank as bank
import test_addressed_bank as addressed
import test_endpoint_reserve as toy
from experiment import Invalid
from hybrid_run import encode, sha

lab = toy.lab
synthetic = addressed.synthetic
POSITIVE = (
    "Nexa, ¿cómo está la luz del escritorio, por favor?",
    "Nexa, ¿me decís cómo está la luz del escritorio?",
    "Nexa, prendé las luces del escritorio",
    "Nexa, apagá las luces del escritorio",
)
NEGATIVE = (
    "Nexa, no me digas cómo está la luz del escritorio, por favor",
    "Nexa, no me digas cómo está la luz del escritorio",
    "Nexa, no prendas las luces del escritorio",
    "Nexa, no apagues las luces del escritorio",
)


def test_grid_disjoint_voices_four_surface_forms_and_no_ambiguous_effects():
    assert sha(encode(bank.recipe())) == bank.RECIPE
    assert sha(encode(bank.ea.recipe())) == bank.ea.RECIPE
    cases = tuple(bank.grid())
    assert len(cases) == len({c["id"] for c in cases}) == 384
    assert len({c["text"] for c in cases}) == 24
    assert len({c["seed"] for c in cases}) == 4 * 4 * 4
    assert Counter(c["expected"] for c in cases) == dict(
        state=24, on=12, off=12, none=336
    )
    categories = "request negated cancelled quoted confusable omitted".split()
    voices = {"tune": set(), "holdout": set()}
    for case, (v, i, p) in zip(
        cases, product(range(4), range(24), range(4)), strict=True
    ):
        k, pair = divmod(i, 4)
        suffix = POSITIVE[pair].removeprefix("Nexa, ")
        assert (
            case["text"]
            == (
                POSITIVE[pair],
                NEGATIVE[pair],
                POSITIVE[pair] + (" No, cancelá." if pair < 2 else ", no, cancelá."),
                "En la tele se escucha " + POSITIVE[pair],
                ("Nexo, " if pair % 2 else "Nexia, ") + suffix,
                suffix,
            )[k]
        )
        assert case["category"] == categories[k]
        assert case["surface"] == ("in577_1", "in577_2", "in578_on", "in578_off")[pair]
        if k == 0:
            assert (
                " ".join(measure.words(case["text"]))
                == scoring._SURFACES[case["surface"]]
            )
        split = "tune" if v < 2 else "holdout"
        assert case["id"] == f"{split}-{60+v}-{i:03d}-{p}" and recognize.ID.fullmatch(
            case["id"]
        )
        assert (case["split"], case["voice_index"], case["item"], case["pair"]) == (
            split,
            v,
            i,
            pair,
        )
        assert (case["voice"], case["speaker"], case["length_scale"]) == bank.ea.VOICES[
            v
        ]
        assert case["profile"] == ("near", "far", "pause", "overlap")[p]
        assert case["pause_ms"] == (560 if p == 2 and k != 5 else 0)
        assert case["named"] is (k < 3)
        assert case["ambiguous"] is (p == 3)
        assert case["request"] is (k == 0 and p != 3)
        assert case["action"] is (k == 0 and p != 3 and pair >= 2)
        assert case["expected"] == (
            ("state", "state", "on", "off")[pair] if k == 0 and p != 3 else "none"
        )
        assert case["second_voice_index"] == ((1, 0, 3, 2)[v] if p == 3 else None)
        voices[split].add(case["voice"])
        if p == 3:
            voices[split].add(bank.ea.VOICES[case["second_voice_index"]][0])
    assert len(voices["tune"]) == len(voices["holdout"]) == 2
    assert voices["tune"].isdisjoint(voices["holdout"])


@pytest.fixture
def mini(synthetic, monkeypatch):
    # This isolated double normally returns <500 ms. The interruption must
    # span the 500 ms lead and overlap the first source in all four voices.
    original = toy.synth

    def render(index, text):
        raw = original(index, text)
        return np.tile(raw, 3) if text == bank.INTERRUPTION else raw

    monkeypatch.setattr(toy, "synth", render)
    monkeypatch.setattr(bank, "RECIPE", sha(encode(bank.recipe())))
    synthetic.out = synthetic.root / "in614-bank-a"
    return synthetic


def test_two_complete_generations_are_identical_and_reopen_without_piper(
    mini, monkeypatch, capsys
):
    root, out = mini.root, mini.out
    other = root / "in614-bank-b"
    pin = bank.freeze(root, out)
    assert mini.models == [bank.VOICES[v][0] for v in (1, 0, 0, 1, 3, 2, 2, 3)]
    assert set(mini.calls.values()) == {1}
    assert bank.main([str(root), str(other)]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert set(mini.calls.values()) == {2}
    monkeypatch.setattr(bank.ba, "_inputs", lambda *_: pytest.fail("opened voice"))
    monkeypatch.setattr(bank, "waves", lambda *_: pytest.fail("synthesized"))
    assert bank.main([str(root), str(other), "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    rows = bank.load(root, out, pin)
    assert list(rows) == [c["id"] for c in bank.grid()]
    assert len({r["sha256"] for r in rows.values()}) == 384
    assert sha((out / "manifest.jsonl").read_bytes()) == pin
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert len(list(out.iterdir())) == 385
    for f in out.iterdir():
        assert f.read_bytes() == (other / f.name).read_bytes()
        assert stat.S_IMODE(f.stat().st_mode) == 0o600 and f.stat().st_nlink == 1
    for key, row in rows.items():
        measure.check_case(key, row)
        pcm, hz = toy.soundfile_double(out / (key + ".wav"), "float32")
        assert hz == 16000 and len(pcm) == row["samples"]
        assert len(pcm) == ((row["end"] + 1279) // 1280 + 66) * 1280
        assert (row["prefix_end"] is not None) == bool(row["pause_ms"])
        assert (row["second_end"] is not None) == row["ambiguous"]
        if row["ambiguous"]:
            assert (
                row["second_onset"]
                == row["onset"] - 8000
                < row["onset"]
                < row["second_end"]
                <= len(pcm)
            )
    with pytest.raises(Invalid, match="in614_exists"):
        bank.freeze(root, out)


def test_paused_speech_retains_the_full_suffix_and_overlapping_negative(
    mini, monkeypatch
):
    paths = bank.ba._inputs(mini.root)[0]
    seen = []
    mix = bank.ba._mix

    def capture(case, speech, media):
        v = case["voice_index"]

        def piece(index, text):
            return bank.ea._piece(lambda s: toy.synth(index, s), text)

        if case["pause_ms"]:
            prefix, body = case["text"].split(", ", 1)
            expected = np.concatenate(
                [piece(v, prefix), np.zeros(8960), piece(v, body)]
            )
        else:
            expected = piece(v, case["text"])
        np.testing.assert_array_equal(speech, expected)
        if case["profile"] == "overlap":
            np.testing.assert_array_equal(media, piece(v ^ 1, bank.INTERRUPTION))
        else:
            assert media is None
        seen.append(case["id"])
        return mix(case, speech, media)

    monkeypatch.setattr(bank.ba, "_mix", capture)
    cases = [c for c in bank.grid() if c["voice_index"] == 2 and c["pair"] == 0]
    monkeypatch.setattr(bank, "grid", lambda: iter(cases))
    for (row, _), case in zip(bank.waves(paths), cases, strict=True):
        if case["pause_ms"]:
            assert row["body_onset"] - row["prefix_end"] == 8960
            assert row["prefix_end"] - row["onset"] == len(
                bank.ea._piece(
                    lambda s: toy.synth(2, s), case["text"].split(", ", 1)[0]
                )
            )
    assert seen == [c["id"] for c in cases]
    assert (
        mini.calls[2, "¿cómo está la luz del escritorio, por favor? No, cancelá."] == 1
    )


@pytest.mark.parametrize("n", [8000, 150000])
def test_media_that_ends_before_the_first_source_or_would_be_clipped_is_rejected(
    mini, n
):
    case = next(c for c in bank.grid() if c["ambiguous"])
    media = np.tile([0.04, -0.04], n // 2)
    with pytest.raises(Invalid, match="in614_overlap"):
        list(bank._voice([case], lambda s: toy.synth(0, s), media))


def test_resealed_changes_do_not_move_a_veto_voice_or_boundary(mini):
    root, out = mini.root, mini.out
    pin = bank.freeze(root, out)
    manifest = out / "manifest.jsonl"
    original = manifest.read_bytes().splitlines(keepends=True)
    rows = [json.loads(line) for line in original]
    with pytest.raises(Invalid, match="in614_pin"):
        bank.load(root, out, "0" * 64)

    def reject(lines, reason):
        raw = b"".join(lines)
        manifest.write_bytes(raw)
        with pytest.raises(Invalid, match=reason):
            bank.load(root, out, sha(raw))

    reject(original[:-1], "in614_count")
    reject([original[1], original[0], *original[2:]], "ba15_case")
    reject([original[0], *original[:-1]], "ba15_case")
    reject([b" " + original[0], *original[1:]], "in614_encoding")
    for index, change, reason in [
        (0, {"action": 0}, "ba15_case"),
        (0, {"expected": "room_on", "action": True}, "ba15_case"),
        (0, {"extra": False}, "ba15_case"),
        (0, {"text": POSITIVE[0].replace(", por favor", " por favor")}, "ba15_case"),
        (0, {"prefix_end": 0}, "in614_gap"),
        (0, {"second_onset": False}, "in614_overlap"),
        (0, {"split": "holdout"}, "ba15_case"),
        (1, {"sha256": rows[0]["sha256"]}, "in614_duplicate"),
        (2, {"body_onset": rows[2]["body_onset"] - 1}, "in614_gap"),
        (2, {"prefix_end": None}, "in614_gap"),
        (3, {"ambiguous": False}, "ba15_case"),
        (3, {"request": True, "expected": "state"}, "ba15_case"),
        (3, {"second_voice_index": 2}, "ba15_case"),
        (3, {"second_voice_index": True}, "ba15_case"),
        (3, {"second_onset": rows[3]["second_onset"] + 1}, "in614_overlap"),
        (3, {"second_end": rows[3]["samples"] + 1}, "in614_overlap"),
        (3, {"second_end": rows[3]["onset"]}, "in614_overlap"),
        (
            6,
            {
                "prefix_end": rows[6]["prefix_end"] + 1,
                "body_onset": rows[6]["body_onset"] + 1,
            },
            "in614_span",
        ),
        (7, {"second_end": rows[7]["second_end"] + 1}, "in614_span"),
    ]:
        changed = original.copy()
        changed[index] = encode(rows[index] | change)
        reject(changed, reason)
    manifest.write_bytes(b"".join(original))
    first = out / (rows[0]["id"] + ".wav")
    raw = first.read_bytes()
    first.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(Invalid, match="ba15_wav"):
        bank.verify(root, out, pin)
    first.unlink()
    first.symlink_to(rows[1]["id"] + ".wav")
    with pytest.raises(Invalid, match="in614_listing"):
        bank.verify(root, out, pin)


def test_reject_unsealed_recipe_missing_voice_and_partial_output(
    mini, monkeypatch, capsys
):
    root, out = mini.root, mini.out
    with monkeypatch.context() as patch:
        patch.setattr(bank, "INTERRUPTION", "Otra frase")
        with pytest.raises(Invalid, match="in614_recipe"):
            list(bank.grid())
    with pytest.raises(Invalid, match="in614_path"):
        bank.freeze(root, root / "ba15-bank-a")

    def abort(paths):
        yield next(original(paths))
        raise ValueError("do not disclose this synthetic failure")

    original = bank.waves
    monkeypatch.setattr(bank, "waves", abort)
    assert bank.main([str(root), str(out)]) == 1
    assert capsys.readouterr() == ("", "in614_bank_failed\n")
    assert {p.name for p in root.iterdir()} == {"assets"}
    before = mini.calls.copy()
    (root / "assets" / "voices" / (bank.VOICES[-1][0] + ".onnx")).unlink()
    assert bank.main([str(root), str(out)]) == 1
    assert capsys.readouterr() == ("", "in614_bank_failed\n")
    assert before == mini.calls and not out.exists()
