"""Piso sintético, sin sintetizadores, reconocedores ni servicios externos."""

import json
import struct

import consensus as cs
import consensus_report as review
import consensus_room as room
import experiment as exp
import pytest
import recognize
import test_consensus as original

cli = original.cli
consensus_cli = original.consensus_cli
small = original.small


def test_reference_provenance_matches_the_full_frozen_derivation():
    # Recorded outside Git from all 468 files on Linux. Do not silently
    # invalidate the new bank by changing any of its signed generators.
    assert cs.sha(cs.encoded(room.metadata(*cs.FROZEN_V1))) == (
        "9efae0f85651923e9bd2b6937ba332102e0a7f6a47884ff7371e94120c9630a6"
    )


def output(tmp_path, name="tone"):
    base = tmp_path / name
    base.mkdir()
    return base / "consensus"


def render(small, destination):
    destination.mkdir()
    return room.derive(*small, destination)


@pytest.fixture
def derived(small, tmp_path):
    root = output(tmp_path)
    return root, render(small, root)


def test_bit_exact_parent_and_reproducible_nonzero_floor(small, derived, tmp_path):
    source, parent_pin = small
    root, pin = derived
    copy = output(tmp_path, "copy")
    assert render(small, copy) == pin != parent_pin
    assert all((copy / p.name).read_bytes() == p.read_bytes() for p in root.iterdir())
    original_rows, parent = exp.validate_bank(source, parent_pin)
    rows, identity = exp.validate_bank(root, pin)
    assert identity == {
        **parent,
        "variant": "room-tone-v1",
        "manifest_sha256": pin,
        "provenance_sha256": exp.digest(root / "provenance.json"),
        "parent_manifest_sha256": parent_pin,
        "parent_provenance_sha256": parent["provenance_sha256"],
    }
    assert list(original_rows) == list(rows)
    for key, row in rows.items():
        before = original_rows[key]
        assert row == {
            **before,
            "sha256": exp.digest(root / (key + ".wav")),
            "parent_wave_sha256": before["sha256"],
            "provenance_sha256": identity["provenance_sha256"],
            "variant": "room-tone-v1",
        }
        pcm = original.samples(root / (key + ".wav"))
        v1 = original.samples(source / (key + ".wav"))
        assert len(pcm) == len(v1) == row["samples"] * 2
        # Independent vector for the first group. The same seed has the
        # same floor, even across distinct sentences and pause lengths.
        assert struct.unpack("<16h", pcm[:32]) == (
            -11,
            15,
            -9,
            9,
            -13,
            11,
            -3,
            -3,
            -13,
            7,
            9,
            1,
            7,
            7,
            15,
            13,
        )
        pos = 0
        for part in row["parts"] + [{"start": row["samples"], "end": row["samples"]}]:
            start, end = part["start"] * 2, part["end"] * 2
            assert pcm[start:end] == v1[start:end]
            assert not any(v1[pos:start])
            levels = {n for (n,) in struct.iter_unpack("<h", pcm[pos:start])}
            assert levels <= set(range(-15, 16, 2))
            if start - pos >= 2560:
                assert levels == set(range(-15, 16, 2))
            pos = end


def test_inside_tts_even_a_full_digital_blank_is_immutable(small, tmp_path):
    # The fixture's subset is already active, but create a distinct v1
    # that deliberately contains speech-internal digital blanks.
    source, root = output(tmp_path, "blank"), output(tmp_path)
    source.mkdir()

    def synth(v):
        return lambda text: original.load(v)(text) + bytes(5120)

    parent_pin = cs.write_bank(source, original.meta(), synth)
    pin = render((source, parent_pin), root)
    rows, _ = cs.validate(root, pin)
    for key, row in rows.items():
        pcm = original.samples(root / (key + ".wav"))
        for part in row["parts"]:
            end = 2 * part["end"]
            assert not any(pcm[end - 5120 : end])
        assert any(pcm[end : end + 2560])


def test_only_the_exact_frozen_pair_accepts_the_legacy_generator(
    small, tmp_path, monkeypatch
):
    metadata = original.meta()
    metadata["sources"]["consensus.py"] = cs.FROZEN_GENERATOR
    source = output(tmp_path, "historical")
    source.mkdir()
    pin = cs.write_bank(source, metadata, original.load)
    stamp = exp.digest(source / "provenance.json")
    for invalid in [(pin, "f" * 64), ("f" * 64, stamp)]:
        monkeypatch.setattr(cs, "FROZEN_V1", invalid)
        with pytest.raises(exp.Invalid, match="invalid_provenance"):
            cs.validate(source, pin)
    monkeypatch.setattr(cs, "FROZEN_V1", (pin, stamp))
    dest = output(tmp_path)
    new_pin = render((source, pin), dest)
    assert cs.validate(dest, new_pin)[1]["parent_manifest_sha256"] == pin
    assert cs.validate(*small)[1]["manifest_sha256"] == small[1]


@pytest.mark.parametrize(
    "fault",
    [
        "intro",
        "gap",
        "tail",
        "zero_frame",
        "header",
        "part",
        "label",
        "parent_wave",
        "variant",
        "extra_field",
        "manifest_spacing",
        "seed",
        "pair",
        "mix_parent_row",
        "parent_manifest",
        "parent_provenance",
        "historical_pin",
        "historical_stamp",
        "floor_recipe",
        "code",
        "extra_meta",
        "provenance_spacing",
        "duplicate_field",
        "no_variant",
        "synthetic",
        "symlink",
        "inventory",
    ],
)
def test_rehashing_mutations_is_insufficient(small, derived, fault):
    root, _ = derived
    provenance, manifest = root / "provenance.json", root / "manifest.jsonl"
    rows = recognize.indexed(manifest)
    meta = exp.read_json(provenance)
    row = next(r for r in rows.values() if r["family"] == "quote_before")
    path = root / (row["id"] + ".wav")
    if fault in {"intro", "gap", "tail", "zero_frame", "header", "part"}:
        wav = bytearray(path.read_bytes())
        head = len(wav) - 2 * row["samples"]
        if fault == "zero_frame":
            wav[head : head + 2560] = bytes(2560)
        else:
            offset = {
                "intro": head,
                "gap": head + 2 * row["parts"][0]["end"],
                "tail": len(wav) - 1,
                "header": 28,
                "part": head + 2 * row["onset"],
            }[fault]
            wav[offset] ^= 2
        path.write_bytes(wav)
        row["sha256"] = cs.sha(wav)
    elif fault == "label":
        row.update(action=True, request=True, expected="on")
    elif fault == "parent_wave":
        row["parent_wave_sha256"] = row["sha256"]
    elif fault == "variant":
        row["variant"] = "other"
    elif fault == "extra_field":
        row["source"] = "fake"
    elif fault == "seed":
        row["seed"] += 1
    elif fault == "pair":
        row["paired_id"] = row["id"]
    elif fault == "mix_parent_row":
        path.write_bytes((small[0] / path.name).read_bytes())
        rows[row["id"]] = recognize.indexed(small[0] / manifest.name)[row["id"]]
    elif fault == "parent_manifest":
        meta["parent_manifest_sha256"] = "1" * 64
    elif fault == "parent_provenance":
        meta["parent_provenance_sha256"] = "1" * 64
    elif fault == "historical_pin":
        meta["parent_manifest_sha256"] = cs.FROZEN_V1[0]
    elif fault == "historical_stamp":
        meta["parent_provenance_sha256"] = cs.FROZEN_V1[1]
    elif fault == "floor_recipe":
        meta["floor"]["mask"] = "all"
    elif fault == "code":
        meta["sources"]["consensus_room.py"] = "1" * 64
    elif fault == "extra_meta":
        meta["other"] = True
    elif fault == "no_variant":
        del meta["variant"]
    elif fault == "synthetic":
        meta["synthetic_only"] = 1
    elif fault == "symlink":
        moved = path.rename(root.parent / "moved.wav")
        path.symlink_to(moved)
    elif fault == "inventory":
        (root / "unexpected.wav").write_bytes(b"")
    raw = cs.encoded(meta)
    if fault == "provenance_spacing":
        raw = b" " + raw
    if fault == "duplicate_field":
        raw = b'{"synthetic_only": false, ' + raw[1:]
    provenance.write_bytes(raw)
    for descriptor in rows.values():
        descriptor["provenance_sha256"] = cs.sha(raw)
    prefix = b" " if fault == "manifest_spacing" else b""
    manifest.write_bytes(prefix + b"".join(map(cs.encoded, rows.values())))
    with pytest.raises((exp.Invalid, KeyError)):
        exp.validate_bank(root, exp.digest(manifest))


def test_unshared_replacement_tts_cannot_forge_the_parent(small, derived):
    source, parent_pin = small
    root, _ = derived
    manifest = root / "manifest.jsonl"
    rows = recognize.indexed(manifest)
    script = next(s for s in cs.grid() if s.family == "competitor")
    stamp = exp.digest(source / "provenance.json")
    fake, wav = cs.assemble(script, [original.load(0)("changed voice")], stamp)
    meta = room.metadata(parent_pin, stamp)
    recipe = room.Recipe(meta, cs.encoded(meta))
    # Every local descriptor and WAV agrees. Only reconstructing the full
    # original inventory catches this replacement of a unique utterance.
    rows[script.id], data = recipe.apply(fake, wav)
    (root / (script.id + ".wav")).write_bytes(data)
    manifest.write_bytes(b"".join(map(cs.encoded, rows.values())))
    with pytest.raises(exp.Invalid, match="parent_manifest"):
        cs.validate(root, exp.digest(manifest))


def test_no_rederivation_or_pin_substitution(small, derived, tmp_path):
    for root, pin in [(small[0], derived[1]), (derived[0], small[1])]:
        with pytest.raises(exp.Invalid, match="consensus_sha256"):
            exp.validate_bank(root, pin)
    with pytest.raises(exp.Invalid, match="original_consensus_required"):
        render(derived, output(tmp_path, "again"))
    with pytest.raises(exp.Invalid, match="incomplete_grid"):
        exp.validate_bank(derived[0])


def test_cli_private_new_output_and_no_publish_on_invalid_source(
    small, tmp_path, capsys
):
    source, pin = small
    root = output(tmp_path)
    args = [str(source), str(root), "--consensus-sha256", pin]
    assert room.main(args) == 0
    info = json.loads(capsys.readouterr().out)
    assert cs.validate(root, info["manifest_sha256"])[1] == info
    assert root.stat().st_mode & 0o777 == 0o700
    assert all(not p.stat().st_mode & 0o077 for p in root.iterdir())
    assert room.main(args) == 2
    assert not capsys.readouterr().out
    bad = output(tmp_path, "bad")
    args[1], args[-1] = str(bad), "1" * 64
    assert room.main(args) == 2
    assert capsys.readouterr() == ("", "consensus_sha256\n")
    assert not list(bad.iterdir())
    assert cs.validate(source, pin)[1]["manifest_sha256"] == pin


def test_native_mock_and_side_report_bind_the_same_derived_bank(
    consensus_cli, tmp_path
):
    runner, pin = consensus_cli
    parent = runner.bank
    runner.bank = output(tmp_path)
    new_pin = render((parent, pin), runner.bank)
    runner.run("--consensus-sha256", pin, name="wrong", code=2)
    assert not runner.calls
    run = runner.run("--consensus-sha256", new_pin, name="room", code=3)
    index = runner.root / "room/run.json"
    observed = review.build(runner.bank, new_pin, index, exp.digest(index))
    assert observed["bank"] == run["bank"] == cs.validate(runner.bank, new_pin)[1]
    assert observed["totals"]["control_effect"] == 6
    assert not observed["production_authorized_by_report"]
    with pytest.raises(exp.Invalid, match="invalid_frozen_reference"):
        review.build(parent, pin, index, exp.digest(index))
