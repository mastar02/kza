"""VD60-U / VD61-U / LP134 / LP138 / PJ146. Numeric signals and the VD54-R receipt doubles only."""

from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import design_release as lab
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
from test_journey_join import server
from test_journey_onset import _batch
from test_prompt_reference import NEW
import test_voice_design_complete as original
import test_voice_design_metrics as numeric
import test_voice_design_outcomes as receipts
import voice_design_complete as complete
import voice_design_outcomes as vd

campaign = original.campaign
source = receipts.source
trial = receipts.trial
references = receipts.references
RECENT = ("66", "67", "68", "73", "75", "77", "78", "79", "81")
PJ87_VERSIONS = ("61", "134", "138", "65", *RECENT)
RECENT_PAIRS = tuple(permutations(RECENT, 2))


def _folder(root, i, version):
    old = original._folder(root, i)
    if original.BATCHES[i][0].startswith("b"):
        return root / old.name.replace("vd54r-main", "vd54r-safe" + version)
    return old


def _split(root, old, version):
    pins = old.copy()
    for i in range(5, 15):
        directory = _folder(root, i, version)
        shutil.copytree(original._folder(root, i), directory)
        idx = original._record(directory / "index.json")
        idx["binary"].update(lab.TARGETS[version])
        pins[i] = original._index(directory, idx)
    return pins


def _output(root, version):
    return root / f"vd54r-safe{version}-complete.json"


def _args(root, version, pins):
    return [str(root), "--version", version, "--pins", *pins]


def test_cli_versions_and_only_authenticated_b_observes_new_vocabulary(
    campaign, monkeypatch, capsys
):
    root, old = campaign
    before = deepcopy(complete.TARGETS)
    default = vd.analyze
    seen = []

    def observe(*args, oracle=None):
        seen.append(oracle)
        return default(*args)

    monkeypatch.setattr(vd, "analyze", observe)
    for version in ("60", *PJ87_VERSIONS):
        updated = version in PJ87_VERSIONS
        pins = _split(root, old, version)
        out = _output(root, version)
        argv = _args(root, version, pins)
        assert lab.main(argv) == 0
        raw = out.read_bytes()
        pin = sha(raw)
        assert capsys.readouterr() == (pin + "\n", "")
        assert original.CANARY.encode() not in raw
        data = original._record(out)
        assert data["schema"] == f"nexa-synthetic-vd{version}-recheck-v1"
        meta = data["comparison"]
        assert meta["historical"] and not meta["concurrent_abba"]
        assert meta["versions"] == dict(a="52", b=version)
        assert meta["prefixes"] == dict(a="vd54r-main", b="vd54r-safe" + version)
        assert meta["oracles"] == dict(a="FJ1", b="PJ87" if updated else "FJ1")
        assert ("prompt_reference.py" in meta["analyzer"]) == updated
        assert (
            data["producer"] == complete.PRODUCER and data["asr_sha256"] == complete.ASR
        )
        assert data["targets"] == dict(a=before["a"], b=lab.TARGETS[version])
        assert [p["sha256"] for p in data["pins"]] == pins
        assert data["synthetic_only"] and not data["production_authorized_by_report"]
        stamp = out.stat()
        assert stamp.st_mode & 0o777 == 0o600
        assert lab.main([*argv, "--verify", pin]) == 0
        assert capsys.readouterr() == (pin + "\n", "")
        expected = [
            lab._oracle61 if updated and arm[0] == "b" else None
            for arm, _ in original.BATCHES
        ]
        assert seen == expected * 2
        seen.clear()
        assert lab.main(argv) == 2
        assert lab.main([*argv, "--verify", pins[0]]) == 2
        assert capsys.readouterr() == ("", "VD60/61-U invalid\n" * 2)
        assert out.stat().st_ctime_ns == stamp.st_ctime_ns
    assert complete.TARGETS == before


def test_exact_synthetic_builds_and_reply_policies():
    assert lab.TARGETS.keys() == lab._ORACLES.keys() == {"60", *PJ87_VERSIONS}
    assert lab.TARGETS["138"] == dict(
        git="5a6aee49158b896b54dac5cdc4af841f3e0e1c26",
        sha256="d44320dd0fb886aa513df37f720bb5f74e1502959d847bd8a4a5380810dc1687",
    )
    assert lab.TARGETS["134"] == dict(
        git="609683445f465518d669a9d0d10b3ac6b3207590",
        sha256="b276eaa4f207612f559ac4d62bebb73fc42f96082f9be05ff5cc07b5519cc6bd",
    )


@pytest.mark.parametrize(
    ("version", "other"),
    [
        ("61", "60"),
        ("134", "61"),
        ("61", "134"),
        ("134", "60"),
        ("138", "134"),
        ("134", "138"),
        ("65", "138"),
        ("66", "65"),
        ("65", "66"),
        *RECENT_PAIRS,
    ],
)
@pytest.mark.parametrize(
    "bad", ["git", "sha256", "both", "left", "reverse", "block", "asr", "producer"]
)
def test_individually_valid_batches_cannot_mix_builds_sides_or_orders(
    campaign, version, other, bad, monkeypatch
):
    root, old = campaign
    pins = _split(root, old, version)
    default = vd.analyze
    monkeypatch.setattr(vd, "analyze", lambda *args, **kw: default(*args))
    i = 19 if bad == "left" else 14
    folder = _folder(root, i, version)
    idx = original._record(folder / "index.json")
    if bad in ("reverse", "block"):
        j = 9 if bad == "reverse" else 13
        swapped = _folder(root, j, version)
        scratch = root / "temp"
        folder.rename(scratch)
        swapped.rename(folder)
        scratch.rename(swapped)
        pins[i], pins[j] = pins[j], pins[i]
    else:
        if bad in ("git", "sha256"):
            idx["binary"][bad] = lab.TARGETS[other][bad]
        elif bad == "asr":
            path = folder / "asr.json"
            data = original._record(path)
            data["identity"]["default_beam"] = 2
            original._write(path, encode(data))
        elif bad == "producer":
            idx["source"]["git"] = "f" * 40
        else:
            idx["binary"].update(lab.TARGETS[version if bad == "left" else other])
        # Also keep the substituted left index distinct from B.
        idx["native"]["wall_ns"] += 1
        pins[i] = original._index(folder, idx)
    complete.runner.verified(root, folder, pins[i])
    with pytest.raises(Invalid, match="^vd54u_identity$"):
        lab.run(root, version, pins)
    assert not _output(root, version).exists()


@pytest.mark.parametrize(
    "version,other",
    [
        ("134", "61"),
        ("138", "134"),
        ("134", "138"),
        ("138", "65"),
        ("65", "138"),
        ("65", "66"),
        ("66", "65"),
        *RECENT_PAIRS,
    ],
)
def test_sealed_series_cannot_be_relabelled(campaign, version, other):
    root, old = campaign
    pins = _split(root, old, version)
    for i in range(5, 15):
        renamed = _folder(root, i, version).rename(_folder(root, i, other))
        _, _, index = complete.runner.verified(root, renamed, pins[i])
        assert lab.TARGETS[version].items() <= index["binary"].items()
    with pytest.raises(Invalid, match="^vd54u_identity$"):
        lab.run(root, other, pins)
    assert not _output(root, other).exists()


@pytest.mark.parametrize("version", RECENT)
def test_copied_control_receipt_cannot_replace_the_reverse_acquisition(
    campaign, version
):
    root, old = campaign
    pins = _split(root, old, version)
    forward = original.BATCHES.index(("bf", "control_a"))
    reverse = original.BATCHES.index(("br", "control_a"))
    copy = _folder(root, reverse, version)
    shutil.copytree(_folder(root, forward, version), copy, dirs_exist_ok=True)
    pins[reverse] = pins[forward]
    _, _, index = complete.runner.verified(root, copy, pins[reverse])
    assert index["options"]["order"] == "forward"
    with pytest.raises(Invalid, match="^vd54u_arguments$"):
        lab.run(root, version, pins)
    assert not _output(root, version).exists()


@pytest.mark.parametrize("version", RECENT)
def test_each_order_needs_its_own_index_seals(campaign, version, capsys):
    root, old = campaign
    pins = _split(root, old, version)
    first = original.BATCHES.index(("bf", "start"))
    reverse = original.BATCHES.index(("br", "start"))
    for i in (first, reverse):
        complete.runner.verified(root, _folder(root, i, version), pins[i])
    with pytest.raises(Invalid, match="^vd54u_arguments$"):
        lab.run(root, version, [*pins[:first], None, *pins[first + 1 :]])
    pins[first], pins[reverse] = pins[reverse], pins[first]
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.run(root, version, pins)
    assert lab.main(_args(root, version, pins)) == 2
    assert capsys.readouterr() == ("", "VD60/61-U invalid\n")
    assert not _output(root, version).exists()


def test_unassigned_target_has_no_default_reply_policy(monkeypatch, tmp_path):
    # The binary registry alone must never silently select FJ1.
    monkeypatch.setitem(lab.TARGETS, "999", dict(git="a" * 40, sha256="1" * 64))

    def unexpected(*args, **kwargs):
        pytest.fail("unassigned target reached comparison")

    monkeypatch.setattr(complete, "_sealed", unexpected)
    with pytest.raises(Invalid, match="^vd_release_version$"):
        lab.run(tmp_path, "999", [])


def test_cli_is_closed_to_target_and_version_overrides(campaign, capsys):
    root, old = campaign
    for version in (
        *map(int, PJ87_VERSIONS),
        True,
        None,
        "131",
        *("0" + version for version in PJ87_VERSIONS),
        "lp138",
        "58",
        "62",
        "64",
    ):
        with pytest.raises(Invalid, match="vd_release_version"):
            lab.run(root, version, old)
    for version in ("65", *RECENT):
        alias = "0" + version
        with pytest.raises(SystemExit) as err:
            lab.main(_args(root, alias, old))
        assert err.value.code == 2
    argv = _args(root, "60", old)
    for extra in (
        ["--version", "61"],
        ["--pins", *old],
        ["--verify", old[0], "--verify", old[1]],
    ):
        assert lab.main([*argv, *extra]) == 2
    for extra in (["--revision", "a" * 40], ["--pin", "a" * 64], ["--prefix", "other"]):
        with pytest.raises(SystemExit) as err:
            lab.main([*argv, *extra])
        assert err.value.code == 2
    assert not capsys.readouterr().out
    assert not _output(root, "60").exists()


def test_only_two_literals_change_for_every_position_and_initial():
    changed = []
    for i, src, order, view in vd._grid():
        case = vd._labels(i, src, order, view)
        for initial in vd.house.INITIALS:
            before = vd._oracle(case, initial)
            current = lab._oracle61(case, initial)
            assert vd._oracle(case, initial) == before
            if case["expected"] in NEW:
                assert current == dict(before, reply=NEW[case["expected"]])
                assert current != before
                changed.append(i)
            else:
                assert current == before
    assert len(set(changed)) == 24 and len(changed) == 96


@pytest.mark.parametrize("i", [20, 22, 100, 102, 421, 423])
def test_literal_required_no_old_shortened_or_swapped_guide(trial, references, i):
    root, _, _, cases = trial
    case = cases[vd.adapter.label(i)]
    rows, asr = receipts._rows(trial, references, i)
    row = rows[0]
    old = row["speech"][0]
    new = NEW[case["expected"]]
    other = next(s for s in NEW.values() if s != new)
    for text in (old, new, other, new[:-1]):
        row["speech"] = [text]
        before = deepcopy((rows, asr))
        [current] = lab._analyze61(root, cases, rows, asr)
        [prior] = vd.analyze(root, cases, rows, asr)
        assert before == (rows, asr)
        for item, expected in ((current, new), (prior, old)):
            complete.metrics._check(item, case)
            assert item["bits"]["success"] == (text == expected)
            assert item["bits"]["reply"] == (text == expected)
            assert ("reply_mismatch" in item["flags"]) == (text != expected)
            assert not item["posts"] and not item["bits"]["effect"]


def test_denied_correction_stays_closed_and_cannot_become_admitted(trial, references):
    root, _, _, cases = trial
    rows, asr = receipts._rows(trial, references, 100)
    [turn] = [e["body"]["value"] for e in rows[0]["events"] if e["event"] == "turn"]
    turn.update(reason="incomplete_light_correction", admitted=False)
    [item] = lab._analyze61(root, cases, rows, asr)
    assert item["code"] == "other" and not item["bits"]["success"]
    complete.metrics._check(item, item["case"])
    turn["admitted"] = True
    with pytest.raises(Invalid, match="vd61u_correction"):
        lab._analyze61(root, cases, rows, asr)


def _guide_batches(root, references, monkeypatch):
    """Keep the 20 original manifests and join actual synthetic ASR observations."""
    slots, cases, manifest = numeric._matrix()
    pins = original._campaign(root, slots, monkeypatch, original._silent_row)
    folder = root / "vd54-adapter" / "forward"
    lines = []
    for key, c in cases.items():
        original._write(folder / (key + ".wav"), to_wave(slots[c["slot"]][3]))
        lines.append(
            encode(
                {k: c[k] for k in ("schema", "id", "samples", "sha256")}
                | dict(split="blind")
            )
        )
    assert original._write(folder / "manifest.jsonl", b"".join(lines)) == manifest
    monkeypatch.setattr(vd, "_MANIFEST", manifest)
    monkeypatch.setattr(vd, "cases", lambda _: cases)
    for i, (arm, block) in enumerate(original.BATCHES):
        if block != "other":
            continue
        folder = original._folder(root, i)
        records, calls = [], []
        order = complete.runner.calendar(slots, original._options(arm, block))
        for cfg in order:
            c = cases[cfg["id"]]
            if c["expected"] not in NEW:
                records.append(dict(original._silent_row(cfg), schema=vd.house.SCHEMA))
                continue
            ref = references[c["goal"]]
            key = ref["id"]
            x = np.frombuffer(slots[c["slot"]][3], dtype="<i2").astype("<f4") / 32768
            [row], asr = _batch(
                ({key: dict(ref, samples=len(x))}, {key: x}),
                key,
                lo=30,
                hi=36,
                hyp=c["text"],
            )
            # Same responses for both builds. A permissive union of replies
            # or a leaked new oracle on A would erase the paired losses.
            if c["profile"] == "far":
                row["speech"] = [NEW[c["expected"]]]
            records.append(dict(row, case=cfg, schema=vd.house.SCHEMA))
            calls.extend(asr["calls"])
        assert len(calls) == 12
        identity = original._record(folder / "asr.json")["identity"]
        original._write(folder / "receipts.jsonl", b"".join(map(encode, records)))
        original._write(
            folder / "asr.json", encode(dict(server(*calls), identity=identity))
        )
        pins[i] = original._index(folder, original._record(folder / "index.json"))
    return pins


def test_full_paired_totals_do_not_hide_equal_gains_and_losses(
    tmp_path, references, monkeypatch
):
    from test_prompt_pair import _exposes_phrase, _phrases

    with TemporaryDirectory(dir=tmp_path.resolve()) as tmp:
        root = Path(tmp)
        old = _guide_batches(root, references, monkeypatch)
        texts = _phrases(c for _, c, _, _ in vd._grid())
        for version in ("60", *PJ87_VERSIONS):
            updated = version in PJ87_VERSIONS
            pins = _split(root, old, version)
            pin = lab.run(root, version, pins)
            out = _output(root, version)
            data = original._record(out)
            assert sha(encode(data)) == pin
            report = data["report"]
            assert report["population"]["distinct_pcm"] == 236
            assert report["population"]["truncated_slots"] == 8
            for arm, stats in report["arms"].items():
                requests = stats["requests"]
                assert requests["total"]["bits"]["success"] == 6
                expected = "far" if arm.startswith("b") and updated else "near"
                for key in ("near", "far"):
                    assert requests["by_profile"][key]["bits"]["success"] == (
                        6 if key == expected else 0
                    )
                assert stats["controls"]["total"]["bits"]["exposure"] == 0
            for pair, stats in report["pairs"].items():
                count = 6 if updated and pair in ("af_bf", "ar_br") else 0
                assert stats["requests"]["total"]["bits"]["success"] == dict(
                    before=6, after=6, gained=count, lost=count
                )
                assert stats["controls"]["total"]["changed"] == 0
            assert "blind-vd54" not in json.dumps(data, ensure_ascii=False)
            assert not _exposes_phrase(data, texts)
