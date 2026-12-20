"""VD58-U. Mixed historical and later synthetic records, no binary or model."""

from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
import test_voice_design_complete as historical
import test_voice_design_metrics as numeric
import voice_design_complete as complete
import voice_design_journey as runner
import voice_design_recheck as recheck

REVISION = "7" * 40
BINARY = "e" * 64
OUTPUT = "vd54r-safe58-complete.json"
campaign = historical.campaign


def _folder(root, i):
    old = historical._folder(root, i)
    if 5 <= i < 15:
        return root / old.name.replace("vd54r-main", "vd54r-safe58")
    return old


def _split(root, original):
    """Keep the old B directories present as decoys throughout revalidation."""
    pins = original.copy()
    for i in range(5, 15):
        folder = _folder(root, i)
        shutil.copytree(historical._folder(root, i), folder)
        index = historical._record(folder / "index.json")
        index["binary"].update(git=REVISION, sha256=BINARY)
        pins[i] = historical._index(folder, index)
    return pins


def _args(root, pins):
    return [str(root), "--revision", REVISION, "--pin", BINARY, "--pins", *pins]


def test_cli_seals_both_generations_and_preserves_old_replay(campaign, capsys):
    root, old = campaign
    original = deepcopy(complete.TARGETS)
    pins = _split(root, old)
    before = set(root.iterdir())
    argv = _args(root, pins)
    assert recheck.main(argv) == 0
    out = root / OUTPUT
    assert set(root.iterdir()) == before | {out}
    raw = out.read_bytes()
    digest = sha(raw)
    stamp = out.stat()
    assert capsys.readouterr() == (digest + "\n", "")
    assert stamp.st_mode & 0o777 == 0o600
    data = historical._record(out)
    assert encode(data) == raw
    assert historical.CANARY.encode() not in raw and b"blind-vd54" not in raw
    assert data["schema"] == "nexa-synthetic-vd58-recheck-v1"
    assert data["comparison"] == dict(
        historical=True,
        concurrent_abba=False,
        prefixes=dict(a="vd54r-main", b="vd54r-safe58"),
    )
    assert data["targets"] == dict(a=original["a"], b=dict(git=REVISION, sha256=BINARY))
    assert data["pins"] == [
        dict(arm=a, block=b, sha256=p)
        for (a, b), p in zip(historical.BATCHES, pins, strict=True)
    ]
    assert data["producer"] == complete.PRODUCER
    assert data["asr_sha256"] == complete.ASR
    assert data["profile"] == dict(scene="solo", model="silent", fault="none")
    assert data["synthetic_only"] and not data["independent_validation"]
    assert not data["production_authorized_by_report"]
    assert recheck.main([*argv, "--verify", digest]) == 0
    assert capsys.readouterr() == (digest + "\n", "")
    assert recheck.main(argv) == 2
    assert recheck.main([*argv, "--verify", pins[0]]) == 2
    assert capsys.readouterr() == ("", "VD58-U invalid\n" * 2)
    assert out.stat().st_ctime_ns == stamp.st_ctime_ns and out.read_bytes() == raw
    assert complete.TARGETS == original
    complete.complete(root, historical.PREFIX, old)
    prior = historical._record(root / historical.OUTPUT)
    assert prior["targets"] == original and "comparison" not in prior
    assert prior["schema"] == "nexa-synthetic-vd54-complete-v1"
    expected = data.copy()
    del expected["comparison"]
    expected.update(
        schema=prior["schema"],
        targets=original,
        pins=[dict(r, sha256=p) for r, p in zip(data["pins"], old, strict=True)],
    )
    assert prior == expected


@pytest.fixture
def scratch(tmp_path):
    # Remove the generated numeric ramps with the test, even on failure.
    with TemporaryDirectory(dir=tmp_path.resolve()) as tmp:
        yield Path(tmp)


def test_rebuild_real_scores_preserves_scopes_gaps_and_all_pairs(scratch, monkeypatch):
    # Fixture supplies synthetic cases and numeric ramps. Keep the calendar,
    # receipt join, scoring of no-detection trials and paired metrics intact.
    root = scratch
    slots, cases, manifest = numeric._matrix()
    old = historical._campaign(root, slots, monkeypatch, historical._silent_row)
    pins = _split(root, old)
    folder = root / "vd54-adapter" / "forward"
    lines = []
    for k, c in cases.items():
        historical._write(folder / (k + ".wav"), to_wave(slots[c["slot"]][3]))
        lines.append(
            encode(
                dict(
                    schema=c["schema"],
                    id=k,
                    split="blind",
                    samples=c["samples"],
                    sha256=c["sha256"],
                )
            )
        )
    assert historical._write(folder / "manifest.jsonl", b"".join(lines)) == manifest
    monkeypatch.setattr(complete.outcomes, "_MANIFEST", manifest)
    monkeypatch.setattr(complete.outcomes, "cases", lambda _: cases)
    pin = recheck.recheck(root, REVISION, BINARY, pins)
    out = root / OUTPUT
    data = historical._record(out)
    assert sha(encode(data)) == pin
    report = data["report"]
    for k, v in complete.journey_score._SCOPES.items():
        assert data[k] is report[k] is v
    assert report["population"]["truncated_slots"] == 8
    assert report["population"]["distinct_pcm"] == 236
    assert set(report["arms"]) == {"af", "bf", "br", "ar"}
    assert set(report["pairs"]) == {"af_bf", "ar_br", "af_ar", "bf_br"}
    for arm in report["arms"].values():
        assert arm["requests"]["total"]["first"] == {"no_detection": 118}
        assert arm["controls"]["total"]["first"] == {"control": 118}
    for pair in report["pairs"].values():
        assert pair["requests"]["total"]["n"] == pair["controls"]["total"]["n"] == 118
    # A new external checksum cannot license removing missed cases.
    del report["arms"]["br"]["requests"]["total"]["first"]
    forged = historical._write(out, encode(data))
    with pytest.raises(Invalid, match="vd54u_report"):
        recheck.recheck(root, REVISION, BINARY, pins, forged)
    assert sha(out.read_bytes()) == forged


@pytest.mark.parametrize(
    "field,value",
    [
        ("revision", complete.TARGETS["a"]["git"]),
        ("revision", complete.TARGETS["b"]["git"]),
        ("pin", complete.TARGETS["a"]["sha256"]),
        ("pin", complete.TARGETS["b"]["sha256"]),
        ("revision", "a" * 39),
        ("pin", "F" * 64),
        ("revision", False),
        ("pin", None),
    ],
)
def test_each_candidate_identity_must_be_new_and_exact(tmp_path, field, value):
    args = dict(revision=REVISION, pin=BINARY)
    args[field] = value
    with pytest.raises(Invalid, match="vd58u_target"):
        recheck.recheck(tmp_path, **args, pins=[])


@pytest.mark.parametrize("a,b", [(0, 5), (10, 15), (0, 15), (5, 10), (8, 9)])
def test_resealed_valid_swapped_targets_orders_or_blocks_rejected(campaign, a, b):
    root, old = campaign
    pins = _split(root, old)
    f, g = _folder(root, a), _folder(root, b)
    scratch = root / "swap"
    f.rename(scratch)
    g.rename(f)
    scratch.rename(g)
    pins[a], pins[b] = pins[b], pins[a]
    # Each batch in isolation is a well-formed VD54-R replay.
    for i in (a, b):
        runner.verified(root, _folder(root, i), pins[i])
    with pytest.raises(Invalid, match="vd54u_identity"):
        recheck.recheck(root, REVISION, BINARY, pins)
    assert not (root / OUTPUT).exists()


@pytest.mark.parametrize(
    "bad",
    [
        "asr",
        "source",
        "driver",
        "old_binary",
        "wrong_git",
        "new_path",
        "missing_scope",
        "removed_row",
        "old_pins",
        "duplicate",
    ],
)
def test_no_substitution_even_under_new_index_pins(campaign, bad):
    root, old = campaign
    pins = _split(root, old)
    # Last candidate batch, after both directions have been seen.
    i = 14
    folder = _folder(root, i)
    index = historical._record(folder / "index.json")
    if bad == "asr":
        path = folder / "asr.json"
        data = historical._record(path)
        data["identity"]["default_beam"] = 2
        historical._write(path, encode(data))
    elif bad == "source":
        index["source"]["git"] = "f" * 40
    elif bad == "driver":
        index["driver"]["voice_design_journey.py"] = "b" * 64
    elif bad == "old_binary":
        index["binary"]["sha256"] = complete.TARGETS["b"]["sha256"]
    elif bad == "wrong_git":
        index["binary"]["git"] = "d" * 40
    elif bad == "new_path":
        index["binary"]["path"] = "target/release/deps/voice_lab-" + "b" * 16
    elif bad == "missing_scope":
        del index["physical_actions_measured"]
    elif bad == "removed_row":
        path = folder / "receipts.jsonl"
        historical._write(path, path.read_bytes().split(b"\n", 1)[1])
    pins[i] = historical._index(folder, index)
    if bad == "old_pins":
        pins = old
    if bad == "duplicate":
        pins[-1] = pins[0]
    with pytest.raises(Invalid):
        recheck.recheck(root, REVISION, BINARY, pins)
    assert not (root / OUTPUT).exists()


@pytest.mark.parametrize("bad", ["scope", "comparison", "pin", "missing", "link"])
def test_verify_reconstructs_without_repairing_changed_evidence(campaign, bad):
    root, old = campaign
    pins = _split(root, old)
    digest = recheck.recheck(root, REVISION, BINARY, pins)
    out = root / OUTPUT
    if bad in ("missing", "link"):
        target = _folder(root, 0) / "receipts.jsonl"
        moved = target.rename(root / "moved")
        if bad == "link":
            target.symlink_to(moved)
    else:
        data = historical._record(out)
        if bad == "scope":
            del data["independent_validation"]
        elif bad == "comparison":
            data["comparison"]["concurrent_abba"] = True
        else:
            data["pins"][0]["sha256"] = pins[5]
        digest = historical._write(out, encode(data))
    with pytest.raises(Invalid):
        recheck.recheck(root, REVISION, BINARY, pins, digest)
    assert sha(out.read_bytes()) == digest


@pytest.mark.parametrize("i", [0, 14, 19])
def test_late_replacement_even_with_identical_content_blocks_both_sides(
    campaign, monkeypatch, i
):
    root, old = campaign
    pins = _split(root, old)
    original = complete.metrics.report

    def changing(*args):
        report = original(*args)
        path = _folder(root, i) / "index.json"
        replacement = root / "replacement"
        historical._write(replacement, path.read_bytes())
        replacement.replace(path)
        return report

    monkeypatch.setattr(complete.metrics, "report", changing)
    with pytest.raises(Invalid, match="vd54u_changed"):
        recheck.recheck(root, REVISION, BINARY, pins)
    assert not (root / OUTPUT).exists()


def test_missing_candidate_must_not_reuse_the_older_b(campaign):
    root, old = campaign
    pins = _split(root, old)
    _folder(root, 5).rename(root / "unused")
    pins[5] = old[5]
    with pytest.raises(Invalid):
        recheck.recheck(root, REVISION, BINARY, pins)
    assert not (root / OUTPUT).exists()


def test_bad_cli_arguments_never_echo_input_or_write_output(campaign, capsys):
    root, old = campaign
    args = _args(root, _split(root, old))
    for option in ("--revision", "--pin"):
        assert recheck.main(args + [option, historical.CANARY]) == 2
    assert recheck.main(args + ["--pins", *old]) == 2
    assert recheck.main(args + ["--verify", BINARY, "--verify", BINARY]) == 2
    assert capsys.readouterr() == ("", "VD58-U invalid\n" * 4)
    with pytest.raises(SystemExit) as err:
        recheck.main(args[:-1])
    assert err.value.code == 2 and old[0] not in capsys.readouterr().err
    assert not (root / OUTPUT).exists()
