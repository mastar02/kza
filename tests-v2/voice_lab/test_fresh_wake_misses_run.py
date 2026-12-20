"""WT129-U. Sparse synthetic signals through both historical readers."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from experiment import Invalid
import fresh_wake_misses_run as lab
from hybrid_run import encode, sha
from test_onset_evidence import _vd86


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic").resolve()
    baseline, activity = _vd86(root)
    pin = lab.onset.evaluate(root, "vd86", baseline, activity)
    return root, pin, baseline, activity


@pytest.fixture
def case(source, tmp_path, monkeypatch):
    template, pin, _, _ = source
    root = tmp_path.resolve()
    shutil.copytree(template, root, dirs_exist_ok=True)
    # Replace only the external FT97 seal for this entirely invented fixture.
    monkeypatch.setattr(lab, "FT97_PIN", pin)
    return root, pin


def test_real_pin_is_exclusive_even_for_a_valid_alternative_receipt(source):
    root, pin, *_ = source
    assert (
        lab.FT97_PIN
        == "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253"
    )
    with pytest.raises(Invalid, match="^wt129_pin$"):
        lab.evaluate(root, pin)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.evaluate(root, lab.FT97_PIN)
    assert not (root / lab.OUT).exists()


def test_cli_round_trip_rebuilds_both_orders_and_writes_only_aggregates(
    case, source, monkeypatch, capsys
):
    root, pin = case
    _, _, baseline, activities = source
    calls = []
    real = lab.onset.verified

    def checked(path, suite, seal, activity, *, verify):
        assert (path, suite, seal, activity, verify) == (
            root,
            "vd86",
            baseline,
            activities,
            pin,
        )
        calls.append(suite)
        return real(path, suite, seal, activity, verify=verify)

    monkeypatch.setattr(lab.onset, "verified", checked)
    before = {f.name for f in root.iterdir()}
    args = [str(root), pin]
    assert lab.main(args) == 0
    out = root / "wt129-vd86"
    assert {f.name for f in root.iterdir()} == before | {out.name}
    raw = lab.store.locked(out / "summary.json")
    seal = sha(raw)
    assert capsys.readouterr() == (seal + "\n", "")
    stamp = lab.bank._snapshot(out)
    assert stamp[1].keys() == {"summary.json"}
    data = json.loads(raw)
    assert raw == encode(data) and len(raw) < 2**20
    assert data["schema"] == "nexa-synthetic-wt129-v1"
    assert data["ft97"] == pin and data["vd86"] == baseline
    assert data["activity"] == dict(forward=activities[0], reverse=activities[1])
    assert data["source"] == lab._source()
    assert data["source"]["python"] == list(sys.version_info[:3])
    assert data["source"]["numpy"] == np.__version__
    assert data["source"]["files"]["fresh_wake_misses_run"] == sha(
        Path(lab.__file__).read_bytes()
    )
    assert data["source"]["files"]["fresh_wake_misses"] == lab.METRIC
    assert data["source"]["plan_sha256"] == lab.PLAN
    assert data["binary_identity_verified"] is False
    assert all(data[k] is data["result"][k] is flag for k, flag in lab.FLAGS.items())
    assert data["executables_declared_by_launcher"] == dict(
        vd86=dict(revision=lab.onset.fresh.REVISION, sha256=lab.onset.fresh.BINARY),
        ft97=dict(revision=lab.onset.prefix.TARGET, sha256=lab.onset.prefix.BINARY),
    )
    g = data["result"]["groups"]
    assert g["all"]["slots"] == 1536
    assert g["all"]["stages"] == dict(
        unavailable=1529,
        no_crossing=7,
        crossing_no_detection=0,
        detected_no_publication=0,
        published=0,
    )
    assert g["off_literal"]["slots"] == 24
    assert g["requests"]["slots"] == g["controls"]["slots"] == 768
    assert all(
        s not in raw
        for s in (
            str(root).encode(),
            b"vd86-v0-",
            b"blind-vd86-",
            b"opportunity_positions",
            b"eligible_positions",
            b"absolute path",
            b"shadow",
            b'"text"',
        )
    )
    monkeypatch.setattr(
        lab.store, "store_new", lambda *_: pytest.fail("unexpected write")
    )
    monkeypatch.setattr(sys, "argv", ["program", *args, "--verify", seal])
    assert lab.main() == 0 and capsys.readouterr() == (seal + "\n", "")
    assert calls == ["vd86", "vd86"] and lab.bank._snapshot(out) == stamp
    with pytest.raises(Invalid, match="^wt129_exists$"):
        lab.evaluate(*case)
    assert lab.bank._snapshot(out) == stamp


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["redacted"],
        ["redacted", "x" * 64],
        ["redacted", "0" * 64, "--ver", "0" * 64],
        ["redacted", "0" * 64, "--verify"],
        ["redacted", "0" * 64, "--verify", "0" * 64, "--verify", "0" * 64],
        ["redacted", "0" * 64, "--verify", "redacted", "extra"],
    ],
)
def test_bad_cli_is_opaque(args, capsys):
    assert lab.main(args) == 2
    assert capsys.readouterr() == ("", "WT129-U invalid\n")


@pytest.mark.parametrize(
    "relative",
    [
        "ft97-vd86/summary.json",
        "vd86-measure/summary.json",
        "rc97v1/vd86-adapter-forward.jsonl",
        "rc97v1/vd86-adapter-reverse.jsonl",
        "vd86-capture/forward.jsonl",
        "vd86-capture/reverse.jsonl",
        "vd86-capture/build",
        "rc97v1/build",
    ],
)
def test_missing_or_altered_input_in_either_direction(case, relative, capsys):
    root, pin = case
    path = root / relative
    assert path.is_file()
    if relative.endswith(("reverse.jsonl", "build")):
        path.unlink()
    else:
        path.write_bytes(b"synthetic-sentinel")
    assert lab.main([str(root), pin]) == 2
    assert capsys.readouterr() == ("", "WT129-U invalid\n")
    assert not (root / lab.OUT).exists()


@pytest.mark.parametrize("edit", ["swap", "omit", "addition", "flag", "digest"])
def test_even_resealed_ft97_needs_the_exact_proof(case, monkeypatch, edit):
    root, _ = case
    path = root / "ft97-vd86/summary.json"
    data = json.loads(path.read_bytes())
    activity = data["activity"]
    a, b = activity
    if edit == "swap":
        activity[a], activity[b] = activity[b], activity[a]
    elif edit == "omit":
        del activity[b]
    elif edit == "addition":
        activity["extra.jsonl"] = activity[a]
    elif edit == "flag":
        data["production_authorized_by_report"] = True
    else:
        data["seal"] = "not-a-pin"
    raw = encode(data)
    path.write_bytes(raw)
    pin = sha(raw)
    monkeypatch.setattr(lab, "FT97_PIN", pin)
    with pytest.raises(Invalid):
        lab.evaluate(root, pin)
    assert not (root / lab.OUT).exists()


def test_verify_never_creates_or_accepts_resealed_or_stale_output(case, capsys):
    root, pin = case
    out = root / lab.OUT
    with pytest.raises(Invalid):
        lab.evaluate(*case, verify="0" * 64)
    assert not out.exists()
    seal = lab.evaluate(*case)
    path = out / lab.onset.SUMMARY
    raw = lab.store.locked(path, seal)
    data = json.loads(raw)
    data["result"]["groups"]["controls"]["stages"]["published"] += 1
    forged = encode(data)
    path.write_bytes(forged)
    for attempt in (seal, sha(forged)):
        assert lab.main([str(root), pin, "--verify", attempt]) == 2
        assert capsys.readouterr() == ("", "WT129-U invalid\n")
        assert path.read_bytes() == forged
    path.write_bytes(raw)
    (root / "rc97v1" / "vd86-adapter-reverse.jsonl").unlink()
    with pytest.raises(Invalid):
        lab.evaluate(*case, verify=seal)
    assert path.read_bytes() == raw


@pytest.mark.parametrize(
    "file",
    [
        "rc97v1/vd86-adapter-reverse.jsonl",
        "ft97-vd86/summary.json",
        "vd86-measure/summary.json",
        "vd86-capture/forward.jsonl",
        "wt129-vd86/summary.json",
    ],
)
def test_identical_replacement_during_scoring_is_detected(case, file, monkeypatch):
    root, _ = case
    seal = lab.evaluate(*case) if file.startswith(lab.OUT) else None
    path = root / file
    real = lab.metric.report

    def replaced(*args):
        value = real(*args)
        tmp = root / "replacement"
        lab.store.publish(tmp, path.read_bytes())
        tmp.replace(path)
        return value

    monkeypatch.setattr(lab.metric, "report", replaced)
    with pytest.raises(Invalid, match="^wt129_(changed|report)$"):
        lab.evaluate(*case, verify=seal)
    assert (root / lab.OUT).exists() is bool(seal)


@pytest.mark.parametrize("key", ["PLAN", "METRIC"])
def test_pinned_source_contract(case, key, monkeypatch):
    monkeypatch.setattr(lab, key, "0" * 64)
    with pytest.raises(Invalid, match="^wt129_(plan|metric)$"):
        lab.evaluate(*case)
    assert not (case[0] / lab.OUT).exists()


def test_source_change_after_reconstruction_blocks_publication(case, monkeypatch):
    current = lab._source()
    calls = 0

    def changing():
        nonlocal calls
        calls += 1
        if calls == 1:
            return deepcopy(current)
        return dict(current, numpy="invalid")

    monkeypatch.setattr(lab, "_source", changing)
    with pytest.raises(Invalid, match="^wt129_changed$"):
        lab.evaluate(*case)
    assert not (case[0] / lab.OUT).exists()


@pytest.fixture(scope="module")
def rebuilt(source):
    root, pin, baseline, activity = source
    slots, events, observations, proof = lab.onset.verified(
        root, "vd86", baseline, activity, verify=pin
    )
    native = json.loads((root / "vd86-measure/summary.json").read_bytes())["result"]
    return lab.metric.report(slots, events, observations), slots, native, proof


@pytest.mark.parametrize(
    "edit,reason",
    [
        (lambda r: r.update(synthetic_only=1), "wt129_header"),
        (lambda r: r.update(production_authorized_by_report=True), "wt129_header"),
        (lambda r: r.update(extra="secret"), "wt129_header"),
        (lambda r: r["groups"].update(extra={}), "wt129_groups"),
        (lambda r: r["groups"]["requests"].update(secret=1), "wt129_cell"),
        (lambda r: r["groups"]["requests"].update(readable=False), "wt129_cell"),
        (
            lambda r: r["groups"]["requests"]["stages"].update(published=-1),
            "wt129_cell",
        ),
        (
            lambda r: r["groups"]["requests"]["readable_signals"]["primary"][
                "peak"
            ].update(max="secret"),
            "wt129_cell",
        ),
        (
            lambda r: r["groups"]["all"]["primary_sensitivity"]["p40"].update(
                crossed=1
            ),
            "wt129_native",
        ),
        (
            lambda r: r["groups"]["controls"]["unpublished_flags"].update(
                ft97_opportunity=1
            ),
            "wt129_ft97",
        ),
    ],
)
def test_rejects_drift_or_free_fields_before_output(rebuilt, edit, reason):
    bad = deepcopy(rebuilt[0])
    edit(bad)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab._check(bad, *rebuilt[1:])


def test_real_join_with_primary_and_secondary_publications(tmp_path, monkeypatch):
    from test_fresh_prefix_run import _prepare
    from test_onset_evidence import _activity, _activity_files

    root, baseline, _ = _prepare(tmp_path.resolve(), extensions=True)
    _, _, _, pins = lab.onset._input(root, "vd86", baseline)
    slots, events, _ = lab.onset.fresh._read(root, pins)
    # Use the baseline only. The unrelated prefix variants must not affect WT129.
    acts = [
        _activity(pcm, event["id"], marks["sha256"])
        for (_, marks, pcm), event in zip(slots, events, strict=True)
        if pcm is not None
    ]
    activity = _activity_files(root, "vd86", (acts, acts[::-1]))
    pin = lab.onset.evaluate(root, "vd86", baseline, activity)
    monkeypatch.setattr(lab, "FT97_PIN", pin)
    seal = lab.evaluate(root, pin)
    body = lab.store.locked(root / lab.OUT / lab.onset.SUMMARY, seal)
    assert b"synthetic-sentinel" not in body
    cell = json.loads(body)["result"]["groups"]["all"]
    assert cell["first_kind"] == dict(primary=3, secondary=1)
    assert cell["stages"]["published"] == 4
    assert cell["primary_sensitivity"]["p40"]["crossed"] == 3
    assert cell["primary_sensitivity"]["p40"]["additional"] == 0
    assert lab.evaluate(root, pin, seal) == seal
