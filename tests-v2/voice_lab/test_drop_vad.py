"""FT117-D. Exercise the real seal readers over an invented BA1 matrix."""

from copy import deepcopy
import json

import numpy as np
import pytest

import drop_vad as lab
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_dual_phase_events import F, idle, publish
from test_onset_evidence import _activity_files, _case, _install_prefix, _ticks, _write

PREFIX = lab.contrast.prefix
TIMEOUT = ("secondary_verification", "worker_timeout")
EMPTY = ("secondary_verification", "empty_text")


def _reference(root, patch):
    """Only the production bank selector is doubled. All WAVs are synthetic."""
    cases, streams, activity, special = {}, {}, [], {}
    for split in PREFIX.SPLITS:
        folder = root / split
        folder.mkdir(mode=0o700)
        rows, observations = [], []
        for case in _manifest(split):
            i, key = len(cases), case["id"]
            if i in (2, 348, 628):
                (_, pcm, _), event, act = _case(_ticks(first=11, n=58 + i % 7))
                event["id"] = act["id"] = key
                wav = to_wave((pcm * 32768).astype("<i2").tobytes())
                special[i] = pcm
                case.update(onset=11 * F, end=30 * F)
            else:
                wav = to_wave(np.full(F, i, dtype="<i2").tobytes())
                event = idle(dict(id=key, samples=F, sha256=sha(wav)))
                act = dict(id=key, sha256=sha(wav), activity=[[0.0, i / 32768]])
                case.update(onset=0, end=F)
                if i in (1202, 1203):
                    event.update(detected=1, selected=1, dropped=1)
            case.update(
                PREFIX.inputs.fj._annotation(case),
                samples=event["frames"] * F,
                sha256=sha(wav),
            )
            cases[key] = case
            _write(folder, key + ".wav", wav)
            rows.append(event)
            observations.append(act)
        streams[split] = rows
        activity.append(observations)
    patch.setattr(PREFIX.inputs, "bank", lambda _: cases)
    seal = _install_prefix(root, "ba1", streams)
    baseline = lab.onset.evaluate(
        root, "ba1", seal, _activity_files(root, "ba1", activity)
    )
    return baseline, streams, special


def _inputs(root, patch, *, attempt=1, fault=None, control_only=False):
    root.chmod(0o700)
    baseline, streams, signals = _reference(root, patch)
    folder = root / ("ft104d-ba1" if attempt == 1 else f"ft104d-ba1-{attempt}")
    folder.mkdir(mode=0o700)
    drop = lab.audit.drop
    _write(folder, "build", f"{drop.TARGET} {drop.BINARY}\n".encode())
    pins = []
    for arm in ("af", "bf", "br", "ar"):
        offset = 0
        for split in ("tune", "holdout", "guard"):
            name = f"{arm}-{split}"
            events = deepcopy(streams[split])
            log = []
            for ordinal, e in enumerate(events, 1):
                i = offset + ordinal - 1
                causes = [TIMEOUT] if i in (1202, 1203) else []
                if arm.startswith("b"):
                    if i == 628 or (i == 2 and not control_only):
                        clip = publish(e, 5, first=9, last=47, tick=30)
                        samples = signals[i][9 * F : 47 * F]
                        clip["rms"] = float(
                            np.float32(
                                np.sqrt(np.square(samples, dtype=np.float64).mean())
                            )
                        )
                        clip["leading_speech_cut"] = i == 628 and not control_only
                        clip["shadow_ms"] += int(arm == "br")
                    if i == 1202:
                        causes = [EMPTY]
                    if i == 348:
                        e.update(detected=1, selected=1, dropped=1)
                        causes = [EMPTY]
                if arm.endswith("r"):
                    e["max_wake_ms"] = e["trace"][0][2] = 3.0
                if fault == "receipt" and arm == "br" and i == 348:
                    causes = [TIMEOUT]
                if fault == "detector" and arm.startswith("b") and i == 347:
                    e["peak"] = e["trace"][0][0] = 0.125
                if fault == "baseline" and arm.startswith("a") and i == 0:
                    e["guard"] = 1
                drops = [dict(stage=stage, cause=cause) for stage, cause in causes]
                log.append(
                    b"FT104 "
                    + encode(dict(ordinal=ordinal, dropped=len(drops), drops=drops))
                )
            offset += len(events)
            pins.append(_write(folder, name + ".jsonl", b"".join(map(encode, events))))
            pins.append(_write(folder, name + ".log", b"".join(log)))
    anchor = lab.audit.run(root, baseline, attempt, pins)
    return baseline, attempt, anchor, pins


def test_cli_rebuilds_both_anchors_and_never_touches_the_rejected_run(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    baseline, attempt, anchor, pins = _inputs(root, monkeypatch)
    old = root / "ft97x-ba1"
    old.mkdir(mode=0o700)
    previous = _write(old, "summary.json", encode(dict(blocked=True)))
    stamp = lab.onset._sealed(old, previous)
    args = [str(root), baseline, str(attempt), anchor, *pins]
    verifier = lab.audit.run
    checked = []

    def verify(*args, **kwargs):
        checked.append(kwargs["verify"])
        return verifier(*args, **kwargs)

    monkeypatch.setattr(lab.audit, "run", verify)
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    folder = root / "ft117-ba1-1"
    snapshot, raw = lab.onset._sealed(folder, pin)
    doc = json.loads(raw)
    assert pin == sha(encode(doc))
    assert doc["schema"] == "nexa-synthetic-ft117d-v1"
    assert doc["suite"] == "ba1" and doc["slots"] == 1204
    assert type(doc["attempt"]) is int and doc["attempt"] == 1
    assert doc["executable_declared_by_launcher"] == {
        "revision": "5d02694518f06da09455b50eb796b12c8aa9294d",
        "sha256": "1f818ad3bc371b1d0cb0d02b48e7c3112c159ea64cb5728cfc2a30b37b78cc4c",
    }
    assert doc["ignored_for_content"] == [
        "max_wake_ms",
        "trace[*][2]",
        "clips[*].shadow_ms",
    ]
    assert doc["baseline"] == baseline and doc["anchor"] == anchor
    assert doc["streams"] == dict(zip(lab.audit.NAMES, pins, strict=True))
    assert doc["source"]["drop_vad"] == lab.exp.digest(lab.exp.LAB / "drop_vad.py")
    assert doc["synthetic_only"] is doc["diagnostic_only"] is True
    for flag in (
        "independent_validation",
        "production_authorized_by_report",
        "physical_actions_measured",
        "functional_success_measured",
        "historical_causes_attributed",
        "native_receipts_available",
    ):
        assert doc[flag] is False
    assert all(
        x not in raw
        for x in (str(root).encode(), b"synthetic-sentinel", b"tune-0", b"Nexa")
    )
    assert doc["disagreements"] == dict(aa=0, bb=0, native_af=0, native_ar=0)
    groups = doc["result"]["groups"]
    assert (groups["request"]["slots"], groups["control"]["slots"]) == (222, 982)
    assert groups["all"]["changes"]["opportunities"] == 3
    assert groups["request"]["changes"]["unrecovered"] == 1
    assert groups["off_literal"]["changes"]["gained_first_complete_quiet_uncut"] == 1
    assert groups["control"]["b"]["first_cut"] == 1
    assert groups["control"]["b"]["first_complete_quiet_uncut"] == 0
    assert (
        doc["request_first_secondary_at_opportunity"]
        == doc["control_exposures_at_opportunity"]
        == 1
    )
    assert [p["position"] for p in doc["result"]["positions"]] == [2, 348, 628]
    assert doc["drops"] == [
        dict(position=348, request=True, a=[], b=[list(EMPTY)]),
        dict(position=1202, request=False, a=[list(TIMEOUT)], b=[list(EMPTY)]),
        dict(position=1203, request=False, a=[list(TIMEOUT)], b=[list(TIMEOUT)]),
    ]
    assert (
        doc["per_arm"]["ar"]["with_drop"] == 2
        and doc["per_arm"]["br"]["with_drop"] == 3
    )
    assert lab.main(args + ["--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert checked == [anchor, anchor]
    for invalid in (
        args,
        args[:-1],
        args + ["--verify", pin] * 2,
        args + ["--verify", sha(b"unknown")],
        args + ["--unexpected", "untrusted"],
    ):
        assert lab.main(invalid) == 2
        assert capsys.readouterr() == ("", "ft117_invalid\n")
    assert lab.onset._sealed(folder, pin) == (snapshot, raw)
    assert lab.onset._sealed(old, previous) == stamp


@pytest.mark.parametrize(
    "fault,reason",
    (
        ("receipt", "ft117_repeat"),
        ("baseline", "ft117_repeat"),
        ("detector", "ft117_contrast"),
    ),
)
def test_even_a_verified_diagnostic_anchor_can_block_the_cut(
    tmp_path, monkeypatch, fault, reason
):
    root = tmp_path.resolve()
    args = _inputs(root, monkeypatch, attempt=2, fault=fault)
    # The real diagnostic publisher intentionally permits reporting drift.
    saved = lab.onset._sealed(root / "ft104x-ba1-2", args[2])
    differences = json.loads(saved[1])["result"]["disagreements"]
    assert {k for k, v in differences.items() if v} == {
        "receipt": {"bb"},
        "baseline": {"native_af", "native_ar"},
        "detector": set(),
    }[fault]
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.run(root, *args)
    assert not (root / "ft117-ba1-2").exists()
    assert lab.onset._sealed(root / "ft104x-ba1-2", args[2]) == saved


def test_exact_anchor_and_stable_sources_precede_publication(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    baseline, attempt, anchor, pins = _inputs(root, monkeypatch, attempt=3)
    out = root / "ft117-ba1-3"
    folder = root / "ft104d-ba1-3"
    anchored = root / "ft104x-ba1-3" / "summary.json"
    for b, a, stream in (
        (sha(b"other baseline"), anchor, pins),
        (baseline, sha(b"other anchor"), pins),
        (baseline, anchor, [*pins[2:4], *pins[:2], *pins[4:]]),
    ):
        args = [str(root), b, str(attempt), a, *stream]
        assert lab.main(args) == 2 and not out.exists()
        assert capsys.readouterr() == ("", "ft117_invalid\n")
    original = anchored.read_bytes()
    forged = encode(dict(json.loads(original), diagnostic_only=False))
    anchored.write_bytes(forged)
    with pytest.raises(Invalid, match="^ft104_verify$"):
        lab.run(root, baseline, attempt, sha(forged), pins)
    anchored.write_bytes(original)
    assert not out.exists()
    snapshot = lab.audit._snapshot

    def wrong(path):
        files, source = snapshot(path)
        return files, dict(source, drop_ba1=sha(b"prior revision"))

    with monkeypatch.context() as patch:
        patch.setattr(lab.audit, "_snapshot", wrong)
        with pytest.raises(Invalid, match="^ft117_source$"):
            lab.run(root, baseline, attempt, anchor, pins)
    assert not out.exists()
    compare = lab._compare

    def replace(*args):
        result = compare(*args)
        # Even a byte-identical replacement between use and publication
        # must invalidate the original snapshot.
        log = folder / "ar-tune.log"
        _write(folder, "later", log.read_bytes())
        (folder / "later").replace(log)
        return result

    monkeypatch.setattr(lab, "_compare", replace)
    with pytest.raises(Invalid, match="^ft117_binding$"):
        lab.run(root, baseline, attempt, anchor, pins)
    assert not out.exists()


@pytest.mark.parametrize("attempt", [True, False, "1", 0, 5, -1])
def test_attempt_must_name_a_single_existing_acquisition(attempt):
    with pytest.raises(Invalid, match="^ft104_attempt$"):
        lab.run(None, sha(b"b"), attempt, sha(b"a"), [sha(b"s")] * 24)


def test_verify_requires_original_file_and_reconstructed_bytes(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    baseline, attempt, anchor, pins = _inputs(
        root, monkeypatch, attempt=4, control_only=True
    )
    pin = lab.run(root, baseline, attempt, anchor, pins)
    out = root / "ft117-ba1-4"
    file = out / "summary.json"
    _, raw = lab.onset._sealed(out, pin)
    doc = json.loads(raw)
    # Even a full, quiet, uncut control can count in FT97-X's 'recovered'.
    # Here neither of the two requests has a secondary publication.
    assert doc["attempt"] == 4
    groups = doc["result"]["groups"]
    assert groups["all"]["changes"]["recovered"] == 1
    assert groups["control"]["b"]["first_complete_quiet_uncut"] == 1
    assert groups["request"]["changes"]["unrecovered"] == 2
    assert doc["control_exposures_at_opportunity"] == 1
    assert doc["request_first_secondary_at_opportunity"] == 0
    assert doc["functional_success_measured"] is False
    assert doc["production_authorized_by_report"] is False

    # Observe the exact guard without replacing any validation or file reads.
    run = lab.run
    errors = []

    def checked(*args, **kwargs):
        try:
            return run(*args, **kwargs)
        except Invalid as error:
            errors.append(str(error))
            raise

    monkeypatch.setattr(lab, "run", checked)

    def rejected(seal, reason):
        errors.clear()
        assert (
            lab.main([str(root), baseline, "4", anchor, *pins, "--verify", seal]) == 2
        )
        assert capsys.readouterr() == ("", "ft117_invalid\n")
        assert errors == [reason]

    parked = root / "parked"
    out.rename(parked)
    rejected(pin, "ac7_private")
    assert not out.exists()
    parked.rename(out)

    saved = root / "saved"
    file.rename(saved)
    rejected(pin, "ft97_files")
    assert not file.exists()

    # False == 0 in Python. Even a reseal with this one change is invalid.
    forged = encode(dict(doc, production_authorized_by_report=0))
    assert json.loads(forged) == doc and sha(forged) != pin
    forged_pin = _write(out, file.name, forged)
    rejected(pin, "ac7_seal")
    rejected(forged_pin, "ft117_verify")
    assert file.read_bytes() == forged

    # Swapping the labels preserves the recovered total while falsely
    # crediting a request. Derive the distinction from the sealed captures.
    relabeled = encode(
        dict(
            doc,
            request_first_secondary_at_opportunity=1,
            control_exposures_at_opportunity=0,
        )
    )
    file.write_bytes(relabeled)
    rejected(sha(relabeled), "ft117_verify")
    assert file.read_bytes() == relabeled
    saved.replace(file)

    # Change inode after the verifier bound the output, with identical bytes.
    prior = file.stat()
    compare = lab._compare

    def swap(*args):
        report = compare(*args)
        _write(root, "replacement", raw)
        (root / "replacement").replace(file)
        return report

    monkeypatch.setattr(lab, "_compare", swap)
    rejected(pin, "ft117_verify")
    assert file.stat().st_ino != prior.st_ino and file.read_bytes() == raw


@pytest.mark.parametrize("duplicate", ["--verify", "--verify="])
def test_duplicate_verify_never_reaches_reader(duplicate, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("ambiguous verification pins reached run")

    monkeypatch.setattr(lab, "run", forbidden)
    pins = [sha(encode(i)) for i in range(24)]
    args = [
        "synthetic-sentinel",
        sha(b"reference"),
        "1",
        sha(b"anchor"),
        *pins,
        "--verify",
        sha(b"first"),
    ]
    other = sha(b"second")
    args.extend([duplicate + other] if duplicate.endswith("=") else [duplicate, other])
    assert lab.main(args) == 2
    assert capsys.readouterr() == ("", "ft117_invalid\n")


@pytest.mark.parametrize(
    "bad", [{}, [], {"seal": None}, {"seal": "synthetic-sentinel"}]
)
def test_bad_reference_cannot_escape_the_cli_or_select_an_input(
    tmp_path, monkeypatch, capsys, bad
):
    # _snapshot extracts the FT97 seal before its full validation. Bind real
    # files, and observe that the CLI reaches this reference but no stream.
    root = tmp_path.resolve()
    root.chmod(0o700)
    streams, witness, ref = (root / n for n in ("ft104d-ba1", "ft104x-ba1", "ft97-ba1"))
    for folder in streams, witness, ref:
        folder.mkdir(mode=0o700)
    drop = lab.audit.drop
    _write(streams, "build", f"{drop.TARGET} {drop.BINARY}\n".encode())
    pins = [_write(streams, name, b"synthetic-sentinel\n") for name in lab.audit.NAMES]
    anchor = _write(witness, "summary.json", encode({}))
    baseline = _write(ref, "summary.json", encode(bad))
    record = lab.store.record
    observed = []

    def decode(raw, reason):
        if reason == "ft117_reference":
            observed.append(sha(raw))
        return record(raw, reason)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid seal reached input selection")

    monkeypatch.setattr(lab.store, "record", decode)
    monkeypatch.setattr(lab.onset, "_input", forbidden)
    monkeypatch.setattr(lab.audit, "run", forbidden)
    assert lab.main([str(root), baseline, "1", anchor, *pins]) == 2
    assert capsys.readouterr() == ("", "ft117_invalid\n")
    assert observed == [baseline]
    assert not (root / "ft117-ba1-1").exists()
