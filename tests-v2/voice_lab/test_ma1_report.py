"""MA1-T. Real TR1 seals and scorer, in-memory generated waves and mock receipts."""

import io
import json
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

import ma1_report as report
import ma1_reserve as reserve
import transition_report as tr
from experiment import Invalid
from hybrid_run import encode, sha
from test_ma1_score import bank
from test_transition_report import seal
from test_transition_score import trial
from transition_score import INITIALS

BEFORE = "83f0ee2c2a5dfbcfb9681820572c75965d7fc87d"
AFTER = "059fb388ae5df662a962dfc0d0dc10d40943809f"
CAPTURE = ("rc47ma1b1", "a" * 64)
PRODUCER = "b" * 40
LITERAL, PLURAL, CONTROL = "blind-0-700-0", "blind-0-716-0", "blind-0-720-0"
LATE = "blind-0-836-3"


def wav(key, n):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(bytes.fromhex(sha(key.encode())[:4]) * n)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def grid():
    # The actual MA1 recipe and geometry. Synthetic hashes, no speech engine.
    result = {}
    for case in reserve.grid():
        key, start = case["id"], case["onset"]
        stop = start + 17 * 1280 + 21
        n = reserve.ks._samples(stop, case["profile"] in ("far", "brisk"))
        source = [case[k] for k in ("voice", "text", "rate", "pause_ms")]
        result[key] = dict(
            case,
            source_start=start,
            source_end=stop,
            end=stop,
            samples=n,
            clipped=0,
            source_sha256=sha(encode(source)),
            sha256=sha(wav(key, n)),
        )
    reserve.validate_grid(result)
    return result


def scene(grid, arm, version, initial, suggestion, *, complete=False):
    # Silent rows remain in the real scoring denominators. The two detectors
    # share all readings for shared intervals. h90 delivers one more request.
    keys = [LITERAL, PLURAL, CONTROL] + ([LATE] if arm == "h90" else [])
    _, events, reads, receipts = bank() if complete else ({}, {}, {}, {})
    for k in grid if complete else keys:
        frames = grid[k]["samples"] // 1280
        events.setdefault(k, dict(id=k, clips=[], detected=0, selected=0)).update(
            sha256=grid[k]["sha256"],
            frames=frames,
            trace=[[0.0, 0.0, 0.1]] * frames,
            peak=0.0,
            secondary=0.0,
        )
    for k in keys:
        label = "none" if k in (PLURAL, LATE) and version == "before" else None
        trial(
            (grid, events, reads, receipts),
            k,
            initial,
            label=label,
            secondary=k == LATE,
        )["suggestion"] = suggestion
    column = b"".join(map(encode, reads.values()))
    for row in receipts.values():
        row["input_sha256"] = list(bytes.fromhex(sha(column)))
    return list(events.values()), column, b"".join(map(encode, receipts.values()))


@pytest.fixture
def lab(monkeypatch, grid):
    with TemporaryDirectory(prefix="ma1-lab-") as folder:
        root = Path(folder).resolve()
        reads = root / "ma1-rc47ma1r1"
        reads.mkdir(mode=0o700)
        events, columns = {}, {}
        for arm in tr.ARMS:
            events[arm], columns[arm], _ = scene(
                grid, arm, "before", "off_off", None, complete=True
            )
            tr.publish(reads / f"{arm}.jsonl", columns[arm])
        meta = dict(label=CAPTURE[0], seal=CAPTURE[1])
        manifest = sha(b"".join(map(encode, grid.values())))
        record = dict(
            schema="nexa-ma1-reads-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            manifest=manifest,
            capture=meta,
            source=dict(git=PRODUCER),
            files={a: sha(b) for a, b in columns.items()},
            deliveries=7,
            signals=len(grid),
            unique_pairs=4,
        )
        body = encode(record)
        tr.publish(reads / tr.ks.REPORT, body)
        for k, v in dict(
            SEAL=sha(body), PRODUCER=PRODUCER, CAPTURE_PIN=CAPTURE[1]
        ).items():
            monkeypatch.setattr(report, k, v)
        synthetic = root / "ma1-bank-a"

        def inputs(base, capture):
            assert base == root and capture == CAPTURE
            return synthetic, grid, events, meta

        def read_wave(path, limit):
            assert path.parent == synthetic and path.suffix == ".wav"
            payload = wav(path.stem, grid[path.stem]["samples"])
            assert len(payload) <= limit
            return payload

        mr = SimpleNamespace(
            MANIFEST=manifest,
            _inputs=inputs,
            __file__=str(report.exp.LAB / "ma1_reads.py"),
        )
        monkeypatch.setitem(sys.modules, "ma1_reads", mr)
        monkeypatch.setattr(tr.reads, "read", read_wave)
        monkeypatch.setattr(
            report.exp, "source", lambda: dict(git="e" * 40, dirty=False)
        )
        homes = {}
        for version, commit in (("before", BEFORE), ("after", AFTER)):
            path = root / ("rc47ma1tr-" + version)
            path.mkdir(mode=0o700)
            tr.publish(path / "commit", (commit + "\n").encode())
            tr.publish(path / "input", (report.SEAL + "\n").encode())
            for arm in tr.ARMS:
                for initial in INITIALS:
                    for mode, suggestion in tr.proof.MODES.items():
                        _, column, receipts = scene(
                            grid, arm, version, initial, suggestion
                        )
                        assert column == columns[arm]
                        tr.publish(path / f"{initial}-{arm}-{mode}.jsonl", receipts)
            homes[version] = [path.name, commit, seal(path)]
        label = "ma1-report-demo"
        yield SimpleNamespace(
            root=root,
            label=label,
            homes=homes,
            mr=mr,
            reads=reads,
            out=root / (label + ".json"),
            record=record,
        )


def cli(lab, *extra):
    return report.main(
        [
            str(lab.root),
            lab.label,
            "--before",
            *lab.homes["before"],
            "--after",
            *lab.homes["after"],
            *extra,
        ]
    )


def test_real_grid_tr1_pairing_source_private_output_and_reverification(lab, capsys):
    pin = report.run(lab.root, lab.label, lab.homes)
    raw = lab.out.read_bytes()
    assert sha(raw) == pin and 0 < len(raw) <= tr.MAX
    assert lab.out.stat().st_mode & 0o777 == 0o600
    data = json.loads(raw)
    assert data["schema"] == "nexa-ma1-report-v1" and data["synthetic_only"] is True
    assert data["production_authorized_by_report"] is False
    assert data["capture_sha256"] == CAPTURE[1] and data["reader_git"] == PRODUCER
    assert data["reads_sha256"] == report.SEAL
    assert data["brain"] == dict(before=BEFORE, after=AFTER)
    assert data["receipts_sha256"] == {k: v[2] for k, v in lab.homes.items()}
    src = data["source"]
    assert src["git"] == "e" * 40 and "transition_diff.py" in src["transitions"]
    assert src["ma1"] == {
        name: report.exp.digest(report.exp.LAB / name)
        for name in (
            "MAC_TRANSFER.md",
            "MA1_READS.md",
            "ma1_reads.py",
            "ma1_score.py",
            "ma1_reserve.py",
            "ma1_report.py",
        )
    }
    assert src["ma1"]["MAC_TRANSFER.md"] == reserve.PROTOCOL
    assert data["differences"]["candidate_rejected"] is False
    assert data["differences"]["per_condition"]["requests"] == 320
    for arm in tr.ARMS:
        for state in data["differences"]["before_to_after"][arm]["initials"].values():
            for cell in state["modes"].values():
                assert cell["requests"]["first_hit"]["gained"] == (
                    [PLURAL] if arm == "cur" else [PLURAL, LATE]
                )
                assert not cell["blocked_by"]
    assert b"light.fixture" not in raw and b"apag" not in raw
    assert cli(lab, "--verify", pin) == 0
    assert capsys.readouterr().out == pin + "\n"
    assert cli(lab, "--verify", "f" * 64) == 2 and cli(lab) == 2
    assert lab.out.read_bytes() == raw


@pytest.mark.parametrize(
    "field,value",
    [
        ("CAPTURE_PIN", ""),
        ("CAPTURE_PIN", "f" * 64 + "\n"),
        ("PRODUCER", ""),
        ("PRODUCER", "abc"),
        ("SEAL", ""),
        ("SEAL", "F" * 64),
    ],
)
def test_unsealed_protocol_does_not_even_import_the_loader(monkeypatch, field, value):
    monkeypatch.setattr(report, "CAPTURE_PIN", "1" * 64)
    monkeypatch.setattr(report, "SEAL", "2" * 64)
    monkeypatch.setattr(report, "PRODUCER", PRODUCER)
    monkeypatch.setattr(report, field, value)
    monkeypatch.setitem(sys.modules, "ma1_reads", None)
    with pytest.raises(Invalid, match="^ma1_unsealed$"):
        report._fixture()


@pytest.mark.parametrize("version", ["before", "after"])
def test_wrong_brain_cannot_be_resealed_even_when_all_other_files_match(
    lab, version, capsys
):
    entry = lab.homes[version]
    folder = lab.root / entry[0]
    entry[1] = "0" * 40
    (folder / "commit").write_text(entry[1] + "\n")
    entry[2] = seal(folder)
    with pytest.raises(Invalid, match="^ma1_brains$"):
        report.run(lab.root, lab.label, lab.homes)
    assert cli(lab) == 2 and capsys.readouterr().out == "MA1 rejected\n"
    assert not lab.out.exists()


def test_bank_reader_and_capture_identity_are_not_cli_selectable(lab, monkeypatch):
    fixture = report._fixture()
    assert (fixture.name, fixture.bank, fixture.run_prefix, fixture.reader) == (
        "ma1",
        "ma1",
        "rc47ma1tr",
        "ma1-rc47ma1r1",
    )
    assert fixture.capture == CAPTURE and fixture.inputs is lab.mr._inputs
    assert fixture.manifest == lab.mr.MANIFEST
    for label in ("tr1-report-pair", "ma1-report-../other"):
        with pytest.raises(Invalid, match="^tr1_arguments$"):
            report.run(lab.root, label, lab.homes)
    lab.homes["after"][0] = "rc40trks2"
    with pytest.raises(Invalid, match="^tr1_contract$"):
        report.run(lab.root, lab.label, lab.homes)
    monkeypatch.setattr(lab.mr, "MANIFEST", "unknown")
    with pytest.raises(Invalid, match="^ma1_reader$"):
        report._fixture()
    assert not lab.out.exists()


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"schema": "nexa-ks2-reads-v1"}, "tr1_origin"),
        ({"source": {"git": "a" * 40}}, "tr1_origin"),
        ({"manifest": "c" * 64}, "tr1_origin"),
        ({"synthetic_only": False}, "tr1_origin"),
        ({"synthetic_only": 1}, "tr1_origin"),
        ({"production_authorized_by_report": 0}, "tr1_origin"),
        ({"production_authorized_by_report": True}, "tr1_origin"),
        ({"capture": {"label": "rc47ma1b2", "seal": CAPTURE[1]}}, "tr1_capture"),
        ({"signals": 639}, "tr1_population"),
    ],
)
def test_wrong_inputs_rejected_even_with_an_updated_outer_seal(
    lab, monkeypatch, change, reason
):
    body = encode(lab.record | change)
    (lab.reads / tr.ks.REPORT).write_bytes(body)
    monkeypatch.setattr(report, "SEAL", sha(body))
    for entry in lab.homes.values():
        path = lab.root / entry[0]
        (path / "input").write_text(report.SEAL + "\n")
        entry[2] = seal(path)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        report.run(lab.root, lab.label, lab.homes)
    assert not lab.out.exists()


def test_wrong_receipt_column_with_a_valid_new_index_is_not_a_comparison(lab):
    entry = lab.homes["before"]
    path = lab.root / entry[0]
    f = path / "off_off-cur-silent.jsonl"
    rows = list(map(json.loads, f.read_bytes().splitlines()))
    rows[0]["input_sha256"] = list(bytes.fromhex(lab.record["files"]["h90"]))
    f.write_bytes(b"".join(map(encode, rows)))
    entry[2] = seal(path)
    with pytest.raises(Invalid, match="^ea2_receipt_pin$"):
        report.run(lab.root, lab.label, lab.homes)
    assert not lab.out.exists()


def test_changed_protocol_digest_is_rejected_before_inputs(lab, monkeypatch):
    old = report.exp.digest

    def different(path):
        if path.name == "MAC_TRANSFER.md":
            return "c" * 64
        return old(path)

    monkeypatch.setattr(report.exp, "digest", different)
    monkeypatch.setitem(sys.modules, "ma1_reads", None)
    with pytest.raises(Invalid, match="^ma1_protocol$"):
        report.run(lab.root, lab.label, lab.homes)
    assert not lab.out.exists()


def test_reject_loaded_module_from_another_tree(lab, monkeypatch):
    monkeypatch.setattr(lab.mr, "__file__", str(lab.root / "ma1_reads.py"))
    with pytest.raises(Invalid, match="^ma1_reader$"):
        report.run(lab.root, lab.label, lab.homes)
    assert not lab.out.exists()


def test_reader_code_drift_at_close_leaves_no_report(lab, monkeypatch):
    old = report.exp.digest
    checks = 0

    def changed(path):
        nonlocal checks
        if path.name == "ma1_reads.py":
            checks += 1
            if checks > 2:
                return sha(b"different synthetic reader")
        return old(path)

    # Isolate the outer drift gate. Keep fixture, source, receipt bindings
    # and both frozen input checks intact, skipping only repeated scoring.
    monkeypatch.setattr(report.exp, "digest", changed)
    monkeypatch.setattr(report.ma1_score, "summarize", lambda *a, **kw: {})
    monkeypatch.setattr(report.ma1_score, "compare", lambda reports: {})
    with pytest.raises(Invalid, match="^ma1_reader_code$"):
        report.run(lab.root, lab.label, lab.homes)
    assert checks == 3 and not lab.out.exists()
