"""VD54-U contracts. Synthetic ledgers, no model process or external data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
from test_journey_effects import _trial
from test_journey_onset import _meter
from test_journey_join import server
import test_journey_run as fake
import voice_design_complete as complete
import voice_design_journey as runner
import voice_design_outcomes as outcomes

PREFIX = "vd54r-main"
CANARY = "tape-canary"
OUTPUT = PREFIX + "-complete.json"
BATCHES = [
    (arm, block)
    for arm in ("af", "bf", "br", "ar")
    for block in ("start", "other", "stop", "control_a", "control_b")
]


def _folder(root, i):
    arm, block = BATCHES[i]
    return root / (PREFIX + "-" + arm + "-" + block.replace("_", "-"))


def _write(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return sha(data)


def _options(arm, block):
    return dict(
        block=block,
        order="forward" if arm[1] == "f" else "reverse",
        scene="solo",
        model="silent",
        fault="none",
    )


def _index(folder, idx):
    idx["files"] = {k: sha((folder / k).read_bytes()) for k in runner.OUTPUTS[:2]}
    return _write(folder / "index.json", encode(idx))


def _record(path):
    return runner.storage.record(path.read_bytes(), "test_invalid")


def _campaign(root, slots, patch, row):
    root.chmod(0o700)
    for name in (
        "vd54-native-forward",
        "vd54-native-reverse",
        "vd54-bank",
        "vd54-adapter",
    ):
        (root / name).mkdir(mode=0o700)
    for order in ("forward", "reverse"):
        (root / "vd54-adapter" / order).mkdir(mode=0o700)
    _write(root / "vd54-adapter" / "index.json", b"fixture")
    producer = fake.source(complete.PRODUCER["git"])
    files = fake.manifest(
        ("voice_design_adapter.py", "voice_design_house.py", "voice_design_journey.py")
    )
    asr = server()
    asr["identity"] = fake.registry()["identity"]
    patch.setattr(complete, "PRODUCER", complete._origin(producer, files))
    patch.setattr(complete, "ASR", sha(encode(asr["identity"])))
    patch.setattr(runner.fj, "source", fake.source)

    def load(loc, *pins):
        assert loc == root and pins == runner.PINS
        return slots

    patch.setattr(runner.adapter, "load", load)
    pins = []
    for i, (arm, block) in enumerate(BATCHES):
        folder = _folder(root, i)
        folder.mkdir(mode=0o700)
        opts = _options(arm, block)
        schedule = runner.calendar(slots, opts)
        target = dict(
            complete.TARGETS[arm[0]],
            path="target/release/deps/voice_lab-" + "a" * 16,
            test=runner.house.TEST,
        )
        idx = runner._basis(producer, files, target, schedule, opts)
        idx["native"] = dict(
            wall_ns=7,
            cpu_user_s=1.0,
            cpu_sys_s=0.5,
            clock="monotonic",
            child_peak_rss_kib=100,
            stdout_sha256=sha(b"ok"),
        )
        _write(
            folder / "receipts.jsonl",
            b"".join(
                encode(dict(row(s), schema=runner.house.SCHEMA)) for s in schedule
            ),
        )
        _write(folder / "asr.json", encode(asr))
        pins.append(_index(folder, idx))
    return pins


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    slots = []
    for i, c, order, view in outcomes._grid():
        marker = bytes([i % 240])
        raw = None if i % 240 // 2 in (45, 72) else marker
        slots.append(
            (
                c,
                order,
                view,
                raw,
                dict(
                    wav=None,
                    status="ok" if raw else "truncated",
                    pcm_sha256=sha(marker),
                    sha256=sha(marker + b"wav"),
                ),
            )
        )
    # The replay verifier and its canonical file/ASR parser stay real. A
    # deliberately opaque payload cannot be projected by this outer layer.
    pins = _campaign(
        root, slots, monkeypatch, lambda s: dict(fake.row(s), speech=[CANARY])
    )
    monkeypatch.setattr(outcomes, "cases", lambda slots: {})
    monkeypatch.setattr(
        outcomes, "analyze", lambda root, c, rows, asr: [x["case"]["id"] for x in rows]
    )

    def report(cases, arms):
        assert tuple(arms) == ("af", "bf", "br", "ar")
        for arm, items in arms.items():
            expected = [
                s["id"]
                for a, b in BATCHES
                if a == arm
                for s in runner.calendar(slots, _options(a, b))
            ]
            assert items == expected and len(set(items)) == 236
        return dict(waves=236)

    monkeypatch.setattr(complete.metrics, "report", report)
    return root, pins


def _args(root, pins):
    return [str(root), "--prefix", PREFIX, "--pins", *pins]


def test_create_then_verify_exact_replay_and_do_not_overwrite(campaign, capsys):
    root, pins = campaign
    before = set(root.iterdir())
    args = _args(root, pins)
    assert complete.main(args) == 0
    out = root / OUTPUT
    assert set(root.iterdir()) == before | {out}
    raw = out.read_bytes()
    pin = sha(raw)
    assert capsys.readouterr() == (pin + "\n", "")
    assert out.stat().st_mode & 0o777 == 0o600
    data = _record(out)
    assert (
        encode(data) == raw and CANARY.encode() not in raw and b"blind-vd54" not in raw
    )
    assert data["pins"] == [
        dict(arm=a, block=b, sha256=k) for (a, b), k in zip(BATCHES, pins, strict=True)
    ]
    assert data["report"] == dict(waves=236) and data["producer"] == complete.PRODUCER
    assert data["targets"] == complete.TARGETS and data["asr_sha256"] == complete.ASR
    assert data["source"]["git"] == fake.source()["git"]
    assert data["synthetic_only"] and not data["production_authorized_by_report"]
    assert not data["physical_actions_measured"] and not data["independent_validation"]
    state = out.stat()
    assert complete.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert complete.main(args) == 2
    assert complete.main([*args, "--verify", "0" * 64]) == 2
    assert capsys.readouterr().out == ""
    assert out.read_bytes() == raw and out.stat().st_ctime_ns == state.st_ctime_ns
    hostile = _write(out, encode(dict(data, production_authorized_by_report=True)))
    with pytest.raises(Invalid):
        complete.complete(root, PREFIX, pins, hostile)
    assert sha(out.read_bytes()) == hostile


@pytest.mark.parametrize(
    "sabotage",
    [
        "producer",
        "source",
        "driver",
        "asr",
        "revision",
        "binary",
        "path",
        "scene",
        "model",
        "fault",
        "pilot",
        "direction",
        "wrong_block",
        "swapped",
        "foreign_schema",
        "reordered",
        "scope",
        "wrong_seal",
    ],
)
def test_even_resealed_mixed_batches_are_rejected(campaign, sabotage):
    root, pins = campaign
    i = int(sabotage == "path")
    folder = _folder(root, i)
    index = _record(folder / "index.json")
    if sabotage == "producer":
        index["source"]["git"] = "f" * 40
    if sabotage == "source":
        index["source"]["journey"]["journey_inputs.py"] = "f" * 64
    if sabotage == "driver":
        index["driver"]["voice_design_journey.py"] = "f" * 64
    if sabotage == "asr":
        asr = _record(folder / "asr.json")
        asr["identity"]["default_beam"] = 2
        _write(folder / "asr.json", encode(asr))
    if sabotage == "revision":
        index["binary"]["git"] = complete.TARGETS["b"]["git"]
    if sabotage == "binary":
        index["binary"]["sha256"] = complete.TARGETS["b"]["sha256"]
    if sabotage == "path":
        index["binary"]["path"] = "target/release/deps/voice_lab-" + "b" * 16
    if sabotage in ("scene", "model", "fault", "pilot", "direction", "wrong_block"):
        opts = index["options"]
        opts.update(
            {
                "scene": dict(scene="tie"),
                "model": dict(model="turn_on"),
                "fault": dict(fault="reject_first"),
                "pilot": dict(block="pilot"),
                "direction": dict(order="reverse"),
                "wrong_block": dict(block="stop"),
            }[sabotage]
        )
        schedule = runner.calendar(runner.adapter.load(root, *runner.PINS), opts)
        index.update(cases=len(schedule), schedule=sha(encode(schedule)))
        _write(
            folder / "receipts.jsonl",
            b"".join(
                encode(dict(fake.row(s), schema=runner.house.SCHEMA)) for s in schedule
            ),
        )
    if sabotage in ("foreign_schema", "reordered"):
        path = folder / "receipts.jsonl"
        rows = path.read_bytes().splitlines(keepends=True)
        if sabotage == "foreign_schema":
            rows[0] = rows[0].replace(
                runner.house.SCHEMA.encode(), runner.src.SCHEMA.encode()
            )
        else:
            rows.reverse()
        _write(path, b"".join(rows))
    if sabotage == "scope":
        index["production_authorized_by_report"] = True
    if sabotage == "swapped":
        index = _record(_folder(root, 5) / "index.json")
        index["native"]["wall_ns"] += 1
    pins[i] = _index(folder, index)
    if sabotage == "wrong_seal":
        pins[i] = "0" * 64
    # A well-formed but foreign batch can pass the general VD54-R reader.
    # Require the campaign's own rejection in precisely those cases.
    reason = {
        "wrong_seal": "ac7_seal",
        "scope": "vd54r_origin",
        "foreign_schema": "vd54k_alignment",
        "reordered": "vd54k_alignment",
    }.get(sabotage, "vd54u_identity")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        complete.complete(root, PREFIX, pins)
    assert not (root / OUTPUT).exists()


def _silent_row(s):
    # No command was emitted. Generate an untouched house at the prescribed
    # initial state, not a perfect receipt for the scheduled request.
    row = _trial(dict(outcomes._POLICIES[None], request=False), s["initial"])
    row["case"] = s
    row["events"] = [dict(event="subscribe", us=None, body=True)]
    row["audio"] = dict(
        subscribers_at_start=1,
        subscribers_at_stop=1,
        eof_timeout=False,
        frames=37,
        rooms=[_meter(k, 37, 0) for k in outcomes.journey_signal.ROOMS],
    )
    return row


def test_real_calendar_outcomes_and_metrics_with_no_detections(tmp_path, monkeypatch):
    slots, waves, lines = [], {}, []
    for i, c, order, view in outcomes._grid():
        samples = None
        if i % 240 // 2 in (45, 72):
            marks = dict(
                status="truncated", samples=None, sha256=None, pcm_sha256=None, wav=None
            )
        else:
            k = runner.adapter.label(i)
            pattern = np.zeros(37 * 1280, dtype="<i2")
            pattern[31 * 1280 : 35 * 1280] = 100 + i % 240
            pcm = pattern.tobytes()
            waves[k] = to_wave(pcm)
            samples = runner.adapter.bank._decode(pcm)
            onset = 30 * 1280 + (c["seed"] % 4) * 320
            marks = dict(
                status="ok",
                sha256=sha(waves[k]),
                pcm_sha256=sha(pcm),
                samples=len(samples),
                raw_samples=6 * 1920,
                onset=onset,
                end=onset + 6 * 1280,
                active_onset=31 * 1280,
                active_end=35 * 1280,
                clipped=0,
                wav=f"{order}-{c['id']}-{view}.wav",
            )
            lines.append(
                encode(
                    dict(
                        schema="nexa-synthetic-v1",
                        id=k,
                        split="blind",
                        samples=len(samples),
                        sha256=marks["sha256"],
                    )
                )
            )
        marks.update(profile=view, native_status=marks["status"])
        slots.append((c, order, view, samples, marks))
    with TemporaryDirectory(dir=tmp_path.resolve()) as tmp:
        root = Path(tmp)
        pins = _campaign(root, slots, monkeypatch, _silent_row)
        dest = root / "vd54-adapter" / "forward"
        for k, wav in waves.items():
            _write(dest / (k + ".wav"), wav)
        manifest = _write(dest / "manifest.jsonl", b"".join(lines))
        monkeypatch.setattr(outcomes, "_MANIFEST", manifest)
        digest = complete.complete(root, PREFIX, pins)
        report = _record(root / OUTPUT)
        assert sha(encode(report)) == digest and len(report["pins"]) == 20
        data = report["report"]
        assert data["population"]["distinct_pcm"] == 236
        assert data["population"]["truncated_slots"] == 8
        for arm in data["arms"].values():
            assert arm["requests"]["total"]["first"] == {"no_detection": 118}
            assert arm["controls"]["total"]["first"] == {"control": 118}
        for pair in data["pairs"].values():
            assert pair["requests"]["total"]["changed"] == 0
        assert b"blind-vd54" not in encode(data)


@pytest.mark.parametrize(
    "bad", ["one_less", "one_more", "dupe", "swap", "upper", "boolean", "tuple"]
)
def test_only_twenty_exact_ordered_pins(campaign, bad):
    root, pins = campaign
    if bad == "one_less":
        pins.pop()
    if bad == "one_more":
        pins.append("b" * 64)
    if bad == "dupe":
        pins[1] = pins[0]
    if bad == "swap":
        pins[1], pins[0] = pins[0], pins[1]
    if bad == "upper":
        pins[0] = "A" * 64
    if bad == "boolean":
        pins[0] = True
    if bad == "tuple":
        pins = tuple(pins)
    with pytest.raises(Invalid):
        complete.complete(root, PREFIX, pins)
    assert not (root / OUTPUT).exists()


@pytest.mark.parametrize(
    "bad",
    ["missing", "extra", "symlink", "hardlink", "permissions", "link_out", "root"],
)
def test_require_complete_private_inventory(campaign, bad):
    root, pins = campaign
    batch = _folder(root, 19)
    file = batch / "asr.json"
    if bad == "missing":
        file.unlink()
    if bad == "extra":
        _write(batch / "extra", b"x")
    if bad == "symlink":
        other = file.rename(root / "other")
        file.symlink_to(other)
    if bad == "hardlink":
        (root / "other").hardlink_to(file)
    if bad == "permissions":
        file.chmod(0o644)
    if bad == "link_out":
        (root / OUTPUT).symlink_to(root / "missing")
    if bad == "root":
        root.chmod(0o755)
    with pytest.raises(Invalid):
        complete.complete(root, PREFIX, pins)
    assert not (root / OUTPUT).exists()


@pytest.mark.parametrize(
    "path",
    [
        "vd54r-main-af-start/index.json",
        "vd54r-main-br-control-b/asr.json",
        "vd54-adapter/index.json",
        "vd54-bank/extra",
        "vd54-native-reverse/extra",
        "analyzer",
    ],
)
def test_late_modification_blocks_publication_even_for_identical_bytes(
    campaign, path, monkeypatch
):
    root, pins = campaign
    old = complete.metrics.report

    def changing(*a):
        result = old(*a)
        if path == "analyzer":
            monkeypatch.setattr(runner.fj, "source", lambda: fake.source("3" * 40))
        else:
            target = root / path
            _write(
                root / "substitute",
                target.read_bytes() if target.exists() else b"extra",
            )
            (root / "substitute").replace(target)
        return result

    monkeypatch.setattr(complete.metrics, "report", changing)
    with pytest.raises(Invalid, match="vd54u_changed"):
        complete.complete(root, PREFIX, pins)
    assert not (root / OUTPUT).exists()


@pytest.mark.parametrize(
    "prefix",
    [
        "vd54r-",
        "vd54r-_private",
        "vd54r-f/../a",
        "fj1-main",
        "vd54r-" + "a" * 43,
        "vd54r-x\x00",
    ],
)
def test_cli_does_not_reflect_bad_paths(tmp_path, prefix, capsys):
    args = _args(
        tmp_path,
        ["a" * 63 + x for x in "0123456789abcdef"] + [str(k) * 64 for k in range(4)],
    )
    args[2] = prefix
    assert complete.main(args) == 2
    assert capsys.readouterr() == ("", "VD54-U invalid\n")


def test_cli_rejects_repeated_options_and_sanitizes_git_errors(
    campaign, monkeypatch, capsys
):
    root, pins = campaign
    argv = _args(root, pins)
    assert complete.main(argv + ["--prefix", PREFIX]) == 2
    assert complete.main(argv + ["--pins", *pins]) == 2
    assert complete.main(argv + ["--verify", pins[0], "--verify", pins[1]]) == 2

    def fail():
        raise subprocess.CalledProcessError(2, [CANARY])

    monkeypatch.setattr(runner.fj, "source", fail)
    assert complete.main(argv) == 2
    assert capsys.readouterr() == ("", "VD54-U invalid\n" * 4)
    assert not (root / OUTPUT).exists()


def test_verify_reopens_evidence_and_rejects_a_replaced_result(campaign, monkeypatch):
    root, pins = campaign
    pin = complete.complete(root, PREFIX, pins)
    out = root / OUTPUT
    original = complete.metrics.report

    def replace(*args):
        _write(root / "replacement", out.read_bytes())
        (root / "replacement").replace(out)
        return original(*args)

    monkeypatch.setattr(complete.metrics, "report", replace)
    with pytest.raises(Invalid, match="vd54u_changed"):
        complete.complete(root, PREFIX, pins, pin)
    monkeypatch.setattr(complete.metrics, "report", original)
    (_folder(root, 19) / "receipts.jsonl").unlink()
    with pytest.raises(Invalid, match="fj_files"):
        complete.complete(root, PREFIX, pins, pin)
    assert sha(out.read_bytes()) == pin
