"""FT116-I. Sparse synthetic VD86, real five-seal reconstruction, no engines."""

import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

from experiment import Invalid
import fresh_prefix_run as lab
from hybrid_run import encode, sha
from test_fresh_measure import _install

native = lab.fresh.detection


def _validate(slots, baseline, *raw):
    # The independent FT116-G scorer is replaced, not the native stream reader.
    indices = native._grid(slots)
    assert indices == [0, 1, 2, 3, 508, 509, 511]
    runs, captures = {}, {}
    for name, data in zip(lab.RUNS, raw, strict=True):
        order = indices if name.endswith("f") else indices[::-1]
        runs[name], captures[name] = native._stream(slots, order, data)
    groups = {}
    for case, marks, pcm in slots:
        for g in native._groups(case, marks):
            cell = groups.setdefault(
                g,
                dict(
                    scheduled=0,
                    readable=0,
                    unavailable=0,
                    published=0,
                    unpublished=0,
                    marked={"a": 0, "b": 0},
                ),
            )
            cell["scheduled"] += 1
            cell["readable"] += int(pcm is not None)
            cell["unavailable"] += int(pcm is None)
            cell["unpublished"] += int(pcm is not None)
    return runs, dict(
        schema="nexa-synthetic-ft116g-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        binary_identity_verified=False,
        independent_validation=False,
        functional_success_measured=False,
        physical_actions_measured=False,
        slots=len(slots),
        readable=len(indices),
        matrix_sha256=native.matrix.MATRIX_SHA256,
        repeats_match=True,
        baseline_match=True,
        captures=captures,
        baseline_keys=lab.measure.capture_keys({e["id"]: e for e in baseline if e}),
        ignored_for_content=list(native.capture.TIMER_FIELDS),
        changed_slots=[],
        groups=groups,
    )


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic").resolve()
    pins = _install(root)
    baseline = lab.fresh.evaluate(root, pins)
    folder = root / lab.FOLDER
    folder.mkdir(mode=0o700)
    lab.store.publish(folder / "builds", lab.prefix.BUILDS)
    streams = []
    for i, k in enumerate(lab.RUNS):
        stem = "forward" if k.endswith("f") else "reverse"
        raw = lab.store.locked(root / lab.fresh.FOLDER / (stem + ".jsonl"))
        events = [json.loads(line) for line in raw.splitlines()]
        for event in events:
            event["max_wake_ms"] = event["trace"][0][2] = 10.0 + i
        data = b"".join(map(encode, events))
        lab.store.publish(folder / (k + ".jsonl"), data)
        streams.append(sha(data))
    return root, baseline, streams


@pytest.fixture
def case(tmp_path, monkeypatch, source):
    previous, seal, pins = source
    root = tmp_path.resolve()
    shutil.copytree(previous, root, dirs_exist_ok=True)
    metric = SimpleNamespace(
        __file__=__file__, validated=_validate, _groups=native._groups
    )
    monkeypatch.setattr(lab, "_metric", lambda: metric)
    monkeypatch.setattr(lab, "BASELINE", seal)
    return SimpleNamespace(
        args=(root, seal, pins.copy()),
        cli=[str(root), seal, *pins],
        metric=metric,
        root=root,
        folder=root / lab.FOLDER,
        out=root / lab.OUT,
        baseline=root / lab.fresh.OUT / lab.onset.SUMMARY,
    )


def test_cli_rebuilds_all_inputs_and_keeps_original_positions(case, capsys):
    args = case.args
    before = lab.bank._snapshot(case.folder), lab.bank._snapshot(case.baseline.parent)
    slots, baseline, runs, summary = lab.verified(*args)
    assert not case.out.exists()
    assert len(slots) == len(baseline) == 1536 and tuple(runs) == lab.RUNS
    assert all(x[1]["slot"] == i for i, x in enumerate(slots))
    for i, (_, marks, pcm) in enumerate(slots):
        assert (baseline[i] is None) == (pcm is None)
        for n, rows in enumerate(runs.values()):
            if pcm is None:
                assert rows[i] is None
            else:
                assert not pcm.flags.writeable
                assert rows[i]["sha256"] == marks["sha256"]
                assert rows[i]["max_wake_ms"] == 10.0 + n
    assert lab.main(case.cli) == 0
    pin = sha(encode(summary))
    assert capsys.readouterr() == (pin + "\n", "")
    stamp, raw = lab.onset._sealed(case.out, pin)
    assert raw == encode(summary) and set(stamp[1]) == {"summary.json"}
    assert summary["baseline"] == args[1]
    assert summary["streams"] == dict(zip(lab.RUNS, args[2], strict=True))
    assert summary["builds_sha256"] == sha(lab.prefix.BUILDS)
    assert summary["executable_declared_by_launcher"] == dict(
        revision=lab.prefix.TARGET, sha256=lab.prefix.BINARY
    )
    assert summary["source"]["fresh_prefix_run"] == lab.exp.digest(Path(lab.__file__))
    assert summary["source"]["fresh_prefix"] == lab.exp.digest(Path(__file__))
    assert summary["result"]["readable"] == 7
    assert all(summary[k] is flag for k, flag in lab.FLAGS.items())
    for text in (
        "blind-vd86-",
        "vd86-v0-",
        "Nexa",
        str(case.root),
        '"trace"',
        '"clips"',
        '"text"',
    ):
        assert text.encode() not in raw
    assert lab.main([*case.cli, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    with pytest.raises(Invalid, match="^ft116_exists$"):
        lab.evaluate(*args)
    assert (stamp, raw) == lab.onset._sealed(case.out, pin)
    assert before == (
        lab.bank._snapshot(case.folder),
        lab.bank._snapshot(case.baseline.parent),
    )


def test_original_identity_and_local_metric_only(monkeypatch):
    assert (
        lab.BASELINE
        == "8b334090ebe3013c21c1159dfb98b653c3f842610af4d6c8bc372d6100e0a6b1"
    )
    assert lab.BUILDS_SHA == sha(lab.prefix.BUILDS)
    monkeypatch.setitem(sys.modules, "fresh_prefix", SimpleNamespace(__file__=__file__))
    with pytest.raises(Invalid, match="^ft116_metric$"):
        lab._metric()


def test_cli_pins_and_duplicates_fail_closed(case, capsys):
    root, _, pins = case.args
    for i in range(1, 6):
        bad = case.cli.copy()
        bad[i] = "f" * 64
        assert lab.main(bad) == 2
    for bad in [
        pins[:-1],
        pins + [pins[0]],
        [*pins[:3], pins[1]],
        [*pins[:3], "A" * 64],
    ]:
        with pytest.raises(Invalid):
            lab.evaluate(root, lab.BASELINE, bad)
    assert lab.main([*case.cli, "--verify", "a" * 64, "--verify", "b" * 64]) == 2
    assert capsys.readouterr() == ("", "FT116-I invalid\n" * 6)
    assert not case.out.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "builds",
        "extra",
        "stream_mode",
        "folder_mode",
        "symlink",
        "hardlink",
        "root",
        "missing",
        "size",
        "output",
    ],
)
def test_exact_build_inventory_and_private_permissions(case, fault):
    path = case.folder / "br.jsonl"
    if fault == "builds":
        (case.folder / "builds").write_bytes(lab.prefix.BUILDS.rstrip())
    elif fault == "extra":
        lab.store.publish(case.folder / "extra", b"x")
    elif fault == "stream_mode":
        path.chmod(0o640)
    elif fault == "folder_mode":
        case.folder.chmod(0o755)
    elif fault == "symlink":
        path.unlink()
        path.symlink_to(case.folder / "af.jsonl")
    elif fault == "hardlink":
        (case.root / "alias").hardlink_to(path)
    elif fault == "root":
        case.root.chmod(0o755)
    elif fault == "missing":
        path.unlink()
    elif fault == "size":
        with path.open("r+b") as f:
            f.truncate(lab.fresh.LIMIT + 1)
    else:
        case.out.symlink_to(case.root / "missing")
    case.metric.validated = lambda *_: pytest.fail("unverified trace reached scoring")
    with pytest.raises(Invalid):
        lab.evaluate(*case.args)
    assert not case.out.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "baseline",
        "adapter",
        "reordered",
        "extra_row",
        "repeated_key",
        "a_mismatch",
        "b_mismatch",
    ],
)
def test_resealed_replacements_cannot_supply_evidence(case, monkeypatch, fault):
    root, baseline, pins = case.args
    if fault in ("baseline", "adapter"):
        doc = json.loads(case.baseline.read_bytes())
        if fault == "baseline":
            doc["result"]["readable"] += 1
        else:
            doc["inputs"]["adapter"] = "0" * 64
        raw = encode(doc)
        case.baseline.write_bytes(raw)
        baseline = sha(raw)
        monkeypatch.setattr(lab, "BASELINE", baseline)
        case.metric.validated = lambda *_: pytest.fail("invalid baseline used")
    else:
        index = 1 if fault == "b_mismatch" else 0
        path = case.folder / (lab.RUNS[index] + ".jsonl")
        lines = path.read_bytes().splitlines(keepends=True)
        if fault == "reordered":
            lines.reverse()
        elif fault == "extra_row":
            lines.append(lines[0])
        elif fault == "repeated_key":
            lines[0] = b'{"id":0,' + lines[0][1:]
        else:
            event = json.loads(lines[0])
            event["peak"] = event["trace"][0][0] = 0.125
            lines[0] = encode(event)
        raw = b"".join(lines)
        path.write_bytes(raw)
        pins[index] = sha(raw)
    with pytest.raises(Invalid):
        lab.evaluate(root, baseline, pins)
    assert not case.out.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "filled",
        "exchanged",
        "report",
        "captured",
        "header",
        "flag",
        "echo",
        "changed_hole",
        "negative",
        "denominator",
        "key",
    ],
)
def test_only_bound_numeric_evidence_can_be_published(case, fault):
    def wrong(*args):
        runs, report = _validate(*args)
        if fault == "missing":
            runs["br"][1] = None
        elif fault == "filled":
            runs["bf"][510] = runs["bf"][0]
        elif fault == "exchanged":
            a = runs["ar"]
            a[0], a[1] = a[1], a[0]
        elif fault == "report":
            report["captures"]["br"]["sha256"] = report["captures"]["bf"]["sha256"]
        elif fault == "captured":
            report["baseline_keys"]["asr_input_sha256"] = "a" * 64
        elif fault == "header":
            report["slots"] = 1536.0
        elif fault == "flag":
            report["production_authorized_by_report"] = True
        elif fault == "echo":
            report["groups"]["all"]["marked"]["a"] = "fixture"
        elif fault == "changed_hole":
            report["changed_slots"] = [510]
        elif fault == "denominator":
            report["groups"]["all"]["unavailable"] -= 1
        elif fault == "key":
            report["groups"]["all"]["blind-vd86-0000"] = 1
        else:
            report["groups"]["all"]["marked"]["a"] = -1
        return runs, report

    case.metric.validated = wrong
    with pytest.raises(Invalid, match="^ft116_(positions|receipt|groups)$"):
        lab.evaluate(*case.args)
    assert not case.out.exists()


def _substitute(path):
    next_path = path.with_name("replacement")
    lab.store.publish(next_path, path.read_bytes())
    next_path.replace(path)


@pytest.mark.parametrize(
    "fault", ["stream", "build", "baseline", "adapter", "native", "capture", "metric"]
)
def test_input_replacement_with_identical_bytes_is_detected(case, fault):
    def changed(*args):
        result = _validate(*args)
        if fault == "metric":
            case.metric.__file__ = lab.__file__
        else:
            audio = lab.fresh.audio
            _substitute(
                {
                    "stream": case.folder / "af.jsonl",
                    "build": case.folder / "builds",
                    "baseline": case.baseline,
                    "adapter": case.root / audio.FOLDER / audio.INDEX,
                    "native": audio.native._path(case.root, "forward") / audio.INDEX,
                    "capture": case.root / lab.fresh.FOLDER / "reverse.jsonl",
                }[fault]
            )
        return result

    case.metric.validated = changed
    with pytest.raises(Invalid, match="^ft116_changed$"):
        lab.evaluate(*case.args)
    assert not case.out.exists()


@pytest.mark.parametrize(
    "fault", ["wrong", "resealed", "extra", "chmod", "late", "drift"]
)
def test_verify_checks_the_original_and_rebuilt_result_without_writing(case, fault):
    pin = lab.evaluate(*case.args)
    path = case.out / lab.onset.SUMMARY
    if fault == "wrong":
        pin = "0" * 64
    elif fault == "resealed":
        data = json.loads(path.read_bytes())
        data["source"]["fresh_prefix"] = "b" * 64
        path.write_bytes(encode(data))
        pin = sha(path.read_bytes())
    elif fault == "extra":
        lab.store.publish(case.out / "additional", b"{}")
    elif fault == "chmod":
        path.chmod(0o640)
    else:

        def late(*args):
            result = _validate(*args)
            _substitute(path if fault == "late" else case.folder / "ar.jsonl")
            return result

        case.metric.validated = late
    before = path.read_bytes()
    with pytest.raises(Invalid):
        lab.evaluate(*case.args, pin)
    assert path.read_bytes() == before
