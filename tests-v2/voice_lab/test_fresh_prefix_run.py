"""FT116-I. Sparse synthetic VD86, real five-seal reconstruction, no engines."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import fresh_prefix
import fresh_prefix_run as lab
from hybrid_run import encode, sha
from test_dual_phase_events import F, publish
from test_fresh_detection import _streams
from test_fresh_measure import _install

native = lab.fresh.detection


def _prepare(root, *, extensions):
    pins = _install(root)
    if extensions:
        slots, events, _ = lab.fresh._read(root, pins)
        # One veto stays put, one travels with the extended clip. A separate
        # kind-5 witness carries a canary that must never reach the report.
        for pos in (0, 1, 508, 511):
            clip = publish(
                events[pos], 5 if pos == 511 else 1, first=31, last=64, tick=46
            )
            clip["leading_speech_cut"] = pos in (1, 508)
            samples = slots[pos][2][31 * F : 64 * F]
            clip["rms"] = float(
                np.float32(np.sqrt(np.square(samples, dtype=np.float64).mean()))
            )
        rows = {i: event for i, event in enumerate(events) if event}
        for i, (tag, raw) in enumerate(
            zip(lab.fresh.ORDERS, _streams(rows), strict=True)
        ):
            (root / lab.fresh.FOLDER / (tag + ".jsonl")).write_bytes(raw)
            pins[3 + i] = sha(raw)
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
            if extensions and k.startswith("b"):
                for pos, frames in ((0, 1), (508, 3)):
                    if event["id"] == native.label(pos):
                        event["clips"][0]["start"] -= frames * F
        data = b"".join(map(encode, events))
        lab.store.publish(folder / (k + ".jsonl"), data)
        streams.append(sha(data))
    return root, baseline, streams


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return _prepare(tmp_path_factory.mktemp("synthetic").resolve(), extensions=False)


@pytest.fixture(scope="module")
def extended(tmp_path_factory):
    return _prepare(tmp_path_factory.mktemp("paired").resolve(), extensions=True)


@pytest.fixture
def case(tmp_path, monkeypatch, source):
    previous, seal, pins = source
    root = tmp_path.resolve()
    shutil.copytree(previous, root, dirs_exist_ok=True)
    # Keep fault injection local to each test, but use the real scoring code.
    metric = SimpleNamespace(
        __file__=fresh_prefix.__file__,
        validated=fresh_prefix.validated,
        _groups=fresh_prefix._groups,
        _aggregate=fresh_prefix._aggregate,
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
    assert summary["source"]["fresh_prefix"] == lab.exp.digest(
        Path(fresh_prefix.__file__)
    )
    assert summary["result"]["readable"] == 7
    assert summary["result"]["changed_slots"] == []
    assert summary["result"]["groups"]["all"]["changed"] == 0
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


@pytest.mark.parametrize("origin", [__file__, None])
def test_original_identity_and_local_metric_only(monkeypatch, origin):
    assert (
        lab.BASELINE
        == "8b334090ebe3013c21c1159dfb98b653c3f842610af4d6c8bc372d6100e0a6b1"
    )
    assert lab.BUILDS_SHA == sha(lab.prefix.BUILDS)
    monkeypatch.setitem(sys.modules, "fresh_prefix", SimpleNamespace(__file__=origin))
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
        "fake_extension",
        "content_without_extension",
        "bad_position",
        "missing_id",
        "negative",
        "denominator",
        "key",
    ],
)
def test_only_bound_numeric_evidence_can_be_published(case, fault):
    def wrong(*args):
        runs, report = fresh_prefix.validated(*args)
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
        elif fault == "fake_extension":
            report["changed_slots"] = [0, 1]
        elif fault == "content_without_extension":
            for name in ("bf", "br"):
                runs[name][0]["guard"] += 1
                report["captures"][name].update(lab._keys(runs[name]))
        elif fault == "bad_position":
            runs["ar"][0] = 0
        elif fault == "missing_id":
            runs["ar"][0].pop("id")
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
    "fault", ["stream", "build", "baseline", "adapter", "native", "capture"]
)
def test_input_replacement_with_identical_bytes_is_detected(case, fault):
    def changed(*args):
        result = fresh_prefix.validated(*args)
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
            result = fresh_prefix.validated(*args)
            _substitute(path if fault == "late" else case.folder / "ar.jsonl")
            return result

        case.metric.validated = late
    before = path.read_bytes()
    with pytest.raises(Invalid):
        lab.evaluate(*case.args, pin)
    assert path.read_bytes() == before


@pytest.mark.parametrize("same", [False, True])
def test_metric_uses_content_identity_not_an_input_inode(case, same):
    path = case.root / "metric.py"
    lab.store.publish(path, b"synthetic source")
    case.metric.__file__ = str(path)
    before = path.stat().st_ino

    def changed(*args):
        result = fresh_prefix.validated(*args)
        _substitute(path)
        assert path.stat().st_ino != before
        if not same:
            path.write_bytes(b"different source")
        return result

    case.metric.validated = changed
    if same:
        assert lab.verified(*case.args)[3]["source"]["fresh_prefix"] == sha(
            path.read_bytes()
        )
    else:
        with pytest.raises(Invalid, match="^ft116_changed$"):
            lab.verified(*case.args)
    assert not case.out.exists()


def test_real_metric_and_pinned_acquisition_roundtrip(extended, monkeypatch):
    root, baseline, pins = extended
    assert lab._metric() is fresh_prefix
    monkeypatch.setattr(lab, "BASELINE", baseline)
    pin = lab.evaluate(*extended)
    _, raw = lab.onset._sealed(root / lab.OUT, pin)
    slots, old, runs, report = lab.verified(*extended, verify=pin)
    assert sha(encode(report)) == pin
    assert report["streams"] == dict(zip(lab.RUNS, pins, strict=True))
    result = report["result"]
    assert result["changed_slots"] == [0, 508]
    for pos, frames in ((0, 1), (508, 3)):
        assert slots[pos][1]["slot"] == pos
        assert old[pos]["clips"][0]["start"] == 31 * F
        for tag, rows in runs.items():
            count = 31 if tag.startswith("a") else 31 - frames
            assert rows[pos]["clips"][0]["start"] == count * F
            assert rows[pos]["clips"][0]["leading_speech_cut"] == (pos == 508)
    assert (
        b"synthetic-sentinel" in encode(old[511]) and b"synthetic-sentinel" not in raw
    )
    g = result["groups"]
    assert (g["all"]["published"], g["all"]["unpublished"]) == (4, 3)
    assert g["all"]["cut"] == 2 and g["all"]["changed_cut"] == 1
    assert g["all"]["added_frames"] == {"1": 1, "2": 0, "3": 1}
    assert g["all"]["marked"]["restored_samples"] == F + F // 4
    assert g["requests"]["changed"] == g["controls"]["changed"] == 1
    assert g["design/near/controls"]["changed_cut"] == 1
    assert g["design/far/requests"]["changed_cut"] == 0
    assert g["all"]["active"]["onset"] == dict(neither=2, gained=2, both=0, lost=0)


@pytest.fixture(scope="module")
def valid_report(extended):
    root, seal, pins = extended
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lab, "BASELINE", seal)
        slots, baseline, runs, report = lab.verified(*extended)
    original = json.loads(lab.onset._sealed(root / lab.fresh.OUT, seal)[1])
    return (fresh_prefix, slots, baseline, original, lab._schedule(pins), runs), report[
        "result"
    ]


@pytest.mark.parametrize(
    "positions", [[], [0], [1, 508], [508, 0], [0, 0], [False, 508], [-1], [1536]]
)
def test_exact_positions_not_just_a_count(valid_report, positions):
    args, result = valid_report
    with pytest.raises(Invalid, match="^ft116_groups$"):
        lab._check(*args, dict(result, changed_slots=positions))


@pytest.mark.parametrize(
    "alter",
    [
        lambda g: g.pop("controls"),
        lambda g: g.update(extra=g["all"]),
        lambda g: g.update(all=0),
        lambda g: g.update(all={}),
        lambda g: g["all"].pop("scheduled"),
        lambda g: g["all"].update(scheduled=1535),
        lambda g: g["all"].update(published={}, unpublished={}),
        lambda g: g["all"].update(unpublished=1),
        lambda g: g["all"].update(published=3, unpublished=4),
        lambda g: g["all"].update(changed=0),
        lambda g: g["all"].update(changed_cut=2),
        lambda g: g["all"]["added_frames"].update({"1": 0, "2": 2, "3": 0}),
        lambda g: g["controls"].update(changed=0),
        lambda g: g["design/near/controls"]["marked"]["complete"].update(
            both=1, gained=0
        ),
        lambda g: g["design/far/requests"]["active"].update(restored_slots=1),
        lambda g: g["all"].update(active={}),
        lambda g: g["all"]["active"].update(restored_samples=True),
    ],
)
def test_numeric_group_must_match_its_own_receipts(valid_report, alter):
    args, result = valid_report
    bad = deepcopy(result)
    alter(bad["groups"])
    with pytest.raises(Invalid, match="^ft116_groups$"):
        lab._check(*args, bad)


def test_per_group_change_counts_are_independent_of_the_metric(
    valid_report, monkeypatch
):
    args, result = valid_report
    bad = deepcopy(result)
    bad["groups"]["controls"]["changed"] = 0
    monkeypatch.setattr(fresh_prefix, "_aggregate", lambda *_: bad["groups"])
    with pytest.raises(Invalid, match="^ft116_groups$"):
        lab._check(*args, bad)
