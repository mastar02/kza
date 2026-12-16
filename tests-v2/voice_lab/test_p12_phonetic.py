"""BA3-C, pure synthetic clocks and pinned IO with no neural models."""

import hashlib
import json
import struct
import sys
from dataclasses import asdict
from importlib import import_module
from types import SimpleNamespace

import pytest

from experiment import Invalid

np = pytest.importorskip("numpy")
lab = import_module("p12_phonetic")
score = lab.results
F = score.FRAME
GATE = int(np.float32(0.9).view(np.uint32))
RUNTIME = dict(
    arch="test",
    numpy="test",
    onnxruntime="test",
    python="test",
    threads=2,
    provider="CPUExecutionProvider",
)


def evidence(keep=True):
    return dict(base=0.8, anchored=0.6 if keep else 0.0, coda=[0.0] * 5, rival=0.2)


def obs(length, first, keep=True, extra=False):
    start = 1 if extra else 12
    n = (length + F - 1) // F + (10 if extra else 0)
    scores = [0] * (n - start + 1)
    if first is not None:
        scores[first - start] = GATE
    return dict(scores=scores, evidence=evidence(keep), p12_ns=[3, 2], ipa_ns=[5, 7])


@pytest.mark.parametrize(
    "extra,first", [(True, 1), (True, 33), (True, None), (False, 12), (False, 22)]
)
def test_p12_same_history_as_sealed_runner(extra, first):
    n = 22 * F + int(extra)
    raw = np.arange(n, dtype="<i2").tobytes()
    front = []

    def stream(pcm):
        front.append(pcm)
        return np.arange(1, len(pcm) // F + 1)

    def head(window):
        assert len(window) == 12
        t = window[-1] - (30 if extra else 0)
        # Crossing in the warm-up must not become an observation.
        return lab.wake.GATE_F32 if t in (0, first) else 0.0

    pair = object.__new__(lab.padded.Pair)
    pair.frontend = stream
    pair.heads = {"reference": head}
    pair.times = {"reference": []}
    reference = pair(raw, padded=extra)["reference"]
    bits = lab._p12(raw, extra, stream, head)
    assert np.array_equal(front[0], front[1])
    assert front[0].dtype == np.float32
    assert score.crossing(bits, n, extra) == reference["first"] == first
    if not extra:
        prior = lab.hf.runner.p12_scores(stream(front[0]), head)
        assert prior[11:].view("<u4").tolist() == bits


def test_only_original_bytes_to_phonetic_engine(monkeypatch):
    received = []
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(disable_telemetry_events=lambda: None),
    )
    monkeypatch.setattr(lab.wake, "Stream", lambda _: lambda x: range(len(x) // F))
    monkeypatch.setattr(lab.wake, "detector", lambda _: lambda __: 0.0)

    def engine(paths, threads, details):
        assert paths == {"checked": "ipa"} and threads == 2
        details["runtime"] = RUNTIME

        def call(raw):
            received.append(raw)
            return lab.ipa.Evidence(**evidence())

        return call

    monkeypatch.setattr(lab.ipa, "Engine", engine)
    info, observe = lab._engines({lab.wake.REFERENCE: None}, {"checked": "ipa"})
    score.check_runtime(info)
    raw = b"\x01\x80" * (19 * F + 127)
    result = observe(raw, True)
    assert received == [raw] and result["scores"] == [0] * 30
    assert score.accepted(result["evidence"])


def test_strict_threshold_and_coda():
    assert score.crossing([GATE - 1, GATE, GATE + 1], 14 * F, False) == 13
    e = dict(evidence(), anchored=0.025, rival=0.0)
    assert score.accepted(e)
    assert not score.accepted(dict(e, rival=0.10))
    assert not score.accepted(dict(e, coda=[0.0] * 4 + [0.001]))


@pytest.mark.parametrize(
    "update",
    [
        dict(base=0.1),
        dict(base=True),
        dict(rival=float("nan")),
        dict(coda=[0.0] * 4),
        dict(coda=[0.0, 0.0, 0.0, 0.01, 0.0]),
        dict(coda=[0.0] * 4 + [0.7]),
        dict(extra=True),
    ],
)
def test_bad_ipa(update):
    with pytest.raises(Invalid):
        score.accepted(dict(evidence(), **update))


@pytest.mark.parametrize(
    "bits",
    [[True], [], [0, 0], [-1], [2**32], [0x7F800000], [0x7FC00000], [0xBF000000]],
)
def test_bad_score(bits):
    with pytest.raises(Invalid):
        score.crossing(bits, 12 * F, False)


@pytest.mark.parametrize(
    "first,when,mark",
    [
        (None, "missing", "missing"),
        (32, "premature", "before"),
        (34, "in_window", "during"),
        (50, "in_window", "after"),
        (51, "late", "after"),
    ],
)
def test_causes_not_new_timestamps(first, when, mark):
    meta = dict(
        bank="hf2",
        onset=32 * F,
        end=40 * F,
        samples=80 * F,
        name_onset=33 * F,
        name_end=35 * F,
    )
    keep = score.decision(meta, obs(80 * F, first))
    assert keep["mark"] == mark and keep["joint"] == keep["p12"] == when
    assert keep["earliest"] == ("late" if first else "missing")
    veto = score.decision(meta, obs(80 * F, first, False))
    assert veto["p12"] == when and veto["joint"] == veto["earliest"] == "missing"


def test_identical_suffix_requires_identical_series_not_just_decision():
    acc = score.Summary()
    raw = bytes(2 * 20 * F)
    first = score.named("direct", 0, 0, "Nexa", "whole", 20 * F)
    twin = score.named("partial", 0, 0, "quote", "removed", 20 * F)
    item = obs(20 * F, 8, extra=True)
    acc.add(first, raw, item)
    item["scores"][-1] = 1
    with pytest.raises(Invalid, match="different_twins"):
        acc.add(twin, raw, item)
    with pytest.raises(Invalid, match="missing_twin"):
        score.Summary().add(twin, raw, item)


def test_wave_readers_and_sealed_history(tmp_path, monkeypatch):
    root = tmp_path.resolve()

    def publish(file, data):
        path = root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return lab.sha(data)

    fit = dict(
        schema="nexa-ctc-crops-v1",
        stage="done",
        status="completed",
        synthetic_only=True,
        production_authorized_by_report=False,
        artifacts=lab.ipa.PINS,
        fit={"selected": asdict(score.RULE)},
        profiles={
            "2": {
                "controls": dict(
                    calibrated={"held": True}, pcm16_sequence_sha256=lab.SEQUENCE
                )
            }
        },
    )
    old = dict(
        cases=512,
        bank=dict(
            manifest_sha256=lab.PINS[lab.HF + "/manifest.json"],
            waves_sha256=lab.hf.WAVES,
        ),
        rows={c.key: dict(frames=80, first=dict(p12=37)) for c in lab.hf.fw.grid()},
    )
    for file, item in ((lab.FIT, fit), (lab.EARLIER, old)):
        monkeypatch.setitem(lab.PINS, file, publish(file, lab.encode(item)))
    assert lab._history(root)[0] == {"held": True}
    fit["fit"]["selected"]["gap"] = 6
    pin = publish(lab.FIT, lab.encode(fit))
    with pytest.raises(Invalid, match="hash_mismatch"):
        lab._history(root)
    monkeypatch.setitem(lab.PINS, lab.FIT, pin)
    with pytest.raises(Invalid, match="frozen_ipa"):
        lab._history(root)

    case = next(lab.hf.fw.grid())
    meta, data = lab.hf.fw.render(case, lambda *_: np.tile([0.02, -0.025], 4000))
    path = f"{lab.HF}/{case.key}.wav"
    entries = {
        case.key: dict(metadata=meta, sha256=publish(path, lab.hf.bankio.to_wave(data)))
    }
    monkeypatch.setattr(lab.hf.fw, "grid", lambda: [case])
    monkeypatch.setattr(lab.names, "grid", lambda: [])
    assert list(lab._signals(root, {}, entries)) == [(score.fresh(case, meta), data)]
    publish(path, lab.hf.bankio.to_wave(data[::-1]))
    with pytest.raises(Invalid, match="hash_mismatch"):
        list(lab._signals(root, {}, entries))


def synthetic(*args):
    # Simple interchangeable fakes for the two input readers. The low bit
    # carries the double's IPA result and all signals have a P12 first hit.
    for v, t, stem in lab.names.grid():
        for i, (key, tag, view) in enumerate(lab.names.layout()):
            code = 0 if view == "removed" else i
            stamp = 2 * (v * 1000 + t * 100 + code) + int(code == 0)
            raw = struct.pack("<h", stamp) * (20 * F)
            yield score.named(stem + key, v, t, tag, view, 20 * F), raw
    for i, c in enumerate(lab.hf.fw.grid()):
        keep = c.group != "phonetic"
        raw = struct.pack("<h", 2 * (i + 4000) + int(keep)) * (80 * F)
        h = dict(
            onset=32 * F, end=40 * F, samples=80 * F, name_onset=None, name_end=None
        )
        yield score.fresh(c, h), raw


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    out = root / "rc40ba3c1"
    digest = hashlib.sha256()
    rows = []
    for meta, raw in synthetic():
        if meta["bank"] == "names":
            digest.update(len(raw).to_bytes(8, "little"))
            digest.update(raw)
            rows.append((meta["tag"], meta["view"], bool(raw[0] & 1)))
    monkeypatch.setattr(lab, "SEQUENCE", digest.hexdigest())
    control = lab.names.summarize(rows, bool)
    control["twin_name_hit"] = control.pop("whole_name_recall")
    old = {c.key: (80, 37) for c in lab.hf.fw.grid()}
    state = ({"source": {"git": "f" * 40}}, {}, (), (), (control, old))

    def infer(raw, extra):
        return obs(len(raw) // 2, 8 if extra else 37, bool(raw[0] & 1), extra)

    info = dict(runtime=RUNTIME, p12_load=[1, 2], ipa_load=[3, 4])
    monkeypatch.setattr(lab, "_inventory", lambda _: state)
    monkeypatch.setattr(lab, "_signals", synthetic)
    monkeypatch.setattr(lab, "_engines", lambda: (info, infer))
    return root, out, state


def test_full_grid_and_cli_replay_no_ort(campaign, monkeypatch, capsys):
    root, out, _ = campaign
    argv = [str(root), str(out)]
    assert lab.main(argv) == 0
    seal = capsys.readouterr().out.strip()
    monkeypatch.setattr(lab, "_engines", lambda: pytest.fail("no inference in verify"))
    assert lab.main([*argv, "--verify", seal]) == 0
    raw = (out / "report.json").read_bytes()
    assert lab.sha(raw) == seal
    report = json.loads(raw)
    result = report["summary"]
    a, b = result["groups"]["names"], result["groups"]["hf2"]
    assert not result["blockers"] and not report["production_authorized_by_report"]
    assert a["twin"]["joint"] == 72 and a["negative"]["joint"] == 0
    assert a["truncated"]["n"] == 192 and a["keep"]["n"] == 3
    assert b["negative"]["joint"] == 64 and b["named_nonorder"]["joint"] == 64
    assert b["order"]["joint_in_window"] == 128 and b["query"]["joint_in_window"] == 64
    assert b["request"]["earliest_late"] == 192
    assert result["hf2_pairs"]["p12"]["both"] == 192
    assert result["hf2_pairs"]["joint"]["request_only"] == 192
    assert result["cost"]["overall_p12"]["wall_ms"]["n"] == 1040
    assert lab.main(argv) == 2 and lab.main([*argv, "--verify", "0" * 64]) == 2
    path = out / "report.json"

    def invalid(data):
        raw = lab.encode(data)
        path.write_bytes(raw)
        assert lab.main([*argv, "--verify", lab.sha(raw)]) == 2

    invalid(None)
    report["rows"].reverse()
    invalid(report)
    report["rows"].reverse()
    report["summary"]["groups"]["hf2"]["request"]["n"] = 193
    invalid(report)
    path.write_bytes(raw)
    (out / "extra").touch()
    assert lab.main([*argv, "--verify", seal]) == 2


def test_negative_conclusions_publish_but_drift_never_does(campaign, monkeypatch):
    root, out, state = campaign
    info, observe = lab._engines()

    def bad_on_hf(raw, extra):
        item = observe(raw, extra)
        if not extra:
            item["evidence"] = evidence(struct.unpack_from("<h", raw)[0] != 8001)
        return item

    monkeypatch.setattr(lab, "_engines", lambda: (info, bad_on_hf))
    seal = lab.run(root, out)
    result = lab.load_verified(root, out, seal)["summary"]
    assert result["blockers"] == ["hf2_lost_timely", "hf2_no_strict_reduction"]
    assert result["issues"]["hf2_request_timely_vetoed"] == ["hf2-0-00-0"]
    state[-1][1]["hf2-0-00-0"] = (80, 38)
    second = root / "rc40ba3c2"
    with pytest.raises(Invalid, match="reference_mismatch"):
        lab.run(root, second)
    assert not second.exists()


def test_inventory_mutation_stops_publication(campaign, monkeypatch):
    root, out, state = campaign
    states = iter([state, ({"source": {"git": "0" * 40}}, *state[1:])])
    monkeypatch.setattr(lab, "_inventory", lambda _: next(states))
    with pytest.raises(Invalid, match="inventory_changed"):
        lab.run(root, out)
    assert not out.exists()


def test_wrong_earlier_ipa_never_qualifies(campaign):
    root, out, state = campaign
    state[-1][0]["twin_name_hit"]["hits"] = 0
    with pytest.raises(Invalid, match="ipa_reference_drift"):
        lab.run(root, out)
    assert not out.exists()


@pytest.mark.parametrize("bank", [lab.NAMES, lab.HF])
@pytest.mark.parametrize("as_file", [False, True])
def test_bank_must_be_a_directory(tmp_path, bank, as_file):
    root = tmp_path.resolve()
    folder = root / bank
    if as_file:
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.write_bytes(b"")
    with pytest.raises(Invalid, match="^inventory$"):
        lab._add_bank({}, root, bank, {})


@pytest.mark.parametrize("bank", [lab.NAMES, lab.HF])
def test_closed_bank_inventory_checks_extra_files_metadata_and_collisions(
    tmp_path, monkeypatch, bank
):
    root = tmp_path.resolve()
    folder = root / bank
    folder.mkdir(parents=True)
    for name in (
        ["manifest.json", "run.json"] if bank == lab.NAMES else ["manifest.json"]
    ):
        (folder / name).write_bytes(b"{}")
        monkeypatch.setitem(lab.PINS, bank + "/" + name, lab.sha(b"{}"))
    wave = folder / "one.wav"
    wave.write_bytes(b"test")
    rows = {"one": lab.sha(b"test")}
    paths = {}
    lab._add_bank(paths, root, bank, rows)
    assert paths == {"one": wave}
    with pytest.raises(Invalid, match="duplicate_inventory_key"):
        lab._add_bank(paths, root, bank, rows)
    extra = folder / "extra"
    extra.mkdir()
    with pytest.raises(Invalid, match="inventory"):
        lab._add_bank({}, root, bank, rows)
    extra.rmdir()
    (folder / name).write_bytes(b"changed")
    with pytest.raises(Invalid, match="metadata_changed"):
        lab._add_bank({}, root, bank, rows)


@pytest.mark.parametrize("occupied", [False, True])
def test_publication_failure_removes_only_empty_output(campaign, monkeypatch, occupied):
    root, out, _ = campaign

    def fail(path, data):
        if occupied:
            path.write_bytes(b"other")
        raise OSError("interrupted")

    monkeypatch.setattr(lab.hf.bankio, "publish", fail)
    with pytest.raises(OSError, match="interrupted"):
        lab.run(root, out)
    assert out.exists() == occupied
    if occupied:
        assert (out / "report.json").read_bytes() == b"other"
