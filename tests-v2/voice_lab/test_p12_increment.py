"""BA3-R uses fabricated posteriors in tests and never loads an acoustic model."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

import p12_increment as inc
from experiment import Invalid

OK = inc.ipa.Evidence(0.7, 0.5, 0.2, (0.01,) * len(inc.ipa.GAPS))
RIVAL = replace(OK, rival=0.8, anchored=0.1)
STALE = "0" * 64


@pytest.mark.parametrize(
    "score, expected",
    [
        (OK, [True, True, True]),
        (RIVAL, [True, True, False]),
        (replace(OK, base=0.024, anchored=0, coda=(0,) * 5), [True, False, False]),
        (replace(OK, coda=(0.0, 0.0, 0.0, 0.1, 0.49)), [True, True, False]),
    ],
)
def test_rule_and_rival_are_distinct(score, expected):
    assert inc.decisions(score) == dict(zip(inc.METHODS, expected, strict=True))


@pytest.mark.parametrize(
    "fields",
    [
        {"coda": (0,) * 4},
        {"coda": (0, 0.2, 0.1, 0.2, 0.4)},
        {"coda": (0, 0, 0, 0, 0.6)},
        {"base": 0.4},
        {"base": True},
        {"rival": -0.01},
        {"rival": float("inf")},
        {"anchored": float("nan")},
        {"base": 1.32},
        {"rival": "0.4"},
    ],
)
def test_valid_mass_required_for_all_branches(fields):
    with pytest.raises(Invalid, match="invalid_posterior"):
        inc.decisions(replace(OK, **fields))


def fake_engine(paths, threads, report):
    assert paths is None and threads == 2
    report["runtime"] = dict(provider="CPUExecutionProvider", threads=threads)
    return lambda pcm: OK if pcm[0] else RIVAL


def mock_bank():
    proof = {}
    cohort = [
        ("a", "action", True),
        ("b", "action", True),
        ("c", "control", False),
        ("d", "control", False),
    ]
    rows = []
    samples = []
    for key, kind, correct in cohort:
        samples.append(
            inc.source.Sample(key, bytes([int(key in "ac"), ord(key)]) * 320)
        )
        proof[key] = dict(named=key != "c")
        current = dict(
            correct=False, phase="control" if kind == "control" else "wake", flags=[]
        )
        sub = dict(correct=correct, flags=["effect"] if correct else [])
        rows.append(
            dict(
                id=key,
                cohort=kind,
                origin="new",
                local_off=kind == "action",
                profiles={
                    profile: dict(current=current, subordinate=sub)
                    for profile in inc.ba.PROFILES
                },
            )
        )
    return (
        None,
        {k: rows for k in inc.ba.GRID},
        {k: proof for k in inc.ba.GRID},
        samples,
    )


@pytest.fixture
def bank(monkeypatch):
    monkeypatch.setattr(inc.ipa, "Engine", fake_engine)
    monkeypatch.setattr(inc.source, "load", lambda root: mock_bank())
    monkeypatch.setattr(inc.source, "provenance", lambda: dict(stub=True))
    return mock_bank()


@pytest.fixture
def passes(bank):
    samples = bank[-1]
    return (
        samples,
        inc.pass_once(samples, None, False),
        inc.pass_once(samples, None, True),
    )


def test_projection_retains_original_denominators(bank, passes):
    _, rows, proof, _ = bank
    _, first, second = passes
    changes = inc.contrast(*passes)
    assert changes == dict(scores=[], decisions=[])
    scores = inc.matrix(rows, proof, first["readings"], changes)
    assert scores["all"] == scores["base"]
    for split in inc.ba.GRID:
        for profile in inc.ba.PROFILES:
            result = scores["selected"]["by_split"][split][profile]
            assert result["n"] == 4 and result["requests"] == 2 and result["kept"] == 2
            assert result["new_controls"] == 1 and result["named_controls"] == 0
            assert result["off_here"] == dict(n=2, baseline=0, gained=["a"], lost=["b"])
            assert result["new_actions"] == 1
    assert {"extra_controls", "lost"}.issubset(scores["selected"]["blockers"])
    assert list(first["readings"]) == list(reversed(second["readings"]))


@pytest.mark.parametrize("flip", [True, False])
def test_even_silent_score_drift_vetoes_all_methods(bank, passes, flip):
    _, rows, proof, _ = bank
    _, first, last = passes
    new = RIVAL if flip else replace(OK, base=0.8)
    last["readings"]["a"].update(score=inc.asdict(new), kept=inc.decisions(new))
    changes = inc.contrast(*passes)
    assert changes == dict(scores=["a"], decisions=["a"] if flip else [])
    scores = inc.matrix(rows, proof, first["readings"], changes)
    assert all("non_repeatable" in obj["blockers"] for obj in scores.values())


@pytest.mark.parametrize(
    "part",
    [
        "runtime",
        "sha",
        "order",
        "missing",
        "bool",
        "duration",
        "count",
        "direction",
        "quantile",
        "cpu",
    ],
)
def test_rejects_misaligned_records(part, passes):
    _, first, last = passes
    r = last["readings"]
    t = last["timing"]
    if part == "runtime":
        last["runtime"]["threads"] = 1
    if part == "sha":
        r["b"]["pcm"] = STALE
    if part == "order":
        t["pcm16_sequence_sha256"] = first["timing"]["pcm16_sequence_sha256"]
    if part == "missing":
        del r["a"]
    if part == "bool":
        r["a"]["kept"]["selected"] = 1
    if part == "duration":
        t["audio_ms"] += 1
    if part == "count":
        t["inference_ms"]["n"] -= 1
    if part == "direction":
        last["reverse"] = 1
    if part == "quantile":
        t["inference_ms"]["p50"] = 1e9
    if part == "cpu":
        t["cpu_ms"]["p99"] = float("nan")
    with pytest.raises(Invalid):
        inc.contrast(*passes)


@pytest.mark.parametrize(
    "platform, raw, kib",
    [("linux", 2049, 2049), ("darwin", 2049, 3), ("darwin", 2048, 2), ("darwin", 1, 1)],
)
def test_peak_rss_kib_is_normalized_once(
    tmp_path, bank, monkeypatch, platform, raw, kib
):
    def usage(who):
        assert who == inc.resource.RUSAGE_SELF
        return SimpleNamespace(ru_maxrss=raw)

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(inc.resource, "getrusage", usage)
    pin = inc.run(tmp_path, "ba3r-rss")
    report = json.loads((tmp_path / "ba3r-rss.json").read_bytes())
    assert report["peak_rss_kib_linux"] == kib
    monkeypatch.setattr(inc.resource, "getrusage", lambda *_: pytest.fail("new RSS"))
    assert inc.run(tmp_path, "ba3r-rss", pin) == pin


@pytest.mark.parametrize("raw", [True, 0, -1, 2.5])
def test_invalid_peak_rss_does_not_publish(tmp_path, bank, monkeypatch, raw):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        inc.resource, "getrusage", lambda *_: SimpleNamespace(ru_maxrss=raw)
    )
    with pytest.raises(Invalid, match="runtime"):
        inc.run(tmp_path, "ba3r-rss")
    assert not (tmp_path / "ba3r-rss.json").exists()


def test_verifier_reconstructs_report_without_inference(tmp_path, bank, monkeypatch):
    label = "ba3r-z"
    pin = inc.run(tmp_path, label)
    path = tmp_path / (label + ".json")
    monkeypatch.setattr(inc.ipa, "Engine", lambda *_: pytest.fail("model"))
    assert pin == inc.run(tmp_path, label, pin)
    with pytest.raises(Invalid):
        inc.run(tmp_path, label)
    data = json.loads(path.read_bytes())
    assert data["synthetic_only"] and data["production_authorized_by_report"] is False
    data["methods"]["selected"]["blockers"] = []
    path.write_bytes(inc.encode(data))
    with pytest.raises(Invalid):
        inc.run(tmp_path, label, pin)
    with pytest.raises(Invalid, match="mismatch"):
        inc.run(tmp_path, label, inc.sha(path.read_bytes()))


@pytest.mark.parametrize(
    "s", ["../out", "ba3r-", "/tmp/f", "ba3r-ª", "zz", "ba3r-" + "0" * 17]
)
def test_invalid_destination_before_model(s, tmp_path):
    with pytest.raises(Invalid):
        inc.run(tmp_path, s)


def test_pin_and_paths(tmp_path):
    file = tmp_path / "m"
    file.write_bytes(b"ok")
    link = tmp_path / "n"
    link.symlink_to(file)
    assert inc.source.read(tmp_path, "m", inc.sha(b"ok")) == b"ok"
    with pytest.raises(Invalid):
        inc.source.read(tmp_path, "m", STALE)
    with pytest.raises(Invalid):
        inc.source.read(tmp_path, "n", inc.sha(b"ok"))
    with pytest.raises(Invalid):
        inc.source.mapping(b'{"id":"a"}\n{"id":"a"}')
    with pytest.raises(Invalid):
        inc.source.mapping(b'{"id":"a","id":"b"}')
