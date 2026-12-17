"""BA22. Small synthetic BA16 bundle, real serializers and no subprocess."""

import json

import pytest

import addressed_candidate as target
from experiment import Invalid
from hybrid_run import encode, sha
import test_addressed_release_run as small

campaign, baseline, driver = small.campaign, small.baseline, small.driver


@pytest.fixture
def source(driver, monkeypatch):
    t = driver
    t.out = t.root / "ba16-r1"
    t.allow_double()
    pin = target.house.run(
        t.root,
        t.out,
        "ba16",
        "51",
        lambda: target.prior.load(t.root),
        target.prior.DEPS,
        brain=t.brain,
    )
    t.forbid()
    t.calls.clear()
    monkeypatch.setattr(target, "BASELINE", pin)
    monkeypatch.setattr(target, "PRODUCER", small.SOURCE)
    return t


@pytest.mark.parametrize(
    ("suite", "revision", "flags"),
    [("ba22", "52", []), ("ba23", "52f", ["--corrected"])],
)
def test_from_previous_release_to_new_binary_and_replay(
    source, monkeypatch, capsys, suite, revision, flags
):
    s = source
    out = s.root / (suite + "-1")

    def execute(brain, version, src, dest, pin, initial, mode):
        assert version == revision and brain == s.brain
        assert src.read_bytes() == (s.out / src.name).read_bytes()
        assert pin == sha(src.read_bytes())
        s.calls.append((dest.name, src.name, initial, mode))
        body = (s.out / dest.name).read_bytes()
        small._write(dest, body)
        return sha(body)

    monkeypatch.setattr(target.house.frozen, "execute", execute)
    plain = [str(s.root), str(out)]
    args = plain + flags
    assert target.main(args + ["--brain", str(s.brain)]) == 0
    raw = (out / "index.json").read_bytes()
    assert capsys.readouterr().out == sha(raw) + "\n"
    m = json.loads(raw)
    assert tuple(s.calls) == small._schedule()
    assert m["version"] == revision and m["suite"] == suite
    assert m["simulation"] == target.identity(revision)
    assert m["evidence"]["baseline"] == target.BASELINE
    assert m["evidence"]["baseline_git"] == target.identity("51")["commit"]
    assert m["outcome"]["blockers"] == small.BLOCKS
    assert m["outcome"]["comparison"]["distinct_waves"]["semantic"] == 0
    assert "addressed_candidate.py" in m["dependencies"]
    s.forbid()
    other = [] if flags else ["--corrected"]
    assert target.main(plain + other + ["--verify", sha(raw)]) == 1
    assert "_comparison_failed" in capsys.readouterr().err
    assert target.main(args + ["--verify", sha(raw)]) == 0
    assert capsys.readouterr().out == sha(raw) + "\n"
    assert target.main(args + ["--verify", sha(raw), "--producer", "b" * 40]) == 1
    assert capsys.readouterr().err == suite + "_comparison_failed\n"
    assert target.main(args + ["--verify", sha(raw), "--producer", small.SOURCE]) == 0
    assert capsys.readouterr().out == sha(raw) + "\n"
    small._write(out / small.LAST, b"{}")
    assert target.main(args + ["--verify", sha(raw)]) == 1
    assert capsys.readouterr().err == suite + "_comparison_failed\n"


@pytest.mark.parametrize(
    "fault",
    [
        "column",
        "receipt",
        "extra",
        "version",
        "physical",
        "blocker",
        "target",
        "swap",
        "exposure",
    ],
)
def test_reject_invalid_baseline_even_with_matching_external_pin(
    source, monkeypatch, fault
):
    d = source.out
    index = d / "index.json"
    r = json.loads(index.read_bytes())
    if fault == "column":
        small._write(d / small.ARM, b"{}")
    elif fault == "receipt":
        small._write(d / small.LAST, b"{}")
    elif fault == "extra":
        small._write(d / "extra.json", b"{}")
    elif fault == "version":
        r["version"] = "52"
    elif fault == "physical":
        r["physical_actions_measured"] = True
    elif fault == "blocker":
        r["outcome"]["blockers"].clear()
    elif fault == "target":
        r["simulation"]["concurrency"] = True
    elif fault == "swap":
        r["schedule"].reverse()
    elif fault == "exposure":
        r["outcome"]["comparison"]["distinct_waves"]["exposure_after"] = -1
    raw = encode(r)
    small._write(index, raw)
    monkeypatch.setattr(target, "BASELINE", sha(raw))
    error = {
        "column": "ac7_seal",
        "receipt": "ac7_seal",
        "blocker": "ba22_receipts",
        "exposure": "ba22_receipts",
    }.get(fault, "ba22_origin")
    with pytest.raises(Invalid, match=f"^{error}$"):
        target.load(source.root)


def test_baseline_external_pin_checked_before_evidence(source):
    path = source.out / "index.json"
    small._write(path, path.read_bytes() + b" ")
    with pytest.raises(Invalid, match="^ac7_seal$"):
        target.load(source.root)


def test_reference_and_test_binary_are_fixed():
    assert (
        target.BASELINE
        == "542742d9fac90ee01fd083e9c79f6dcbf5d5df6be8a9aa89ebffea781eca6664"
    )
    assert target.PRODUCER == "ab4f2965c2ab9583a2555e4c57eba4fa71462c62"
    assert target.identity("52") == {
        "commit": "7f4d90b84826350a6aa24f90d0b39f28c55950d4",
        "executable": "2b0c201ba98aa8f81ae18d76002023258205674c406e1b98adf2c291fe326c54",
        "concurrency": 4,
        "test": "synthetic_voice_transitions",
    }
