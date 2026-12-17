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


def test_from_previous_release_to_new_binary_and_replay(source, monkeypatch, capsys):
    s = source
    out = s.root / "ba22-1"

    def execute(brain, version, src, dest, pin, initial, mode):
        assert version == "52" and brain == s.brain
        assert src.read_bytes() == (s.out / src.name).read_bytes()
        assert pin == sha(src.read_bytes())
        s.calls.append((dest.name, src.name, initial, mode))
        body = (s.out / dest.name).read_bytes()
        small._write(dest, body)
        return sha(body)

    monkeypatch.setattr(target.house.frozen, "execute", execute)
    args = [str(s.root), str(out)]
    assert target.main(args + ["--brain", str(s.brain)]) == 0
    raw = (out / "index.json").read_bytes()
    assert capsys.readouterr().out == sha(raw) + "\n"
    m = json.loads(raw)
    assert tuple(s.calls) == small._schedule()
    assert m["version"] == "52" and m["suite"] == "ba22"
    assert m["simulation"] == target.identity("52")
    assert m["evidence"]["baseline"] == target.BASELINE
    assert m["evidence"]["baseline_git"] == target.identity("51")["commit"]
    assert m["outcome"]["blockers"] == small.BLOCKS
    assert m["outcome"]["comparison"]["distinct_waves"]["semantic"] == 0
    assert "addressed_candidate.py" in m["dependencies"]
    s.forbid()
    assert target.main(args + ["--verify", sha(raw)]) == 0
    assert capsys.readouterr().out == sha(raw) + "\n"
    small._write(out / small.LAST, b"{}")
    assert target.main(args + ["--verify", sha(raw)]) == 1
    assert capsys.readouterr().err == "ba22_comparison_failed\n"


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
    with pytest.raises(Invalid):
        target.load(source.root)
