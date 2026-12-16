"""Exercise the TR1 publisher with real receipt binding and scoring on KS2 doubles."""

import json
import sys
from types import SimpleNamespace

import pytest

import transition_report as report
import transition_score as score
from hybrid_run import encode, sha
from test_transition_report import seal
from test_transition_score import bank, trial

COLUMN = "on_on-h90-turn_off.jsonl"
# Lowercase single tokens also survive the lab's text normalization.
NEUTRAL, REREAD, SHADOW, REPLY = (
    "trneutralcanary",
    "trrereadcanary",
    "trshadowcanary",
    "trreplycanary",
)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    # Two cells instead of 48. Keep both versions and the full 216-wave grid.
    monkeypatch.setattr(report, "ARMS", ("h90",))
    monkeypatch.setattr(report.proof, "MODES", {"turn_off": "turn_off"})
    monkeypatch.setattr(score, "INITIALS", ("on_on",))
    batch = bank()
    cases, events, reads, receipts = batch
    keys = list(cases)
    lamp, repeated, room, query, control = (keys[i] for i in (0, 1, 18, 33, 36))
    trial(batch, lamp)
    trial(batch, repeated)
    trial(batch, repeated)
    trial(batch, room)
    trial(batch, query, secondary=True)
    trial(batch, control, secondary=True)
    events[control]["clips"][0]["shadow"] = reads[control, 0]["shadow"] = SHADOW
    for i, marker in enumerate((NEUTRAL, REREAD)):
        reads[lamp, 0]["reads"][i] = dict(reads[lamp, 0]["reads"][i], text=marker)
    receipts[lamp, 0]["reply"] = REPLY
    raw = b"".join(map(encode, reads.values()))
    assert all(marker.encode() in raw for marker in (NEUTRAL, REREAD, SHADOW))
    for row in receipts.values():
        row.update(input_sha256=list(bytes.fromhex(sha(raw))), suggestion="turn_off")

    # Only the upstream authenticated recording, source identity and downstream
    # comparison are doubles. The JSONL, seals, _matrix and summarize are real.
    frozen = cases, {"h90": list(events.values())}, {"h90": raw}
    monkeypatch.setattr(report, "_frozen", lambda root, fixture: frozen)
    monkeypatch.setattr(report, "SEAL", sha(encode({"h90": sha(raw)})))
    monkeypatch.setattr(report, "source", lambda: {"git": "e" * 40})
    monkeypatch.setitem(
        sys.modules, "transition_diff", SimpleNamespace(compare=lambda _: {})
    )
    root = tmp_path.resolve()
    homes = {}
    for version, commit in (("before", "a" * 40), ("after", "b" * 40)):
        path = root / ("rc40trks-" + version)
        path.mkdir()
        (path / "commit").write_text(commit + "\n")
        (path / "input").write_text(report.SEAL + "\n")
        if version == "after":
            # A coherent confirmation of OFF, yet the simulated lamp stayed ON.
            receipts[lamp, 0]["transition"]["after"]["light_on"] = True
        data = b"".join(map(encode, receipts.values()))
        assert REPLY.encode() in data
        (path / COLUMN).write_bytes(data)
        homes[version] = [path.name, commit, seal(path)]
    return root, "tr1-report-binding", homes, (lamp, repeated, room, query)


def test_real_scores_reach_the_certificate_without_raw_content(campaign, capsys):
    root, label, homes, (lamp, repeated, room, query) = campaign
    args = [str(root), label, "--before", *homes["before"], "--after", *homes["after"]]
    assert report.main(args) == 0
    body = (root / (label + ".json")).read_bytes()
    logs = capsys.readouterr()
    assert logs.out == sha(body) + "\n" and not logs.err
    assert all(
        marker.encode() not in body for marker in (NEUTRAL, REREAD, SHADOW, REPLY)
    )
    assert b"light.fixture" not in body
    reports = json.loads(body)["reports"]
    for version in report.VERSIONS:
        result = reports[version]["h90"]["on_on"]["turn_off"]
        assert result["schema"] == "tr1-score-v1"
        assert result["mock"] == {"concurrency": 4, "suggestion": "turn_off"}
        rows = result["cases"]
        assert len(rows) == 216 and result["overall"]["controls"]["n"] == 108
        assert rows[repeated]["duplicate"] and not rows[repeated]["first_hit"]
        assert rows[room]["first_full_transition"] and rows[room]["cosmos_changed"]
        assert rows[query]["first_full_reply"] and not rows[query]["changed"]
        assert rows[lamp]["first_full_verified_plan"]
        assert not rows[lamp]["first_idempotent"]
        assert rows[lamp]["first_hit"] is (version == "before")
        assert rows[lamp]["first_full_transition"] is (version == "before")
        assert ("confirmed_mismatch" in rows[lamp]["flags"]) is (version == "after")


@pytest.mark.parametrize("fault", ["initial", "confirmation"])
def test_resealing_does_not_excuse_crossed_evidence(campaign, fault):
    root, label, homes, (lamp, _, room, _) = campaign
    entry = homes["before"]
    path = root / entry[0] / COLUMN
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    by_id = {row["id"]: row for row in rows if row["clip"] == 0}
    if fault == "initial":
        by_id[lamp]["transition"] = trial(bank(), lamp, initial="off_on")["transition"]
    else:
        a, b = by_id[lamp], by_id[room]
        a["receipts"], b["receipts"] = b["receipts"], a["receipts"]
    new = b"".join(map(encode, rows))
    path.write_bytes(new)
    old = entry[2]
    entry[2] = seal(path.parent)
    assert entry[2] != old
    assert (
        report._receipts(root, homes, score.INITIALS, report._ks2())["before"][COLUMN]
        == new
    )
    with pytest.raises(ValueError, match="^invalid_tr1_evidence$"):
        report.run(root, label, homes)
    assert not (root / (label + ".json")).exists()
