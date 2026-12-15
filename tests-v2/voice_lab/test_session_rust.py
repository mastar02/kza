"""Explicit real Brain contract check using only script/UDS and loopback fixtures."""

import os
import tempfile
from pathlib import Path

import experiment as exp
import pytest
import session_brain as lab
import session_score as score
from ablate_transcript import write_rows
from bridge_proof_inputs import CLIP, COUNTERS
from test_paired_brain_rust import fixture


def wave(index, phrases, *, overlap=False):
    rows = []
    for i, (phrase, tail) in enumerate(phrases):
        start = i * 44800 if not overlap or i == 0 else 0
        r = fixture(0, phrase)
        samples = r["samples"] if not overlap or i == 0 else 41000
        rows.append(
            dict(
                r,
                id=f"tune-90-{index:03}-0",
                clip=i,
                command_tail=tail,
                start=start,
                end=start + samples,
                samples=samples,
                paired_source={"method": "current"},
                shadow_ms=0,
            )
        )
    return rows


@pytest.mark.skipif(
    os.environ.get("KZA_SESSION_RUST_TEST") != "1",
    reason="requires Cargo offline, UDS and loopback mocks",
)
def test_real_session_contract_and_replay_without_recapture(monkeypatch):
    monkeypatch.setenv("CARGO_BUILD_JOBS", "1")
    monkeypatch.setenv("NEXA_LAB_SUGGESTION", "turn_on")
    a = wave(0, [("prendé la luz", "quiet"), ("¿cómo está la luz?", "unknown")])
    b = wave(1, [("prendé la luz", "continued"), ("prendé la luz", "quiet")])
    c = wave(2, [("prendé el escritorio", "quiet"), ("apagá el escritorio", "quiet")])
    d = wave(3, [("¿qué hora es?", "unknown"), ("apagá la luz", "quiet")], overlap=True)
    d[1].update(
        kind=5, shadow="Nexa, apagá la luz", score=0.93, leading_speech_cut=True
    )
    e = wave(
        4, [("poné la luz al 40 por ciento", "quiet"), ("¿cómo está la luz?", "quiet")]
    )
    groups = (a, b, c, d, e)
    decisions = {(r["id"], r["clip"]): r for group in groups for r in group}
    events = {
        g[0]["id"]: dict(
            dict.fromkeys(COUNTERS, 0), clips=[{k: r[k] for k in CLIP} for r in g]
        )
        for g in groups
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = exp.outside(Path(tmp))
        path = root / "current.decisions.jsonl"
        write_rows(path, decisions.values())
        run = dict(steps=[], artifacts={path.name: exp.digest(path)})
        plans = {}
        for arm in ("isolated", "single", "repeat"):
            rows, again = lab.simulate(
                run, root, "current", "silent", arm, events, decisions
            )
            assert len(rows) == 10 and len(again) == (10 if arm == "repeat" else 0)
            assert all(
                not score.replay_flags(r)["replay_violation"] for r in again.values()
            )
            plans[arm] = [r["posts"] for r in rows.values()]
            assert (
                len(rows[c[0]["id"], 0]["posts"])
                == len(rows[c[0]["id"], 1]["posts"])
                == 2
            )
            assert not rows[b[0]["id"], 0]["posts"] and rows[b[0]["id"], 1]["confirmed"]
            for group in (a, e):
                key = group[0]["id"]
                reading = rows[key, 1]
                if arm == "isolated":
                    assert "apagada" in reading["reply"]
                else:
                    assert "encendida" in reading["reply"]
                    segments = [
                        dict(
                            onset=r["start"],
                            end=r["end"],
                            request=True,
                            action=i == 0,
                            expected=label,
                        )
                        for i, (r, label) in enumerate(
                            zip(
                                group,
                                ["on" if group == a else "forty", "state"],
                                strict=True,
                            )
                        )
                    ]
                    stats = score.evaluate(
                        events[key],
                        segments,
                        [rows[key, i] for i in range(2)],
                        [again.get((key, i)) for i in range(2)],
                    )
                    assert stats["both_correct"]
            if arm != "isolated":
                one, two = [rows[d[0]["id"], i]["session"] for i in range(2)]
                assert (
                    one["now_ms"] == two["now_ms"] and one["wake_ms"] == two["wake_ms"]
                )
        assert plans["isolated"] == plans["single"] == plans["repeat"]
        assert all(s["exit"] == 0 for s in run["steps"])
