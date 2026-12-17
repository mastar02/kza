"""WN1. Artificial ticks and a miniature BA15 archive with both replays."""

from dataclasses import replace
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_addressed_inputs as ba15
from test_wake_onset_gate import below, f32, tick
import wake_sequence_ceiling as w

lab = ba15.lab


def _wave(first=30):
    return [tick()] * first + [tick(800, 0.35)] * 18 + [tick()] * 26


@pytest.mark.parametrize(
    "n,expected",
    [(45, "short_pulse"), (46, "short_wait"), (48, "short_wait"), (49, "opportunity")],
)
def test_one_pulse_only_and_no_right_padding(n, expected):
    result = w.evaluate(_wave()[:n])
    assert (result["first_vad"], result["pulse"], result["fire"]) == (30, 45, 48)
    assert result["result"] == expected


def test_p12_does_not_anchor_and_a_weak_first_vad_is_never_replaced():
    ticks = _wave()
    assert w.evaluate([tick()] * 80)["result"] == "no_vad"
    assert w.evaluate(ticks) == w.evaluate([replace(t, probe=0.0) for t in ticks])
    ticks[8] = tick(1, below(0.35))
    assert w.evaluate(ticks)["result"] == "opportunity"
    ticks[8] = tick(1, 0.35)
    result = w.evaluate(ticks)
    assert (result["first_vad"], result["fire"]) == (8, 26)
    assert result["result"] == "onset_veto"
    assert result["reasons"] == ["no_recent_vad", "sparse_vad", "no_strong_pair"]


def test_full_history_alone_is_not_the_left_margin():
    assert w.evaluate(_wave(6))["reasons"] == ["no_left_margin"]
    assert w.evaluate(_wave(7))["result"] == "opportunity"
    assert "short_history" in w.evaluate(_wave(5))["reasons"]


@pytest.mark.parametrize(
    "i,when",
    [
        (0, "before"),
        (44, "before"),
        (45, "pulse"),
        (46, "wait"),
        (47, "wait"),
        (48, "fire"),
        (49, "after"),
    ],
)
@pytest.mark.parametrize("head,limit", [("primary", 0.4), ("bank", 0.55)])
def test_ordinary_f32_precedence_through_fire(i, when, head, limit):
    ticks = _wave()
    ticks[i] = replace(ticks[i], **{head: below(limit)})
    assert w.evaluate(ticks)["heads"] == "none"
    ticks[i] = replace(ticks[i], **{head: f32(limit)})
    result = w.evaluate(ticks)
    assert result["first"] == result["heads"] == head
    assert result["when"] == when
    assert result["result"] == ("opportunity" if i == 49 else "ordinary")


def test_ordinary_closure_dominates_no_voice_cutoff_and_an_onset_veto():
    simultaneous = tick(bank=0.55, primary=0.4)
    r = w.evaluate([simultaneous])
    assert (r["first"], r["when"], r["result"]) == ("both", "without_vad", "ordinary")
    ticks = _wave(6)
    ticks[21:23] = [tick(bank=0.55), simultaneous]
    for current in (ticks[:23], ticks):
        r = w.evaluate(current)
        assert (r["first"], r["heads"], r["result"]) == ("bank", "both", "ordinary")
        assert not r["reasons"]


def test_last_five_frames_and_four_total_exclude_fire():
    ticks = [tick()] * 49
    for i in (30, 31, 32, 43, 48):
        ticks[i] = tick(900, 0.35)
    assert w.evaluate(ticks)["result"] == "opportunity"
    ticks[43], ticks[42] = ticks[42], ticks[43]
    assert w.evaluate(ticks)["reasons"] == ["no_recent_vad"]
    ticks[42] = tick()
    assert w.evaluate(ticks)["reasons"] == ["no_recent_vad", "sparse_vad"]


def test_floor_is_bounded_idle_only_and_uses_strict_and_inclusive_limits():
    # The last 125 eligible levels are exactly 100 S16 units. 3x is
    # inclusive. A gap breaks the strong pair even with plenty of weak VAD.
    ticks = [tick(1)] * 125 + [tick(100)] * 125 + [tick(299, 0.35)] * 19
    ticks[250] = ticks[252] = tick(300, 0.35)
    assert w.evaluate(ticks)["reasons"] == ["no_strong_pair"]
    ticks[251] = tick(300, 0.35)
    assert w.evaluate(ticks)["result"] == "opportunity"
    ticks[244] = tick(180)
    assert w.evaluate(ticks)["reasons"] == ["loud_head"]
    ticks[244] = tick(179)
    assert w.evaluate(ticks)["result"] == "opportunity"
    # Discard a high, non-eligible background at exactly 0.20. With too
    # little history the floor defaults to 0.002.
    ticks = [tick(600, 0.2)] * 24 + [tick()] * 6 + [tick(200, 0.35)] * 19
    assert w.evaluate(ticks)["result"] == "opportunity"
    ticks[:24] = [tick(600, below(0.2))] * 24
    assert w.evaluate(ticks)["reasons"] == ["no_strong_pair"]


def _matrix():
    # Duplicate only the historical denominators, not the acquisition.
    ready = w.evaluate(_wave())
    early = w.evaluate([tick(primary=0.4)] + _wave())
    rows = []
    others = 0
    for i, case in enumerate(w.ai.bank.grid()):
        item = case["item"]
        if item == 0:
            published = sum(r["item"] == 0 for r in rows) >= 7
        else:
            published = item < 12 and others >= 95
            others += item < 12
        history = "published" if published else "undetected"
        if i == 5:
            history = "detected_only"
        rows.append(
            (early if published else ready)
            | dict(
                category=case["category"],
                item=item,
                history=history,
                profile=case["profile"],
                voice=case["voice_index"],
                frames=124 + (i < 501),
            )
        )
    return rows


def test_all_six_categories_three_historical_states_and_seven_absences():
    rows = _matrix()
    report = w.summarize(rows)
    assert not report["discard"] and len(report["literal_grid"]) == 16
    assert report["missing_literal"]["opportunity_clear"] == 7
    assert report["missing_requests"]["waves"] == 102
    assert report["named_controls"]["opportunity_clear"] == 384
    assert report["unnamed_controls"]["opportunity_clear"] == 576
    assert report["all"]["by_history"]["detected_only"]["waves"] == 1
    assert report["all"]["by_history"]["published"]["waves"] == 90
    assert report["all"]["by_history"]["undetected"]["waves"] == 1061
    assert sum(g["waves"] for g in report["categories"].values()) == 1152
    assert report["decisions_sha256"] == sha(encode(rows))
    assert b"blind-" not in encode(report) and b"Nexa" not in encode(report)


def test_later_crossing_is_reported_but_cannot_prevent_discard():
    rows = _matrix()
    ticks = _wave()
    ticks[49] = tick(bank=0.55)
    for row in rows:
        if row["item"] == 0 and row["history"] == "undetected":
            row.update(w.evaluate(ticks) | dict(frames=row["frames"]))
    report = w.summarize(rows)
    assert report["discard"] and report["missing_literal"]["opportunity_late"] == 7
    assert report["missing_requests"]["opportunity_clear"] == 95


@pytest.mark.parametrize(
    "key,value",
    [("frames", 123), ("history", "published"), ("voice", 1), ("category", "quoted")],
)
def test_inventory_or_history_drift(key, value):
    rows = _matrix()
    rows[0][key] = value
    with pytest.raises(Invalid, match="wn1_population"):
        w.summarize(rows)


def _seal(lab, monkeypatch):
    root, native, replay = ba15._publish(lab)
    monkeypatch.setattr(w.acquisition, "NATIVE", native)
    monkeypatch.setattr(w.acquisition, "PRODUCER", replay[2:])
    monkeypatch.setattr(w, "REPLAY", replay[1])
    return root


def test_miniature_both_banks_and_passes_use_current_only(lab, monkeypatch):
    root = _seal(lab, monkeypatch)
    rows, seals = w._measure(root)
    assert [r["result"] for r in rows] == ["no_vad", "no_vad"]
    assert [r["history"] for r in rows] == ["undetected", "undetected"]
    assert seals["cache"] == sha((root / w.ai.NATIVE / "ba15-bank-a.json").read_bytes())
    assert seals["manifest"] == w.ai.MANIFEST
    with pytest.raises(Invalid, match="wn1_population"):
        w.summarize(rows)
    changed = root / w.ai.REPLAY / "reverse-ba15-bank-a-current.jsonl"
    changed.write_bytes(changed.read_bytes() + b" ")
    with pytest.raises(Invalid, match="file_identity"):
        w._measure(root)


def test_resealed_divergence_in_current_is_not_a_choice_of_pass(lab, monkeypatch):
    next(iter(lab.runs[1]["current"].values()))["guard"] = 1
    with pytest.raises(Invalid, match="wn1_trace"):
        w._measure(_seal(lab, monkeypatch))


def test_private_cli_recomputes_and_never_overwrites(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    root.chmod(0o700)
    out = root / "wn1-test.json"
    args = [str(root), str(out)]
    rows = _matrix()
    monkeypatch.setattr(w, "_measure", lambda _: (rows, {}))
    monkeypatch.setattr(w.exp, "source", lambda: {"git": "2" * 40})
    assert w.main(args) == 0
    seal = capsys.readouterr().out.strip()
    raw = out.read_bytes()
    assert sha(raw) == seal and not json.loads(raw)["production_authorized_by_report"]
    assert w.main(args + ["--verify", seal]) == 0
    assert capsys.readouterr().out.strip() == seal
    assert w.main(args) == 1
    assert w.main(args + ["--verify", "0" * 64]) == 1
    rows[-1]["first_vad"] += 1  # Same totals, different witness.
    assert w.main(args + ["--verify", seal]) == 1
    assert out.read_bytes() == raw
    with pytest.raises(Invalid, match="wn1_path"):
        w.run(root, root.parent / out.name)
    with pytest.raises(Invalid, match="wn1_plan"):
        monkeypatch.setattr(w, "PLAN", "0" * 64)
        w.run(root, root / "wn1-new.json")
    assert not (root / "wn1-new.json").exists()
    console = capsys.readouterr()
    assert console.out == "" and console.err == "WN1 rejected\n" * 3


@pytest.mark.parametrize("drift", ["scores", "frame", "order"])
def test_current_rebound_against_each_sealed_signal(lab, monkeypatch, drift):
    root = _seal(lab, monkeypatch)
    read = w.ai.cache._archive
    calls = 0

    def damaged(*args):
        nonlocal calls
        calls += 1
        archive = read(*args)
        if calls == 2:  # Reopened for WN1 after the BA15 loader passed.
            first = archive["waves"][0]
            if drift == "scores":
                first["scores"][0]["native_wake_ms"] ^= 1
            elif drift == "frame":
                first["signal"]["frames"][0] = "0" * 64
            else:
                archive["waves"].reverse()
        return archive

    monkeypatch.setattr(w.ai.cache, "_archive", damaged)
    expected = {
        "scores": "cache_trace",
        "frame": "frame_digest",
        "order": "cache_signal",
    }
    with pytest.raises(Invalid, match=expected[drift]):
        w._measure(root)
    assert calls == 2
