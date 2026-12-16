"""Tiny artificial signals only. No registered or private corpus is needed."""

import copy
import math
import wave

import pytest

import late_pressure as cli
import late_pressure_inputs as lp
import late_pressure_score as score
import late_pressure_verify as verify
from experiment import Invalid

F = lp.FRAME
N = lp.PREFIX


def signal(first=10, onset=8, frames=24):
    ticks, pcm = [], bytearray()
    for i in range(frames):
        amplitude = (900 if onset <= i < onset + 6 else 10) + i
        pcm.extend(lp.F32.pack(amplitude / 32768) * F)
        ticks.append(
            lp.Tick(
                lp.bits(0.5) if onset <= i < onset + 6 else 0,
                lp.bits(0.4) if i == first else lp.bits(0.4) - 1,
                amplitude / 32768,
            )
        )
    case = dict(
        id="tune-0-001-0",
        split="tune",
        onset=onset * F + 2,
        end=(onset + 8) * F + 1,
        samples=frames * F,
        request=True,
        action=True,
        named=True,
        sha256="a" * 64,
    )
    return lp.describe(case, pcm, ticks)


def event(data, slot, start=8, stop=19, cut=False):
    row, pcm, ticks = data
    p = slot["p"]
    detected = [N + row["first"]]
    rejected = []
    if p is not None:
        rejected = [detected[0] - 1]
        detected.insert(0, p)
    trace = dict(
        states="N" * len(ticks),
        detected=detected,
        selected=[N + stop - 1],
        no_speech=rejected,
        incomplete=[],
        yielded=[],
        blocked=[],
        published=1,
        dropped=0,
        voice=[6, 0, 0],
        denied=[0, 0],
        denied_voice=[0, 0],
    )
    start, stop = (N + start) * F, (N + stop) * F
    raw = pcm[start * 4 : stop * 4]
    energy = sum(x * x for (x,) in lp.F32.iter_unpack(raw))
    clip = dict(
        start=start,
        end=stop,
        pcm=lp.sha(raw),
        score=lp.bits(0.4),
        rms=lp.bits(math.sqrt(energy / (stop - start))),
        kind=1,
        solo=True,
        ambiguous=False,
        cut=cut,
    )
    return dict(
        gap=slot["gap"], p=p, served=slot["served"], timeline=trace, clips=[clip]
    )


def record(data):
    row = data[0]
    return dict(id=row["id"], runs=[event(data, s) for s in lp.arms(row)])


def test_indices_survive_late_peak_without_editing_original():
    row, pcm, ticks = signal(32, 8, 40)
    assert row["first"] == 32
    assert [(s["p"], s["why"]) for s in row["slots"]] == [
        (61, "wav"),
        (60, "wav"),
        (59, "prefix"),
        (58, "prefix"),
        (57, "prefix"),
    ]
    assert pcm[: len(lp.PRE)] == lp.PRE and lp.sha(pcm[len(lp.PRE) :]) == row["pcm"]
    assert len({a["served"] for a in lp.arms(row)}) == 6
    assert all(t.score == lp.bits(0.4) - 1 for t in ticks[N : N + 32])
    assert all(s["prior50"] == 6 for s in row["slots"])


def test_missing_primary_only_has_repeated_neutral():
    row, _, _ = signal(None)
    assert row["first"] is None
    assert len(lp.arms(row)) == 2
    assert all(s["why"] == "no_crossing" for s in row["slots"])


@pytest.mark.parametrize(
    "vad,rms,why",
    [
        (lp.bits(0.1), lp.native_score(0.002), "prior_vad"),
        (lp.bits(0.1) - 1, lp.native_score(0.002), "wav"),
        (0, lp.cache.probability(lp.bits(0.002) + 1), "prior_energy"),
    ],
)
def test_history_boundaries(vad, rms, why):
    ticks = [lp.Tick(0, 0, 0.001)] * 145
    p = N + 64 - 32
    ticks[p - 25] = lp.Tick(lp.bits(0.9), 0, 0.3)
    ticks[p - 24] = lp.Tick(vad, 0, rms)
    onset = (p - N + 1) * F
    assert lp.position(ticks, onset, 64, 32)["why"] == why
    assert lp.position(ticks, onset - 1, 64, 32)["why"] == "after_onset"


def test_trace_and_pcm_native_precision(tmp_path):
    path = tmp_path / "pulse.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        for x in range(20):
            audio.writeframes(lp.cache.S16.pack(*([x] * F)))
    blocks = [lp.F32.pack(x / 32768) * F for x in range(20)]
    row = signal()[0]
    case = row | dict(samples=20 * F, sha256=lp.exp.digest(path))
    archive = dict(
        signal=dict(
            id=case["id"],
            wav=case["sha256"],
            pcm=lp.sha(b"".join(blocks)),
            frames=list(map(lp.sha, blocks)),
        ),
        scores=[
            dict(vad=0, primary=0, bank=0, probe=0, native_wake_ms=0) for _ in blocks
        ],
    )
    assert lp.read_wave(path, case, archive)[0]["first"] is None
    archive["scores"][0]["primary"] = lp.bits(float("nan"))
    with pytest.raises(Invalid, match="cache_probability"):
        lp.read_wave(path, case, archive)
    archive["scores"][0]["primary"] = 0
    archive["signal"]["frames"][19] = archive["signal"]["frames"][0]
    with pytest.raises(Invalid, match="cache_frame"):
        lp.read_wave(path, case, archive)


@pytest.mark.parametrize(
    "field,value",
    [
        ("gap", 0),
        ("p", 38),
        ("served", "0" * 64),
        ("timeline.voice", [5, 0, 0]),
        ("timeline.states", "N" * 83),
        ("timeline.selected", [True]),
        ("timeline.published", True),
        ("timeline.denied", [1, 0]),
        ("timeline.blocked", [33]),
        ("timeline.detected", [39, 39]),
        ("timeline.no_speech", [70, 72]),
        ("timeline.dropped", -1),
        ("clip.kind", True),
        ("clip.solo", 1),
        ("clip.start", 1),
        ("clip.end", 12 * F),
        ("clip.pcm", "0" * 64),
        ("clip.rms", lp.bits(0.9)),
        ("clip.score", lp.bits(0.8)),
    ],
)
def test_bad_arm_fails_closed(field, value):
    data = signal()
    report = record(data)
    target = report["runs"][1]
    if "." in field:
        part, field = field.split(".")
        target = target["clips"][0] if part == "clip" else target[part]
    target[field] = value
    with pytest.raises(Invalid):
        verify.runs(report, *data)


def test_repetitions_and_duplicate_json_fields():
    data = signal()
    report = record(data)
    report["runs"][-1]["clips"][0]["cut"] = True
    with pytest.raises(Invalid, match="control_or_order"):
        verify.runs(report, *data)
    with pytest.raises(Invalid, match="duplicate_json_field"):
        cli.parse('{"frames":1,"frames":1}')
    with pytest.raises(Invalid, match="nonfinite_json"):
        cli.parse('{"frames":NaN}')


def test_ambiguity_and_collision_never_identify_trigger():
    data = signal()
    row, _, ticks = data
    arm = event(data, row["slots"][0])
    arm["clips"][0]["score"] = lp.bits(0.99)
    flags, _ = score.observe(row, arm, ticks)
    assert flags["pulse_only_score"] and not flags["pulse_or_natural_score"]
    ticks[N + 12] = lp.Tick(lp.bits(0.5), lp.bits(0.99), 0.03)
    flags, _ = score.observe(row, arm, ticks)
    assert not flags["pulse_only_score"] and flags["pulse_or_natural_score"]
    duplicated = (lp.F32.pack(0.001) * F) * 15
    clip = arm["clips"][0] | dict(start=0, end=F, pcm=lp.sha(duplicated[: 4 * F]))
    with pytest.raises(Invalid, match="clip_not_unique"):
        verify.check_clip(clip, duplicated, [lp.bits(0.99)] * 15, 0)


def test_missed_prefix_and_false_exposure_are_not_offset_by_wins():
    data = signal()
    row, _, ticks = data
    a = record(data)
    b = copy.deepcopy(a)
    a["runs"][1] = event(data, row["slots"][0], 10)
    b["runs"][2] = event(data, row["slots"][1], 9, 16, True)
    summary = score.Summary()
    summary.add(row, ticks, verify.runs(a, *data), verify.runs(b, *data))
    result = summary.finish()
    assert result["unique_requests_gaining_complete"]["tune"] == 1
    assert not result["investigate_further"] and not result["production_authorized"]
    assert len(result["issues"]) == 1 and result["issues"][0]["gap"] == 32
    assert "new_prefix_loss" in result["issues"][0]["reasons"]
    assert "new_tail_loss" in result["issues"][0]["reasons"]
    assert "new_cut" in result["issues"][0]["reasons"]
    counts = summary.cells["tune", "source", 31, "requests", "all"]
    assert (
        counts["before_prefix_samples"] == 2 * F - 2
        and counts["loss_unmarked_start"] == 1
    )
    off = copy.deepcopy(b["runs"][1])
    off["clips"] = []
    before = score.observe(row, off, ticks)
    after = score.observe(row, b["runs"][1], ticks)
    _, reasons = score.contrast(
        row | dict(request=False), off, b["runs"][1], before, after
    )
    assert reasons == ["control_exposure"]


def test_no_pairing_with_changed_commit_or_unequal_plan(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    data = signal()
    monkeypatch.setattr(lp, "inputs", lambda _: iter([data]))
    monkeypatch.setattr(lp, "SPLITS", {"tune": 1})
    monkeypatch.setattr(cli, "identify", lambda: ("reference", {}))
    monkeypatch.setattr(
        cli, "git", lambda *args: lp.BASE if args[0] == "rev-parse" else "runtime.rs"
    )
    monkeypatch.setattr(
        cli, "expected", lambda arm, c, pin: dict(arm=arm, git=c, plan=pin)
    )
    path = root / "plan.json"
    pin = cli.freeze(root, path)["sha256"]

    def observed(arm):
        output = root / (arm + ".jsonl")
        header = cli.expected(arm, arm, pin)
        rows = (header, record(data), dict(complete=1, plan=pin))
        raw = b"".join(map(cli.encode, rows))
        output.write_bytes(raw)
        return str(output), lp.sha(raw), arm

    a, b = observed("A"), observed("B")
    report = cli.compare(root, path, pin, a, b)
    assert not report["issues"] and not report["investigate_further"]
    with pytest.raises(Invalid, match="wrong_producer"):
        cli.compare(root, path, pin, a, b[:2] + ("A",))
    with pytest.raises(Invalid, match="invalid_pin"):
        cli.compare(root, path, pin, a, (b[0], a[1], b[2]))
    data[0]["onset"] += 1
    with pytest.raises(Invalid, match="changed_wave_or_plan"):
        cli.compare(root, path, pin, a, b)


def test_gaining_clearance_of_a_control_also_counts_as_exposure():
    data = signal()
    row, _, ticks = data
    a = event(data, row["slots"][0], cut=True)
    b = event(data, row["slots"][0])
    _, reasons = score.contrast(
        row | dict(request=False),
        a,
        b,
        score.observe(row, a, ticks),
        score.observe(row, b, ticks),
    )
    assert reasons == ["control_exposure"]


def test_reject_wrong_role_and_unregistered_arms(monkeypatch):
    sha = "a" * 40
    monkeypatch.setattr(
        cli, "git", lambda *args: sha if "--verify" in args else lp.BASE
    )
    for arm in ("B", "C"):
        with pytest.raises(Invalid, match="not_approved_source"):
            cli.expected(arm, sha, "0" * 64)
    with pytest.raises(Invalid, match="git_pin"):
        cli.expected("A", "main", "0" * 64)
