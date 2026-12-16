"""Small synthetic fixtures. No real banks, private samples or network."""

from copy import deepcopy
import hashlib
import json
import math
from struct import pack, unpack

import pytest

from bridge_proof_inputs import COUNTERS, FRAME as F
from experiment import Invalid
import rearm_proof as proof
import rearm_proof_inputs as inputs
from rearm_proof_inputs import ARMS, PAIRS
from name_cover import native_score as f32
import rebind_reads as binder

N = 195
ID = "tune-90-000-4"
PIN = "1" * 64


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bits(n):
    return unpack("<I", pack("<f", n))[0]


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()


def fixtures(monkeypatch, *, split=PAIRS, paced=False):
    # The first attempt ends at frame 44 and is sent after frame 68. The
    # next 24 are quiet. The first frame that may rearm is number 93.
    case = dict(
        id=ID, sha256=PIN, samples=N * F, onset=12 * F, end=34 * F, request=True
    )
    manifest = json.dumps(
        case, sort_keys=True, separators=(",", ":") if split == PAIRS else None
    )
    manifest_sha = sha((manifest + "\n").encode())
    zones = [
        dict(source=k, onset=a * F, end=b * F, request=True)
        for k, a, b in (("a", 12, 34), ("b", 130, 154))
    ]
    label = dict(
        id=ID,
        sha256=PIN,
        zones=zones,
        kind="requests",
        pair=0,
        gap_frames=96,
        separation_samples=96 * F,
    )
    monkeypatch.setattr(
        inputs.grid,
        "ZONES",
        sha(json.dumps(label, sort_keys=True, separators=(",", ":")).encode() + b"\n"),
    )
    monkeypatch.setitem(inputs.SIZE, split, 1)
    monkeypatch.setitem(inputs.MANIFEST, split, manifest_sha)
    raw, pcm, frames, scores, trace, energies = bytearray(), bytearray(), [], [], [], []
    for i in range(N):
        voice = 12 <= i < 34 or 130 <= i < 154
        amp = 1400 if voice else 12
        values = [amp + i] + [amp] * (F - 1)
        energies.append(sum(x * x for x in values))
        raw.extend(pack(f"<{F}h", *values))
        data = pack(f"<{F}f", *(v / 32768 for v in values))
        pcm.extend(data)
        frames.append(sha(data))
        peak = 0.97 if i in (22, 140) else 0.08
        scores.append(
            dict(
                vad=bits(0.8 if voice else 0.02),
                primary=bits(0.1),
                bank=bits(0.03),
                probe=bits(peak),
                native_wake_ms=bits(1.25),
            )
        )
        trace.append([f32(0.1), f32(0.03), 1.25])

    def clip(start, end):
        samples = (end - start - 9) * F
        level = f32(math.sqrt(sum(energies[start + 9 : end]) / samples) / 32768)
        return dict(
            start=start * F,
            end=end * F,
            kind=5,
            solo=True,
            score=f32(0.97),
            rms=level,
            shadow="synthetic_text_must_not_escape",
            shadow_ms=41,
            command_tail="quiet",
            leading_speech_cut=False,
        )

    key = dict(
        format=binder.CACHE,
        manifest=manifest_sha,
        adapter=[PIN] * 3,
        ort=PIN,
        arch="x86_64",
        rate=16000,
        frame=F,
        vad=PIN,
        primary=binder.PRIMARY,
        bank=True,
        probe=binder.PROBE,
    )
    signal = dict(id=ID, wav=PIN, pcm=sha(pcm), frames=frames)
    records = [dict(signal=signal, scores=scores)]
    bank = dict(key=key, waves=records)
    cache_sha = sha(compact(dict(sha256=sha(compact(bank)), bank=bank)))
    monkeypatch.setitem(inputs.CACHE, split, cache_sha)
    streams, sides = {}, {}
    for n, arm in enumerate(ARMS):
        clips = [clip(6, 44), clip(124, 164)][:n]
        if arm == "ra1":
            clips[0]["shadow_ms"] = 102
        event = dict(
            id=ID,
            sha256=PIN,
            frames=N,
            clips=clips,
            trace=deepcopy(trace),
            threshold=binder.THRESHOLD,
            peak=f32(0.1),
            secondary=f32(0.03),
            max_wake_ms=1.25,
            **dict.fromkeys(COUNTERS, 0),
        )
        event.update(detected=n, selected=n)
        streams[arm] = {ID: event}
        policy = dict(
            threshold=binder.THRESHOLD,
            settle_ms=0,
            probe_delay_ms=0,
            probe_min=binder.PROBE_MIN if n else None,
        )
        if n:
            policy["probe_subordinate"] = True
        side = dict(
            schema=binder.CACHE,
            mode="read",
            cases=1,
            frames=N,
            cache_sha256=cache_sha,
            capture_sha256=PIN,
            recorded_wake_sum_ms=1.25 * N,
            pipeline_wall_sum_ms=80 * N + 100,
            trace_wake_timing="recorded_native_ms",
            replay_lookup_sum_ms=0.2,
            parakeet="live",
            policy=policy,
            stored=deepcopy(dict(sorted(key.items()))),
            requested=deepcopy(key) if n else key | dict(probe=None),
        )
        if arm == "ra1":
            policy["probe_rearm"] = "ra1"
            side[inputs.REPORT] = dict(
                schema="nexa-synthetic-rearm-v1",
                cases=[dict(id=ID, armed=93, enqueued=188)],
            )
        if paced:
            side["source_clock"] = dict(
                period_us=80_000, cases=[dict(id=ID, late_us=[0] * N)]
            )
            side["follow_report"] = dict(
                schema=inputs.follows.SCHEMA,
                cases=[
                    dict(
                        id=ID,
                        sha256=PIN,
                        normal=n,
                        late_normal=0,
                        missing_parent=0,
                        ambiguous=0,
                        unmatched=0,
                        followups=[],
                    )
                ],
            )
        sides[arm] = side
    return dict(
        split=split,
        cases={ID: case},
        streams=streams,
        sides=sides,
        records=records,
        pcm={ID: bytes(raw)},
        labels={ID: label} if split == PAIRS else None,
        paced=paced,
    )


@pytest.mark.parametrize("paced", [True, False])
def test_two_independent_opportunities_and_exact_intervals(monkeypatch, paced):
    args = fixtures(monkeypatch, paced=paced)
    source = args["pcm"]
    args["pcm"] = lambda key: source[key]
    summary, rows = proof.evaluate(**args)
    assert summary["state"] == "complete"
    assert "synthetic_text_must_not_escape" not in json.dumps([summary, rows])
    row = rows[0]
    assert row["issues"] == []
    assert row["first_attempt"]["first_probe"] == 23
    check = row["rearm"]
    assert [check[k] for k in ("armed", "first_probe", "trigger", "enqueued")] == [
        93,
        141,
        149,
        188,
    ]
    assert check["span"] == [124 * F, 164 * F]
    stats = summary["by_gap_ms"]["7680"]
    assert stats["armed"] == stats["enqueued"] == 1
    assert stats["arms"]["ra1"]["ordinary"]["both_whole"] == 1
    assert stats["new_contacts"]["second"] == {"request": {"whole": 1}, "control": {}}
    assert stats["comparisons"]["increment"]["ordinary"]["second"]["gained"] == 1
    assert ("combined" in stats["arms"]["ra1"]) is paced


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_isolated_requires_identity_against_subordinate_even_for_an_uncontested_extra(
    monkeypatch, split
):
    args = fixtures(monkeypatch, split=split)
    summary, rows = proof.evaluate(**args)
    assert summary["state"] == "blocked"
    assert "isolated_new_clip" in rows[0]["issues"]
    args["streams"]["ra1"] = deepcopy(args["streams"]["subordinate"])
    args["sides"]["ra1"][inputs.REPORT]["cases"][0].update(enqueued=None)
    assert proof.evaluate(**args)[0]["state"] == "complete"


def test_enqueued_does_not_prove_delivery_or_gain(monkeypatch):
    args = fixtures(monkeypatch)
    event = args["streams"]["ra1"][ID]
    event["clips"].pop()
    event["dropped"] += 1
    summary, rows = proof.evaluate(**args)
    assert rows[0]["issues"] == []
    assert summary["state"] == "blocked"
    assert "increment.ordinary.no_second_gain" in summary["issues"]
    assert summary["overall"]["enqueued_without_publication"] == 1
    assert summary["overall"]["new_shapes"] == {}
    assert rows[0]["rearm"]["shape"] == "whole"


@pytest.mark.parametrize(
    "failure",
    [
        "blind",
        "frame",
        "pcm",
        "record",
        "count",
        "id",
        "trace",
        "side",
        "policy",
        "legacy",
        "negative",
        "duplicate",
        "clock",
        "regressive",
        "label",
        "wrong_pin",
        "lag",
        "no_follow",
    ],
)
def test_invalid_evidence_never_produces_a_result(monkeypatch, failure):
    args = fixtures(monkeypatch, paced=True)
    side = args["sides"]["ra1"]
    marks = side[inputs.REPORT]["cases"]
    ev = args["streams"]["ra1"][ID]
    if failure == "blind":
        args["split"] = "blind"
    if failure == "frame":
        ev["frames"] -= 1
    if failure == "pcm":
        args["pcm"][ID] = b"x" + args["pcm"][ID][1:]
    if failure == "record":
        args["records"][0]["scores"][50]["vad"] = bits(0.11)
    if failure == "count":
        args["records"].append(args["records"][0])
    if failure == "id":
        ev["id"] = "other"
    if failure == "trace":
        ev["trace"][0][0] = 0.05
    if failure == "side":
        side["extra"] = True
    if failure == "policy":
        side["policy"]["probe_rearm"] = True
    if failure == "legacy":
        args["sides"]["subordinate"][inputs.REPORT] = side[inputs.REPORT]
    if failure == "negative":
        marks[0]["armed"] = True
    if failure == "duplicate":
        marks.append(marks[0])
    if failure == "clock":
        side["source_clock"]["period_us"] = 8000
    if failure == "regressive":
        side["source_clock"]["cases"][0]["late_us"][30] = 90000
    if failure == "label":
        args["labels"][ID]["zones"][0]["end"] += 1
    if failure == "wrong_pin":
        side["cache_sha256"] = "e" * 64
    if failure == "lag":
        side["pipeline_wall_sum_ms"] = 1.0
    if failure == "no_follow":
        side.pop("follow_report")
    with pytest.raises(Invalid):
        proof.evaluate(**args)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("loss", "increment.clip_changed"),
        ("word", "increment.clip_changed"),
        ("order", "increment.out_of_order"),
        ("guard", "increment.counter_change"),
        ("tail", "increment.unverified_delivery"),
        ("score", "increment.different_payload"),
        ("rms", "increment.different_payload"),
        ("early", "increment.previous_probe_tail_in_wait"),
        ("no_queue", "increment.delivery_without_enqueue"),
        ("later", "increment.different_payload"),
        ("first", "initial.unverified_delivery"),
    ],
)
def test_observed_regressions_are_retained_as_blockers(monkeypatch, change, reason):
    args = fixtures(monkeypatch)
    event = args["streams"]["ra1"][ID]
    clips = event["clips"]
    mark = args["sides"]["ra1"][inputs.REPORT]["cases"][0]
    if change == "loss":
        clips.pop(0)
    if change == "word":
        clips[0]["shadow"] = "other"
    if change == "order":
        clips.reverse()
    if change == "guard":
        event["guard"] += 1
    if change == "tail":
        clips[1]["command_tail"] = "unknown"
    if change == "score":
        clips[1]["score"] = 0.93
    if change == "rms":
        clips[1]["rms"] = 0.01
    if change == "early":
        mark["armed"] -= 1
    if change == "no_queue":
        mark["enqueued"] = None
    if change == "later":
        mark["enqueued"] += 1
    if change == "first":
        args["streams"]["subordinate"][ID]["clips"][0]["leading_speech_cut"] = True
        clips[0]["leading_speech_cut"] = True
    summary, rows = proof.evaluate(**args)
    assert summary["state"] == "blocked"
    assert reason in rows[0]["issues"]


def followed(monkeypatch):
    args = fixtures(monkeypatch, paced=True)
    old = args["streams"]["subordinate"][ID]["clips"][0] | dict(kind=1, shadow="")
    body = args["pcm"][ID][2 * 130 * F : 2 * 154 * F]
    as_float = b"".join(
        inputs.cache.PCM.pack(*(v / 32768 for v in samples))
        for samples in inputs.cache.S16.iter_unpack(body)
    )
    follow = dict(
        ordinal=1,
        normal_before=1,
        parent=0,
        after_snapshot=False,
        leading_speech_cut=False,
        samples=24 * F,
        duration_ms=24 * 80,
        pcm_sha256=sha(as_float),
        matches=1,
        start=130 * F,
        end=154 * F,
    )
    for arm in ARMS:
        event = args["streams"][arm][ID]
        event["clips"][:1] = [old.copy()]
        n = len(event["clips"])
        event.update(detected=n, selected=n)
        log = args["sides"][arm]["follow_report"]["cases"][0]
        log.update(normal=n, followups=[follow.copy()])
    return args


def test_paced_followup_reveals_duplicate_without_inventing_an_extra_gain(monkeypatch):
    args = followed(monkeypatch)
    summary, rows = proof.evaluate(**args)
    delta = rows[0]["comparisons"]["increment"]
    assert delta["ordinary"]["second"]["gained"]
    assert not delta["follow_changed"]
    assert delta["combined"]["second"]["lost"]
    assert "increment.combined.second.new_duplicate" in rows[0]["issues"]
    assert summary["state"] == "blocked"
    log = args["sides"]["ra1"]["follow_report"]["cases"][0]
    log["followups"][0]["matches"] = 2
    with pytest.raises(Invalid, match="follow_coordinates"):
        proof.evaluate(**args)


def test_unknown_paced_geometry_is_excluded_from_all_paired_denominators(monkeypatch):
    args = followed(monkeypatch)
    log = args["sides"]["ra1"]["follow_report"]["cases"][0]
    log["late_normal"] = 1
    summary, rows = proof.evaluate(**args)
    assert "unknown_follow_geometry" in rows[0]["issues"]
    assert all(
        arm["combined"]["wavs"] == 0 for arm in summary["overall"]["arms"].values()
    )
    assert summary["state"] == "blocked"


def test_follow_parent_rebases_only_for_inserted_slots():
    inserted = dict(normal_before=2, parent=1, ordinal=2, after_snapshot=False)
    expected = inserted | dict(normal_before=1, parent=0, ordinal=1)
    assert proof.rebased([inserted], [0]) == [expected]
    assert proof.rebased([inserted], [2]) == [inserted]
    assert proof.rebased([inserted], [1]) != [expected]


@pytest.mark.parametrize(
    "control,overlap,reason",
    [
        (True, False, "increment.ordinary.second.new_exposure"),
        (False, True, "increment.ordinary.new_mixed"),
    ],
)
def test_one_sample_of_overlap_cannot_be_ignored(monkeypatch, control, overlap, reason):
    args = fixtures(monkeypatch)
    states = {k: v[ID] for k, v in args["streams"].items()}
    label = args["labels"][ID]
    if overlap:
        label["zones"][0]["end"] = 124 * F + 1
    if control:
        label["zones"][1]["request"] = False
    ticks = inputs.wave(ID, states, args["records"][0], args["pcm"][ID], None)
    marks = args["sides"]["ra1"][inputs.REPORT]["cases"][0]
    row = proof.assess(args["cases"][ID], states, ticks, marks, label)
    assert reason in row["issues"]
    contacts = proof.summarize([row])["new_contacts"]
    if control:
        assert contacts["second"]["control"] == {"whole": 1}
    if overlap:
        assert (
            contacts["first"]["request"]
            == contacts["second"]["request"]
            == {"mixed": 1}
        )
        assert row["rearm"]["overlap"][0] == 1
        assert row["rearm"]["shape"] == "mixed"


def test_acoustic_wait_probe_and_tail_include_the_last_frame_and_require_a_fresh_onset(
    monkeypatch,
):
    from dataclasses import replace

    args = fixtures(monkeypatch)
    states = {k: v[ID] for k, v in args["streams"].items()}
    base = inputs.wave(ID, states, args["records"][0], args["pcm"][ID], None)
    marks = args["sides"]["ra1"][inputs.REPORT]["cases"][0]
    for index, change, reason in [
        (68, dict(rms=0.0), "unsafe_wait"),
        (91, dict(vad=f32(0.20)), "unsafe_wait"),
        (91, dict(rms=f32(0.002)), "unsafe_wait"),
        (91, dict(bank=f32(0.55)), "unsafe_wait"),
        (91, dict(probe=f32(0.55)), "unsafe_wait"),
        (91, dict(primary=f32(0.4)), "unsafe_wait"),
        (92, dict(primary=f32(0.4)), "veto_at_rearm"),
        (93, dict(probe=f32(0.9)), "unanchored_delivery"),
        (187, dict(primary=f32(0.4)), "veto_through_tail"),
        (187, dict(rms=0.04, vad=0.9), "unsafe_tail"),
        (164, dict(rms=0.0), "unsafe_tail"),
    ]:
        ticks = base.copy()
        ticks[index] = replace(ticks[index], **change)
        row = proof.assess(args["cases"][ID], states, ticks, marks, args["labels"][ID])
        assert reason in row["rearm"]["issues"]
