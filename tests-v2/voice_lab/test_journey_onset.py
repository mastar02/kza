"""FJ3. In-memory PCM ramps, synthetic house doubles and typed RPC records."""

from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import wave

import numpy as np
import pytest

from corpus import FRAME as F
from experiment import Invalid
import function_journey as fj
import journey_onset as jo
import journey_score
import journey_signal
from test_boundary_trace import _manifest
from test_journey_clock import KINDS
from test_journey_effects import _event, _trial
from test_journey_join import answer, begin, call, server

ROOT = Path("/synthetic")
OFF = "tune-0-001-0"
FAR = "tune-0-001-1"
TIME = "tune-0-012-1"
CONTROL = "tune-0-056-0"
OTHER = "tune-0-017-0"
VARIANT = "tune-0-004-0"


@pytest.fixture(scope="module")
def inventory():
    rows = [r for split in fj.SPLITS for r in _manifest(split)]
    raw, signals = {}, {}
    for c in rows:
        key = c["id"]
        if key not in (OFF, FAR, TIME, CONTROL, OTHER, VARIANT):
            continue
        x = np.arange(c["samples"], dtype="<i2") + np.int16(c["seed"])
        if key == OTHER:
            x.fill(7)
        signals[key] = x.astype("<f4") / 32768
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            out.writeframes(x.tobytes())
        raw[key] = buf.getvalue()
        c["sha256"] = sha256(raw[key]).hexdigest()
    cases, info = fj._matrix(rows)
    return cases, info["matrix_sha256"], raw, signals


@pytest.fixture
def bank(inventory, monkeypatch):
    cases, pin, raw, signals = inventory

    def read(files, path, expected):
        assert path.parent == ROOT / "tune" and path.suffix == ".wav"
        buf = raw[path.stem]
        assert sha256(buf).hexdigest() == expected
        return buf

    monkeypatch.setattr(jo.journey_inputs, "MATRIX", pin)
    monkeypatch.setattr(jo.journey_crops._Files, "read", read)
    return cases, signals


def _meter(room, frames, commands):
    m = dict.fromkeys(journey_signal.COUNTERS, 0)
    m.update(dict.fromkeys(journey_signal.METERS, frames))
    if room == "escritorio":
        m.update(
            extra_frames=frames,
            detected=commands,
            selected=commands,
            published=commands,
        )
    return dict(
        m, id=room, frames_complete=True, lag_us=[1] * frames, wake_us=[2] * frames
    )


def _batch(
    bank,
    key=OFF,
    *,
    lo=30,
    hi=56,
    kind=1,
    warning=False,
    ambiguity=False,
    hyp=None,
    delayed=False,
    unaligned=False,
    earlier=False,
):
    cases, signals = bank
    c = cases[key]
    row = _trial(c)
    n = c["samples"] // F
    command = int(kind in KINDS)
    row["audio"] = dict(
        subscribers_at_start=1,
        subscribers_at_stop=1,
        eof_timeout=False,
        frames=n,
        rooms=[_meter(room, n, command) for room in journey_signal.ROOMS],
    )
    events = [dict(event="subscribe", us=None, body=True)]
    calls = []
    if kind is not None:
        x = signals[key]
        room = "escritorio"
        if delayed:
            row["case"]["scene"] = "delayed"
            room = "living"
            x = np.concatenate([np.zeros(F, dtype="<f4"), x[:-F] * 0.5])
        clip = x[lo * F : hi * F - int(unaligned)]
        stamp = dict(rate=16000, samples=len(clip), pcm_sha256=sha256(clip).hexdigest())
        pub = _event(
            "publication",
            id="utterance",
            room=room,
            kind=kind,
            shadow="",
            shadow_ms=0,
            wake=0.7,
            rms=0.02,
            leading_speech_cut=warning,
            ambiguous=ambiguity,
            solo=True,
            capture_epoch=0,
            captured_ms=61,
            test_captured_ms=11,
            bound_ms=60,
            test_bound_ms=10,
            **stamp,
        )
        if earlier:
            events.append(_event("publication", **dict(pub["body"], kind=2)))
        events.append(pub)
        if command:
            text = c["text"] if hyp is None else hyp
            start = begin()
            start["body"].update(stamp)
            reply = answer(len(events), text)
            events.extend([dict(start, us=500), dict(reply, us=500)])
            calls.append(
                dict(
                    call(text=text),
                    pcm_sha256=stamp["pcm_sha256"],
                    pcm_bytes=4 * len(clip),
                )
            )
            if c["request"]:
                if fj.oracle(c)["tail_checked"]:
                    events.append(_event("tail", id="utterance", room=room, epoch=0))
                    events.append(
                        _event("tail_end", start=len(events) - 1, state=1, error=None)
                    )
                row["events"][1]["body"]["value"]["kind"] = KINDS[kind]
                events.extend(row["events"][1:])
    row["events"] = events
    return [row], server(*calls)


def analyze(bank, *args, **kwargs):
    return jo.analyze(ROOT, bank[0], *_batch(bank, *args, **kwargs))


def test_verified_effect_after_an_unwarned_loss_is_still_risky(bank):
    cases, _ = bank
    rows, asr = _batch(bank, VARIANT, lo=33, earlier=True)
    inputs = deepcopy((rows, asr))
    report = jo.analyze(ROOT, cases, rows, asr)
    assert inputs == (rows, asr)
    classic = journey_score.analyze(ROOT, cases, rows, asr)
    original, _ = journey_score.summarize(cases, classic)
    assert original["self_pair_sha256"] == report["self_pair_sha256"]
    cell = report["onset"]
    assert cell["bits"] == original["total"]["bits"]
    assert (
        cell
        == report["total"]
        == report["by_loss"]["onset"]
        == report["by_onset"]["to_240"]
    )
    assert cell == report["onset_by_warning"]["false"] == report["onset_by_goal"]["f02"]
    assert cell["risky_attempt"] == cell["risky_effect"] == cell["requests"] == 1
    assert (
        cell["unique"] == cell["primary"] == cell["initial_name"] == cell["reads"] == 1
    )
    assert cell["leading_speech_cut"] == cell["ambiguous"] == 0
    assert (
        cell["bits"]["exact"]
        == cell["bits"]["attempted"]
        == cell["bits"]["effect"]
        == 1
    )
    assert (
        cell["transition"] == cell["unverified_attempt"] == cell["bits"]["risky"] == 1
    )
    assert cell["bits"]["success"] == cell["bits"]["coverage"] == 0
    assert (
        cell["prior"]["2"]["still_onset_lost"]
        == cell["prior"]["3"]["new_coverage"]
        == 1
    )
    assert cell["prior"]["2"]["onset_regained"] == 0
    assert cell["prior"]["4"]["coverage"] == 1


def test_success_requires_observed_complete_interval_and_no_warning(bank):
    good = analyze(bank)["total"]
    assert good["bits"]["success"] == good["bits"]["coverage"] == 1
    assert (
        good["prior"]["1"]["coverage"] == 1 and good["prior"]["1"]["new_coverage"] == 0
    )
    warn = analyze(bank, warning=True)
    cell = warn["by_warning"]["true"]
    assert (
        cell["leading_speech_cut"]
        == cell["bits"]["coverage"]
        == cell["bits"]["risky"]
        == 1
    )
    assert not warn["onset"]["n"] and not cell["bits"]["success"]


def test_regained_start_does_not_repair_the_tail_or_the_words(bank):
    r = analyze(bank, FAR, lo=31, hi=55, kind=5, ambiguity=True, hyp="private_canary")
    c = r["by_loss"]["both"]
    assert c == r["by_onset"]["to_80"] == r["by_tail"]["to_80"]
    assert c == r["onset_by_kind"]["multi_rate"] == r["onset_by_ambiguity"]["true"]
    assert c["alternate"] == c["ambiguous"] == c["tail_lost"] == c["onset_lost"] == 1
    assert c["prior"]["1"]["onset_regained"] == 1
    assert c["prior"]["4"]["new_coverage"] == c["prior"]["4"]["coverage"] == 0
    assert c["bits"]["exact"] == c["initial_name"] == 0
    assert "private_canary" not in json.dumps(r)


@pytest.mark.parametrize(
    "n,band",
    [
        (0, "zero"),
        (1, "to_30"),
        (480, "to_30"),
        (481, "to_80"),
        (1280, "to_80"),
        (1281, "to_160"),
        (2560, "to_160"),
        (2561, "to_240"),
        (3840, "to_240"),
        (3841, "over_240"),
    ],
)
def test_bands_use_inclusive_sample_edges(n, band):
    assert jo._band(n) == band


def test_coverage_matches_interval_containment_exhaustively():
    # Sweep every frame slice on a short ramp, including disjoint segments,
    # both edges, sub-frame marks and delayed tails that exceed EOF.
    track = np.arange(9 * F, dtype="<f4")
    for delay in (0, F):
        cfg = dict(scene="delayed" if delay else "solo")
        room = "living" if delay else "escritorio"
        for start in range(9):
            for stop in range(start + 1, 10):
                clip = track[start * F : stop * F]
                pub = dict(
                    room=room,
                    rate=16000,
                    samples=len(clip),
                    pcm_sha256=sha256(clip).hexdigest(),
                )
                for edge in (0, 1, 320, 640, 960, F - 1):
                    case = dict(
                        samples=len(track), onset=2 * F + edge, end=8 * F + edge
                    )
                    match = jo.journey_crops._match(case, pub, {room: (track, delay)})
                    v = jo._geometry(case, cfg, pub, match)
                    v["bits"] = dict(coverage=match["complete"])
                    left, right = case["onset"] + delay, case["end"] + delay
                    for k in range(1, 5):
                        result = jo._prior([v], k)
                        begin = max(0, start - k) * F
                        full = begin <= left and stop * F >= right
                        assert result["coverage"] == full
                        assert result["new_coverage"] == (full and start * F > left)
                        assert result["onset_regained"] == (begin <= left < start * F)
                        assert result["still_onset_lost"] == (begin > left)
                        assert result["within_track"] == (start >= k)


def test_disjoint_begin_requires_the_actual_gap_to_be_closed():
    # Capping loss at two frames cannot prove that moving back two suffices.
    case = dict(onset=F, end=3 * F, samples=7 * F)
    interval = dict(
        status="unique",
        begin=5 * F,
        end=6 * F,
        leading_lost=2 * F,
        trailing_lost=0,
        complete=False,
    )
    v = jo._geometry(case, dict(scene="solo"), dict(samples=F), interval)
    v["bits"] = {"coverage": False}
    assert jo._prior([v], 3)["onset_regained"] == 0
    assert jo._prior([v], 4)["new_coverage"] == 1


def test_delayed_room_shifts_both_marks_and_stays_ineligible(bank):
    r = analyze(bank, delayed=True, lo=31, hi=56, kind=4)
    c = r["by_loss"]["tail"]
    assert c == r["by_kind"]["recovered"]
    assert c["alternate"] == c["tail_lost"] == 1
    assert c["bits"]["desk"] == c["onset_lost"] == 0
    assert c["prior"]["4"]["coverage"] == 0


def test_left_track_limit_and_prior_already_complete(bank):
    c = analyze(bank, lo=1)["total"]
    assert c["prior"]["1"]["within_track"] == 1
    assert c["prior"]["2"]["within_track"] == 0
    assert c["prior"]["4"]["coverage"] == 1 and c["prior"]["4"]["onset_regained"] == 0


def test_no_command_is_neither_false_warning_nor_complete(bank):
    r = analyze(bank, TIME, kind=None)
    c = r["total"]
    assert c == r["by_warning"]["no_command"] == r["by_onset"]["no_command"]
    assert c["no_command"] == c["without_read"] == c["n"] == 1
    assert c["bits"]["success"] == c["unique"] == c["bits"]["effect"] == 0
    assert c["first"] == {"no_detection": 1}
    assert not any(c["prior"]["4"].values())


def test_controls_and_noncommand_delivery_retained_without_credit(bank):
    a = _batch(bank, CONTROL, kind=2)
    b = _batch(bank, OTHER, kind=4)
    r = jo.series(ROOT, bank[0], [a, b])
    assert r["total"]["n"] == r["total"]["no_attempt"] == r["total"]["controls"] == 2
    assert r["by_control"]["prohibition"]["noncommand_only"] == 1
    assert r["by_control"]["unaddressed"]["alternate"] == 1
    cell = r["by_status"]["ambiguous"]
    assert cell["bits"]["command"] == 1
    assert cell["ambiguous"] == r["total"]["unique"] == 0
    assert cell == r["by_loss"]["unknown"] == r["by_ambiguity"]["false"]
    assert r["total"]["bits"]["success"] == r["total"]["bits"]["exposure"] == 0
    assert "by_goal" not in r


def test_unaligned_absent_and_multiple_do_not_change_first_delivery(bank):
    a = analyze(bank, unaligned=True)
    assert a["by_status"]["unaligned"] == a["by_onset"]["unknown"]
    rows, asr = _batch(bank, lo=32)
    pubs = rows[0]["events"]
    pubs[1]["body"]["pcm_sha256"] = "a" * 64
    pubs.append(_batch(bank)[0][0]["events"][1])
    result = jo.analyze(ROOT, bank[0], rows, asr)
    cell = result["by_status"]["absent"]
    assert cell["multiple"] == cell["without_read"] == cell["bits"]["risky"] == 1
    assert cell["unique"] == cell["bits"]["coverage"] == cell["reads"] == 0


def test_no_credit_from_second_read_when_first_empty(bank):
    rows, asr = _batch(bank, hyp="")
    again, calls = _batch(bank)
    events = rows[0]["events"]
    other = again[0]["events"][2:4]
    other[-1]["body"]["start"] = 4
    events[4:4] = other
    events[7]["body"]["start"] = 6
    r = jo.analyze(ROOT, bank[0], rows, server(asr["calls"][0], calls["calls"][0]))
    c = r["total"]
    assert c["reads"] == c["empty"] == 1
    assert c["initial_name"] == c["bits"]["exact"] == c["bits"]["success"] == 0


def test_canonical_digest_privacy_and_partition_invariance(bank):
    a = _batch(bank, OFF, lo=32)
    b = _batch(bank, FAR, lo=35)
    rows = a[0] + b[0]
    asr = server(a[1]["calls"][0], b[1]["calls"][0])
    r = jo.series(ROOT, bank[0], [a, b])
    assert r == jo.series(ROOT, bank[0], [b, a]) == jo.analyze(ROOT, bank[0], rows, asr)
    assert r["onset"]["n"] == r["by_goal"]["f02"]["n"] == 2
    arm = bank[0][OFF]["cohort"]
    expected = sum(c["cohort"] == arm for c in bank[0].values())
    assert expected in (80, 142)
    for report, count in ((r, 2), (jo.analyze(ROOT, bank[0], *a), 1)):
        assert report["population"] == dict(
            cohort=arm,
            expected=expected,
            observed=count,
            missing=expected - count,
            complete=False,
        )
    for key, value in r.items():
        if key.startswith("by_"):
            assert sum(v["n"] for v in value.values()) == 2
    output = json.dumps(r, ensure_ascii=False)
    assert len(r["digest"]) == len(r["self_pair_sha256"]) == 64
    for private in (
        OFF,
        FAR,
        "utterance",
        "escritorio",
        bank[0][OFF]["text"],
        bank[0][OFF]["sha256"],
        rows[0]["events"][1]["body"]["pcm_sha256"],
    ):
        assert private not in output
    # A change of onset inside the same band can leave all FJ1 bits intact.
    later = jo.series(ROOT, bank[0], [a, _batch(bank, FAR, lo=36)])
    assert later.pop("digest") != r.pop("digest")
    assert later == r


@pytest.mark.parametrize(
    "bad",
    [
        "empty",
        "missing",
        "repeated",
        "cohort",
        "scene",
        "seals",
        "annotation",
        "kind",
        "warning",
        "id",
        "rpc",
        "swapped",
    ],
)
def test_incompatible_evidence_fails_closed_with_fixed_error(bank, bad):
    cases, _ = bank
    rows, asr = a = _batch(bank)
    batches = [a]
    pub = rows[0]["events"][1]["body"]
    if bad == "empty":
        batches.clear()
    elif bad == "missing":
        rows.clear()
    elif bad == "repeated":
        batches.append(a)
    elif bad == "cohort":
        batches.append(_batch(bank, CONTROL))
    elif bad == "scene":
        batches.append(_batch(bank, FAR, delayed=True))
    elif bad == "seals":
        cases = cases | {OFF: dict(cases[OFF], end=cases[OFF]["end"] - 1)}
    elif bad == "annotation":
        cases = cases | {OFF: dict(cases[OFF], cohort="variant")}
    elif bad == "kind":
        pub["kind"] = True
    elif bad == "warning":
        pub["leading_speech_cut"] = 1
    elif bad == "id":
        rows[0]["case"]["id"] = "private_canary"
    elif bad == "rpc":
        rows[0]["events"][3]["body"]["text"] = "private_canary"
    elif bad == "swapped":
        b, other = _batch(bank, FAR)
        batches = [(rows, other), (b, asr)]
    with pytest.raises(Invalid, match="^fj_onset_invalid$"):
        jo.series(ROOT, cases, batches)
