"""RT101-I. Exercise sealed FT97 fixtures plus exact synthetic length boundaries."""

from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest

import duration_inputs as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_dual_phase_events import idle, publish
from test_fresh_detection import _streams
from test_fresh_measure import _install
import test_onset_evidence as fixture

FT = lab.ft97
F = 1280
PIN = "1" * 64


@pytest.mark.parametrize(
    "suite,n,requests,off,missing",
    [
        ("ba1", 1204, 222, 6, 0),
        ("vd54", 240, 120, 4, 4),
        ("vd86", 1536, 768, 24, 1529),
    ],
)
def test_rebuild_sealed_empty_schedules(
    tmp_path, monkeypatch, suite, n, requests, off, missing
):
    root = tmp_path.resolve()
    base, pins = (
        fixture._vd86(root)
        if suite == "vd86"
        else getattr(fixture, "_" + suite)(root, monkeypatch)
    )
    pin = FT.evaluate(root, suite, base, pins)
    spy = Mock(wraps=FT.verified)
    monkeypatch.setattr(FT, "verified", spy)
    rows, info = lab.load(root, suite, pin)
    spy.assert_called_once_with(root, suite, base, pins, verify=pin)
    assert rows == [] and info["inventory_sha256"] == sha(encode([]))
    assert info["eligible"] == 0 and info["scheduled"] == n
    population = info["population"]
    assert len(population["request"]) == requests
    assert len(population["control"]) == n - requests
    assert len(population["off_literal"]) == off
    assert all(not ids for ids in info["groups"].values())
    excluded = info["excluded"]
    assert len(excluded["missing_wave"]) == missing
    assert len(excluded["no_clip"]) == n - missing
    assert sorted(excluded["missing_wave"] + excluded["no_clip"]) == list(range(n))
    if suite == "vd54":
        assert population["off_literal"] == [82, 83, 162, 163]
        assert excluded["missing_wave"] == [90, 91, 144, 145]


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    root = tmp_path_factory.mktemp("rt101i").resolve()
    pins = _install(root)
    signals, events, activity = {}, {}, []
    for i, (_, m, x) in enumerate(FT.fresh.audio.load(root, *pins[:3])):
        if x is None:
            continue
        name = FT.fresh.audio.label(i)
        signals[i] = x
        event = events[i] = idle(dict(m, id=name))
        activity.append(fixture._activity(x, name, m["sha256"]))
        if i in (0, 1):
            publish(event, 1, first=0, last=85)["end"] = 109440 if i == 0 else 110720
        if i == 2:
            # A later complete clip cannot replace the first partial delivery.
            first = publish(event, 1, first=0, last=19, tick=11)
            first.update(leading_speech_cut=True, command_tail="continued", solo=False)
            publish(event, 5, first=20, last=62, tick=45)
        if i == 508:
            publish(event, 5, first=15, last=54)
        for c in event["clips"]:
            v = x[c["start"] : c["end"]]
            c["rms"] = float(np.float32(np.sqrt(np.square(v, dtype=np.float64).mean())))
    for i, (order, raw) in enumerate(
        zip(FT.fresh.ORDERS, _streams(events), strict=True)
    ):
        (root / FT.fresh.FOLDER / (order + ".jsonl")).write_bytes(raw)
        pins[3 + i] = sha(raw)
    base = FT.fresh.evaluate(root, pins)
    seals = fixture._activity_files(root, "vd86", (activity, activity[::-1]))
    return root, FT.evaluate(root, "vd86", base, seals), signals


def test_sealed_first_publication_including_control_and_cut(bank, capsys):
    root, pin, waves = bank
    rows, info = lab.load(root, "vd86", pin)
    assert info["suite"] == "vd86" and info["baseline"] == pin
    assert info["synthetic_only"] and not info["independent_validation"]
    assert (
        not info["production_authorized_by_report"]
        and not info["physical_actions_measured"]
    )
    assert info["eligible"] == 3
    groups = info["groups"]
    assert (
        groups["all"] == [0, 2, 508]
        and groups["request"] == [0, 2]
        and groups["control"] == [508]
    )
    assert groups["partial"] == [2] and groups["complete"] == [0, 508]
    assert info["excluded"]["too_long"] == [1] and info["excluded"]["no_clip"] == [
        3,
        509,
        511,
    ]
    expected = [
        (0, waves[0][:109440]),
        (2, waves[2][: 19 * F]),
        (508, waves[508][15 * F : 54 * F]),
    ]
    assert info["inventory_sha256"] == sha(
        encode([(i, x.size, sha(x)) for i, x in expected])
    )
    for (i, x), (j, original) in zip(rows, expected, strict=True):
        assert i == j and x.tobytes() == original.tobytes()
        assert type(x) is np.ndarray and x.dtype.str == "<f4" and x.ndim == 1
        assert not x.flags.writeable and x.flags.c_contiguous
        with pytest.raises(ValueError):
            x.setflags(write=True)
    raw = encode(info)
    assert (
        b"blind-vd86" not in raw
        and b"synthetic-sentinel" not in raw
        and b'"text"' not in raw
    )
    assert capsys.readouterr() == ("", "")


def _schedule(lengths):
    # The lower and single-sample boundaries exercise the reader's inclusive
    # domain. FT97 separately restricts which durations a native clip can have.
    x = np.arange(90 * F, dtype=np.int32).astype("<i2").astype("<f4") / 32768
    x.flags.writeable = False
    slots, events, activities = [], [], []
    for i, n in enumerate(lengths):
        key = f"test-{i}"
        c = dict(
            id=key,
            split=("tune", "holdout", "guard")[i % 3],
            request=i % 3 != 2,
            cohort=("reference", "variant", "control")[i % 3],
            goal="f02" if i % 3 != 2 else None,
        )
        m = dict(onset=F, end=F + 5120, samples=x.size, sha256="2" * 64)
        slots.append((c, x, m))
        first = dict(
            start=F, end=n + F, kind=1, leading_speech_cut=True, command_tail="unknown"
        )
        events.append(
            dict(
                id=key,
                frames=90,
                sha256=m["sha256"],
                clips=[first, dict(first, end=F + 5120)],
            )
        )
        activities.append(dict(id=key, sha256=m["sha256"]))
    return slots, events, activities


def test_exact_duration_bands_keep_positions_and_duplicate_pcm():
    lengths = [
        5119,
        5120,
        64000,
        64001,
        78080,
        78081,
        80640,
        80641,
        93440,
        93441,
        102400,
        102401,
        109440,
        109441,
        5120,
    ]
    slots, events, acts = _schedule(lengths)
    slots[1][2].update(onset=F - 1, active_onset=F)
    slots[2][2].update(end=F + 64001, active_end=F + 64000)
    rows, info = lab._inventory("ba1", PIN, slots, events, acts)
    assert info["excluded"] == dict(
        missing_wave=[], no_clip=[], too_short=[0], too_long=[13]
    )
    groups = info["groups"]
    assert groups["all"] == list(range(1, 13)) + [14]
    assert groups["partial"] == [1, 2]
    assert groups["off_literal"] == [3, 6, 9, 12]
    assert info["population"]["off_literal"] == [0, 3, 6, 9, 12]
    assert groups["split/holdout"] == [1, 4, 7, 10]
    assert groups["split/guard"] == groups["control"] == [2, 5, 8, 11, 14]
    assert [groups[b] for b in lab.BANDS] == [
        [1, 2, 14],
        [3, 4],
        [5, 6],
        [7, 8],
        [9, 10],
        [11, 12],
    ]
    assert [(i, x.size) for i, x in rows] == [(i, lengths[i]) for i in groups["all"]]
    assert rows[0][1].tobytes() == rows[-1][1].tobytes()
    assert info["inventory_sha256"] == sha(
        encode([(i, len(x), sha(x)) for i, x in rows])
    )


@pytest.mark.parametrize(
    "fault",
    [
        "split",
        "cohort",
        "event",
        "activity",
        "link",
        "type",
        "alias",
        "bounds",
        "grid",
        "kind",
        "hole",
        "zero",
        "nan",
        "quantization",
    ],
)
def test_mutated_binding_or_samples(fault):
    slots, events, acts = _schedule([64000])
    case, x, m = slots[0]
    if fault == "split":
        case["split"] = "evaluation"
    elif fault == "cohort":
        case["request"] = 1
    elif fault == "event":
        events[0]["id"] = "other"
    elif fault == "activity":
        acts[0]["sha256"] = "3" * 64
    elif fault == "link":
        m["samples"] += F
    elif fault == "type":
        slots[0] = (case, x.astype("<f8"), m)
    elif fault == "alias":
        slots[0] = (case, x.copy(), m)
    elif fault == "bounds":
        events[0]["clips"][0]["start"] = True
    elif fault == "grid":
        events[0]["clips"][0]["start"] = 1
    elif fault == "kind":
        events[0]["clips"][0]["kind"] = 3
    elif fault == "hole":
        slots[0] = (case, None, None)
    else:
        y = x.copy()
        y[F] = {"zero": -0.0, "nan": np.nan, "quantization": 0.25 / 32768}[fault]
        y.flags.writeable = False
        slots[0] = (case, y, m)
    with pytest.raises(Invalid):
        lab._inventory("ba1", PIN, slots, events, acts)


@pytest.mark.parametrize(
    "fault",
    [
        "pin",
        "suite",
        "foreign",
        "swapped",
        "base",
        "permission",
        "neighbor",
        "escape",
        "drift",
    ],
)
def test_seals_and_schedule_cannot_be_rebound(tmp_path, monkeypatch, bank, fault):
    original, pin, _ = bank
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "ft97-vd86"
    _, data = FT._sealed(original / "ft97-vd86", pin)
    doc = deepcopy(FT.store.record(data, "test"))
    a = doc["activity"]
    f, r = a
    if fault == "suite":
        doc["suite"] = "ba1"
    elif fault == "foreign":
        a["extra.jsonl"] = PIN
    elif fault == "swapped":
        a[f], a[r] = a[r], a[f]
    elif fault == "base":
        doc["seal"] = PIN
    body = encode(doc)
    FT.store.store_new(root, folder, {FT.SUMMARY: body})
    if fault == "permission":
        (folder / FT.SUMMARY).chmod(0o644)
    elif fault == "neighbor":
        (folder / "extra").write_bytes(b"x")
    if fault in ("base", "swapped", "drift"):
        real = FT.verified

        def check(_, suite, base, pins, verify):
            out = real(original, suite, base, pins, verify=pin)
            if fault == "drift":
                other = root / "changed"
                FT.store.publish(other, body)
                other.replace(folder / FT.SUMMARY)
            return out

        monkeypatch.setattr(FT, "verified", check)
    else:
        monkeypatch.setattr(
            FT, "verified", lambda *a, **kw: pytest.fail("unexpected replay")
        )
    issue = {
        "base": "ac7_seal",
        "swapped": "ac7_seal",
        "pin": "ac7_seal",
        "permission": "ac7_private",
        "neighbor": "ft97_files",
        "drift": "rt101i_changed",
        "escape": "rt101i_suite",
    }.get(fault, "rt101i_schedule")
    with pytest.raises(Invalid, match=f"^{issue}$"):
        lab.load(
            root,
            "../vd86" if fault == "escape" else "vd86",
            PIN if fault == "pin" else sha(body),
        )


@pytest.mark.parametrize("fault", ["summary", "slot", "event", "activity"])
def test_replayed_summary_and_population_must_still_match(bank, monkeypatch, fault):
    root, pin, _ = bank
    real = FT.verified

    def changed(*args, **kwargs):
        slots, events, activity, summary = real(*args, **kwargs)
        if fault == "summary":
            summary = dict(summary, synthetic_only=False)
        elif fault == "slot":
            slots = slots[:-1]
        elif fault == "event":
            events = events[:-1]
        else:
            activity = activity[:-1]
        return slots, events, activity, summary

    monkeypatch.setattr(FT, "verified", changed)
    with pytest.raises(Invalid, match="^rt101i_replay$"):
        lab.load(root, "vd86", pin)
