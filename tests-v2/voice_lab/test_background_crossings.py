"""HC1067. Separate acoustic opportunities, NoSpeech and publication."""

import itertools

import numpy as np
import pytest

import background_crossings as c
from experiment import Invalid
from transfer_acoustics import Frame


def signal(j=15, gap=31, lost=2, vote=0.49, onset_level=197, quiet=131):
    n = j + 50
    pcm = np.full((n, c.FRAME), quiet, dtype="<i2")
    pcm[j + 33 - lost : j + 36] = onset_level
    vad = [0.0] * n
    vad[j + 33 - lost : j + 33] = [vote] * lost
    vad[j + 33 : j + 36] = [0.50] * 3
    ticks = tuple(
        Frame(vad[i], c.PRIMARY_MIN if i in (j, j + gap) else 0.0, 0.0, 0.0)
        for i in range(n)
    )
    return ticks, pcm.tobytes()


def measure(ticks, raw, sent=False, rejected=0):
    event = dict(frames=len(ticks), clips=[{}] if sent else [], no_speech=rejected)
    return c._measure(ticks, raw, event)


@pytest.mark.parametrize("gap", [30, 31, 32, 47, 48, 49])
@pytest.mark.parametrize("lost", [1, 2])
def test_distance_is_inclusive_and_a_pulse_need_not_imply_a_rejection(gap, lost):
    row = measure(*signal(gap=gap, lost=lost))
    assert all(row[k] == int(31 <= gap <= 48) for k in c.CONDITIONS)
    assert row["pair_and_no_speech"] == 0
    assert row["primary"] == row["absent_primary"] == 1
    assert row["published"] == 0


@pytest.mark.parametrize(
    "vote,onset,weak",
    [(0.19, 0, 0), (c.native_score(0.20), 1, 1), (0.49, 1, 1), (0.50, 1, 0)],
)
@pytest.mark.parametrize("lost", [1, 2])
def test_old_probability_and_length(vote, onset, weak, lost):
    row = measure(*signal(lost=lost, vote=vote), sent=True, rejected=1)
    assert row["pair_and_no_speech"] == 1 and row["published_primary"] == 1
    assert (row["onset"], row["weak_onset"]) == (onset, weak)


@pytest.mark.parametrize(
    "change",
    [
        "silence",
        "above",
        "below",
        "short",
        "preroll",
        "gap",
        "pause",
        "low_last",
        "partial",
    ],
)
def test_opportunity_survives_a_failed_level_or_continuity_condition(change):
    j = 14 if change == "preroll" else 15
    ticks, raw = signal(
        j=j,
        quiet={"silence": 0, "above": 132}.get(change, 131),
        onset_level=196 if change == "below" else 197,
    )
    if change == "partial":
        with pytest.raises(Invalid, match="hc1067_frames"):
            measure(ticks, raw[:-1])
        return
    if change == "short":
        ticks = ticks[: j + 35]
        raw = raw[: len(ticks) * 2 * c.FRAME]
    if change in {"gap", "low_last", "pause"}:
        i = j + {"gap": 30, "low_last": 35, "pause": 32}[change]
        ticks = (
            ticks[:i]
            + (ticks[i]._replace(vad=0.21 if change == "gap" else 0.0),)
            + ticks[i + 1 :]
        )
    row = measure(ticks, raw)
    assert row["pair"] == 1 and row["onset"] == 0
    assert row["low_first"] == int(change not in {"preroll", "silence", "above"})
    assert row["quiet_run"] == int(change not in {"preroll", "silence", "above", "gap"})


@pytest.mark.parametrize(
    "first,secondary,sent", tuple(itertools.product([False, True], repeat=3))
)
def test_mutually_exclusive_arms_at_native_thresholds(first, secondary, sent):
    def peak(floor, hit):
        return floor if hit else float(np.nextafter(np.float32(floor), np.float32(0)))

    ticks = (Frame(0, peak(c.PRIMARY_MIN, first), peak(c.BANK_MIN, secondary), 1.0),)
    row = measure(ticks, bytes(c.FRAME * 2), sent=sent, rejected=1)
    arm = {
        (False, False): "neither",
        (False, True): "bank",
        (True, False): "primary",
        (True, True): "both",
    }[first, secondary]
    assert sum(row[k] for k in c.ARMS) == row[arm] == 1
    assert row[("published_" if sent else "absent_") + arm] == 1
    assert row["any_no_speech"] == 1 and not row["pair_and_no_speech"]


def test_never_count_multiple_peaks_twice_or_depend_on_crossing_order():
    ticks, raw = signal()
    more = tuple(
        t._replace(primary=0.95) if i in (1, 48) else t for i, t in enumerate(ticks)
    )
    assert measure(more, raw) == measure(ticks, raw)
    assert measure(more, raw)["onset"] == 1


def test_no_report_if_reordering_changes_cases_or_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "_pass", lambda root, reverse: ("b" if reverse else "a", {}))
    with pytest.raises(Invalid, match="hc1067_order"):
        c.evaluate(tmp_path)


@pytest.mark.parametrize("value,level", [(0.0, 0), (0.19, 190), (0.33, 100)])
def test_inconclusive_preceding_block_changes_only_the_sensitivity_count(value, level):
    ticks, raw = signal(lost=1)
    i = 15 + 31
    ticks = ticks[:i] + (ticks[i]._replace(vad=value),) + ticks[i + 1 :]
    pcm = np.frombuffer(raw, "<i2").copy().reshape(-1, c.FRAME)
    pcm[i].fill(level)
    r = measure(ticks, pcm.tobytes())
    assert r["last_active"] == 1 and r["onset"] == 0 and r["weak_onset"] == 0


@pytest.mark.parametrize("n", [31, 32, 50, 51])
def test_opportunity_denominators_at_frame_boundaries(n):
    ticks, raw = signal()
    ticks = tuple(
        t._replace(primary=float(i in (0, 15, 31, 46))) for i, t in enumerate(ticks[:n])
    )
    r = measure(ticks, raw[: n * c.FRAME * 2])
    assert r["two_crossings"] == 1
    assert r["pair"] == r["long_for_pair"] == int(n >= 32)
    assert r["pair_with_margin"] == r["long_for_onset"] == int(n >= 51)


@pytest.fixture
def sealed(monkeypatch):
    # Reuse just two silent buffers. Each identity, label, partition and
    # publication still has to survive both passes and the final reopen.
    counts, words, frames, events = {}, {}, {}, {}
    pcm = {n: bytes(n * 2 * c.FRAME) for n in (130, 131)}
    ticks = {n: (Frame(0.0, 0.0, 0.0, 0.0),) * n for n in pcm}

    def groups(key, case):
        i = int(key)
        if i < 28:
            return ("all", "requests", "f02")
        if i < 48:
            return ("all", "requests", "f04")
        if i < 222:
            return ("all", "requests")
        return ("all", "controls")

    for i in range(1204):
        n = 131 if i < 443 else 130
        k = str(i)
        counts[k] = dict(split=c.SPLITS[i % 3])
        words[k] = pcm[n]
        frames[k] = ticks[n]
        events[k] = dict(
            frames=n, clips=[{}] if i < 132 or 222 <= i < 402 else [], no_speech=0
        )
    obj = c.inputs.Bank(counts, words, frames, {"normal": events})
    calls = []

    def open_bank(root):
        calls.append(root)
        return obj

    monkeypatch.setattr(c.inputs.Bank, "binding", lambda self: c.BANK)
    monkeypatch.setattr(c.inputs, "prepare", open_bank)
    monkeypatch.setattr(c.panel, "_groups", groups)
    return obj, calls


def test_full_partitions_and_seals_are_checked_on_three_opens(sealed, tmp_path):
    _, calls = sealed
    out = c.evaluate(tmp_path)
    assert calls == [tmp_path] * 3
    assert (
        out["source"]["BACKGROUND_CROSSINGS.md"] == out["protocol_sha256"] == c.PROTOCOL
    )
    assert not out["production_authorized_by_report"] and out["synthetic_only"]
    assert not out["independent_validation"] and out["reverse_equal"]
    t = out["groups"]["total"]
    assert (
        t["requests"]["absent_neither"] == 90
        and t["controls"]["published_neither"] == 180
    )
    assert t["all"]["two_crossings"] == 0 and t["all"]["long_for_onset"] == 1204
    assert len(out["observations_sha256"]) == 64


@pytest.mark.parametrize(
    "cause,code",
    [
        ("split", "split"),
        ("missing", "census"),
        ("coverage", "census"),
        ("label", "groups"),
        ("wrong", "source"),
        ("last", "final"),
        ("protocol", "protocol"),
        ("source", "final"),
        ("module", "modules"),
    ],
)
def test_no_partial_or_unsealed_results(sealed, tmp_path, monkeypatch, cause, code):
    obj, calls = sealed
    if cause == "split":
        obj.cases["0"]["split"] = "pool"
    elif cause == "missing":
        del obj.cases["0"]
    elif cause == "coverage":
        obj.events["normal"]["0"]["clips"] = []
    elif cause == "label":
        monkeypatch.setattr(c.panel, "_groups", lambda *args: ("requests", "requests"))
    elif cause in {"wrong", "last"}:
        monkeypatch.setattr(
            c.inputs.Bank,
            "binding",
            lambda self: "changed" if cause == "wrong" or len(calls) == 3 else c.BANK,
        )
    elif cause == "protocol":
        monkeypatch.setattr(c, "PROTOCOL", "0" * 64)
    elif cause == "module":
        monkeypatch.setattr(c.panel, "__file__", str(tmp_path / "background_panel.py"))
    else:
        source = c._source
        monkeypatch.setattr(c, "_source", lambda: source() | dict(changed=bool(calls)))
    with pytest.raises(Invalid, match="^hc1067_" + code + "$"):
        c.evaluate(tmp_path)


def test_full_census_distinguishes_adjacent_frames_from_separate_peaks(
    sealed, tmp_path
):
    obj, calls = sealed
    for key, primary, secondary in (
        ("0", {15, 46}, False),
        ("28", {15, 16}, True),
        ("132", set(), True),
        ("222", {15, 63}, False),
    ):
        obj.frames[key] = tuple(
            t._replace(
                primary=c.PRIMARY_MIN if i in primary else 0.0,
                bank=c.BANK_MIN if secondary and i == 3 else 0.0,
            )
            for i, t in enumerate(obj.frames[key])
        )
    g = c.evaluate(tmp_path)["groups"]
    assert calls == [tmp_path] * 3
    assert g["tune"]["f02"]["published_primary"] == 1
    assert g["guard"]["f04"]["published_both"] == 1
    assert g["guard"]["f04"]["two_crossings"] == 1
    assert g["guard"]["f04"]["pair"] == 0
    assert g["tune"]["requests"]["absent_bank"] == 1
    assert g["tune"]["controls"]["pair"] == 1
    assert g["total"]["all"]["two_crossings"] == 3
    assert g["total"]["all"]["pair"] == 2


def test_disagreeing_margins_stop_the_census(sealed, tmp_path, monkeypatch):
    measure_wave = c._measure

    def invalid(*args):
        # The total published and the four arms still balance.
        return measure_wave(*args) | dict(pair_with_margin=1)

    monkeypatch.setattr(c, "_measure", invalid)
    with pytest.raises(Invalid, match="^hc1067_counts$"):
        c.evaluate(tmp_path)


def test_cannot_issue_receipt_if_one_source_disappears(sealed, tmp_path, monkeypatch):
    read = c.Path.read_bytes

    def missing(path):
        if path.name == "BACKGROUND_CROSSINGS.md":
            raise FileNotFoundError
        return read(path)

    monkeypatch.setattr(c.Path, "read_bytes", missing)
    with pytest.raises(Invalid, match="^hc1067_path$"):
        c.evaluate(tmp_path)
    assert not sealed[1]
