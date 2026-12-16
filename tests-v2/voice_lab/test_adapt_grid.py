"""SC2-G. Synthetic waveform fixtures, real P12 scan and model-free heads."""

import json
import math
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

import adapt_grid as ag
from experiment import Invalid
from test_experiment import write
from test_solo_island_inputs import make_wave

F = ag.FRAME
N = 30


def decision(anchor, margin=0.5):
    frame = anchor + 15 if anchor is not None and anchor + 15 <= N else None
    return dict(
        anchor=anchor, decision=frame, margin=margin if frame is not None else None
    )


def identify(pcm):
    assert type(pcm) is np.ndarray and pcm.dtype == np.float32
    assert not pcm.flags.writeable and pcm.shape == (N * F,)
    with pytest.raises(ValueError):
        pcm.flags.writeable = True
    i = (int(pcm[12 * F] * 32768) - 1024) // 512
    expected = [(1024 + 512 * i if 12 <= j < 16 else 8 + j) / 32768 for j in range(N)]
    np.testing.assert_array_equal(pcm, np.repeat(expected, F))
    return i


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    bank = root / "tune"
    bank.mkdir()
    # Non-sorted order. Three local/explicit/group off labels and both
    # classes of controls. Wakes here must be counted at any point.
    ids = [4, 1, 7, 8, 53, 56, 33]
    cases = [make_wave(bank, i, True)[0] for i in ids]
    manifest = bank / "manifest.jsonl"
    write(manifest, *cases)
    monkeypatch.setitem(ag.ctc_crops.BANKS, "tune", ag.digest(manifest))
    monkeypatch.setattr(ag.exp, "expected_grid", lambda *args: {c["id"] for c in cases})
    models = root / "assets/models/wakeword"
    models.mkdir(parents=True)
    for name in (*ag.wake.FRONT, ag.wake.REFERENCE):
        path = models / name
        path.write_bytes(("stand-in " + name).encode())
        if name == ag.wake.REFERENCE:
            monkeypatch.setattr(ag.wake, "P12", ag.digest(path))
        else:
            monkeypatch.setitem(ag.wake.FRONT, name, ag.digest(path))
    t = SimpleNamespace(
        root=root,
        bank=bank,
        ids=ids,
        cases=cases,
        seen=[],
        scanned=[],
        wave=bank / (cases[0]["id"] + ".wav"),
        model=models / ag.wake.REFERENCE,
        manifest=manifest,
        first={4: 20, 1: None, 7: 12, 8: 26, 53: None, 56: None, 33: 26},
        anchors={4: None, 1: 0, 7: 11, 8: 12, 53: 15, 56: 0, 33: 16},
        margin=0.5,
        quiet=0.05,
    )

    def stream(pcm):
        i = identify(pcm)
        t.scanned.append(i)
        vectors = np.zeros((N, 96), np.float32)
        vectors[:, 0] = i
        vectors[:, 1] = np.arange(N) + 1
        return vectors

    def head(window):
        assert window.shape == (12, 96)
        i, tick = map(int, window[-1, :2])
        if i == 7 and tick == 24:  # must not rescue the early hit at 12
            return 1.0
        if tick == t.first[i]:
            return float(np.float32(0.9))
        return float(np.float32(t.quiet))

    def observe(pcm):
        i = identify(pcm)
        t.seen.append(i)
        return decision(t.anchors[i], t.margin)

    monkeypatch.setattr(ag.wake, "Stream", lambda paths: stream)
    monkeypatch.setattr(ag.wake, "detector", lambda path: head)
    t.observe = observe
    t.run = lambda reverse=False: ag.evaluate(root, "tune", t.observe, reverse)
    return t


def test_complete_waves_reverse_order_same_report_with_no_case_data(lab):
    direct = lab.run()
    reverse = lab.run(True)
    assert direct == reverse
    assert lab.seen == lab.scanned == lab.ids + lab.ids[::-1]
    assert direct["synthetic_only"] and not direct["opens_reserve"]
    assert not direct["production_authorized_by_report"]
    assert len(direct["results_sha256"]) == 64
    raw = json.dumps(direct, allow_nan=False)
    for case in lab.cases:
        for key in ("id", "text", "sha256", "voice"):
            assert case[key] not in raw
    assert str(lab.root) not in raw
    assert direct["groups"] == direct["profiles"]["near"]


def test_equal_totals_hide_two_replacements_and_ambiguous_first_hits(lab):
    report = lab.run()
    groups = report["groups"]
    req = groups["requests"]
    assert req["n"] == 4
    assert req["p12"]["timely"] == req["adapted"]["timely"] == 2
    assert req["adapted"]["timely_gained"] == req["adapted"]["timely_lost"] == 2
    assert req["p12"]["premature"] == req["union"]["premature"] == 1
    assert req["adapted"]["late"] == req["intersection"]["late"] == 1
    assert req["union"]["timely"] == 3
    assert req["intersection"]["timely"] == 1
    assert req["paired"] == dict(
        both=2,
        neither=0,
        p12_first=2,
        adapted_first=0,
        same_frame=0,
        both_timely=0,
        p12_only=1,
        adapted_only=1,
        delta_ms=dict(n=2, p50=80, p95=1120, p99=1120),
    )
    assert groups["off"] == req
    assert groups["off_here"]["adapted"]["timely_gained"] == 1
    assert groups["off_escritorio"]["adapted"]["timely_lost"] == 1
    assert groups["room_off"]["adapted"]["timely_gained"] == 1
    assert groups["room_off"]["adapted"]["timely_lost"] == 1
    assert groups["all"]["window"] == dict(
        no_anchor=1, short_tail=1, decisions=5, left_padded=2, tied_margin=0
    )
    assert set(report["blockers"]["adapted"]) == {
        "lost_timely_request",
        "new_late",
        "new_unnamed",
        "new_named_nonorder",
        "no_off_gain",
    }


def test_controls_fail_for_additions_at_any_time_even_if_the_net_is_zero(lab):
    report = lab.run()
    groups = report["groups"]
    assert groups["unnamed"]["adapted"]["any"] == groups["unnamed"]["p12"]["any"] == 1
    assert (
        groups["unnamed"]["adapted"]["any_added"]
        == groups["unnamed"]["adapted"]["any_removed"]
        == 1
    )
    assert groups["quotes"]["adapted"]["late"] == 1
    assert groups["negated"]["union"]["any_added"] == 1
    assert groups["named_nonorders"]["adapted"]["timely"] == 1
    assert groups["controls"]["union"]["any"] == 3
    assert groups["controls"]["intersection"]["any"] == 0
    assert set(report["blockers"]["union"]) == {"new_unnamed", "new_named_nonorder"}


@pytest.mark.parametrize("anchor", [None, 0, 4, 5, 15, 16, 29])
def test_legal_anchor_and_last_decision(anchor):
    item = decision(anchor)
    assert ag._window(item, N) == item


@pytest.mark.parametrize(
    "item",
    [
        None,
        (),
        {},
        dict(decision(1), extra=1),
        dict(decision(0), anchor=False),
        dict(decision(0), decision=15.0),
        dict(decision(0), decision=14),
        dict(decision(None), anchor=15),
        dict(decision(None), anchor=30),
        dict(decision(None), anchor=-1),
        dict(decision(None), decision=15),
        dict(decision(None), margin=0.1),
        dict(decision(16), decision=31),
        dict(decision(16), margin=0.1),
        dict(decision(1), anchor=None),
        *(
            decision(0, m)
            for m in (None, True, 0, math.nan, math.inf, -math.inf, np.float32(0.4))
        ),
    ],
)
def test_malformed_or_omitted_observation_cannot_look_like_a_miss(item):
    with pytest.raises(Invalid):
        ag._window(item, N)


@pytest.mark.parametrize(
    "margin,cross", [(0.0, False), (-0.0, False), (-0.1, False), (math.ulp(0.0), True)]
)
def test_margin_is_strict_and_frame_means_end_not_start(margin, cross):
    row = dict(p12=dict(first=15), window=decision(0, margin))
    assert ag._crossings(row) == dict(
        p12=15,
        adapted=15 if cross else None,
        union=15,
        intersection=15 if cross else None,
    )


def test_half_open_onset_and_inclusive_tail_use_sample_precision():
    cases = {
        i: dict(onset=o, end=e)
        for i, (o, e) in enumerate(
            [
                (20 * F, 26 * F),
                (20 * F - 1, 26 * F),
                (5 * F, 10 * F),
                (5 * F, 10 * F - 1),
            ]
        )
    }
    state = ag._states(cases, "p12", cases, {k: dict(p12=20) for k in cases})
    assert state == dict(any={0, 1, 2, 3}, premature={0}, timely={1, 2}, late={3})


@pytest.mark.parametrize("change", ["margin", "p12_subthreshold", "crossing", "anchor"])
def test_digest_catches_changes_without_aggregate_changes(lab, change):
    direct = lab.run()
    if change == "margin":
        lab.margin = math.nextafter(0.5, 1.0)
    elif change == "p12_subthreshold":
        lab.quiet = 0.01
    elif change == "crossing":
        lab.first[53] = 29
    else:
        lab.anchors[33] = 17
    after = lab.run(True)
    assert direct.pop("results_sha256") != after.pop("results_sha256")
    if change != "crossing":
        assert direct == after


def test_small_state_leak_in_observer_breaks_reverse_parity(lab):
    watch = lab.observe

    def observe(pcm):
        result = watch(pcm)
        if result["margin"] is not None:
            result["margin"] += len(lab.seen) % len(lab.ids)
        return result

    lab.observe = observe
    assert lab.run()["results_sha256"] != lab.run(True)["results_sha256"]


@pytest.mark.parametrize(
    "split,expected",
    [
        ("tune", (102, 246, 234, 30, 18, 6, 6, 12)),
        ("guard", (0, 576, 288, 84, 108, 0, 0, 0)),
        ("holdout", (120, 160, 80, 32, 56, 8, 8, 8)),
    ],
)
def test_registered_cohorts_profiles_and_gain_outside_training(split, expected):
    cases, rows = {}, {}
    profiles = ag.PROFILES[:2] if split == "tune" else ag.PROFILES
    for v in range(len(ag.corpus.VOICES[split])):
        for i, (text, label) in enumerate(ag.corpus.phrases(split)):
            for p, profile in enumerate(profiles):
                key = f"{split}-{v}-{i:03}-{p}"
                cases[key] = dict(
                    id=key,
                    text=text,
                    expected=label,
                    request=label != "none",
                    named=ag.measure.words(text)[:1] == ["nexa"],
                    split=split,
                    onset=9 * F,
                    end=21 * F,
                    sha256="f" * 64,
                    profile=profile,
                )
                rows[key] = dict(p12=dict(first=None), window=decision(None))
    info = dict(split=split)
    report = ag._summarize(info, cases, rows)
    tags = (
        "requests",
        "controls",
        "unnamed",
        "negated",
        "quotes",
        "off_here",
        "off_escritorio",
        "room_off",
    )
    assert tuple(report["groups"][g]["n"] for g in tags) == expected
    assert list(report["profiles"]) == list(profiles)
    for g in ag.GROUPS:
        assert (
            sum(view[g]["n"] for view in report["profiles"].values())
            == report["groups"][g]["n"]
        )
    if split == "guard":
        assert report["blockers"]["adapted"] == []
        assert report["groups"]["requests"]["n"] == 0
        assert not report["production_authorized_by_report"]
    else:
        reasons = report["blockers"]["adapted"]
        assert "no_off_gain" in reasons
        assert ("no_unseen_voice_gain" in reasons) == (split == "holdout")
        selected = next(k for k, c in cases.items() if "off_here" in ag._tags(c))
        rows[selected]["window"] = decision(5)
        result = ag._summarize(info, cases, rows)
        assert result["blockers"]["adapted"] == []
        assert result["blockers"]["union"] == []
        assert "no_off_gain" in result["blockers"]["intersection"]
        assert (
            not result["opens_reserve"]
            and not result["production_authorized_by_report"]
        )


def test_union_can_invalidate_a_correct_trigger_with_an_earlier_false_hit(lab):
    case = lab.cases[0] | dict(onset=15 * F)
    k = case["id"]
    rows = {k: dict(p12=dict(first=16), window=decision(0))}
    report = ag._summarize(dict(split="tune"), {k: case}, rows)
    req = report["groups"]["requests"]
    assert req["paired"]["adapted_first"] == 1
    assert req["paired"]["delta_ms"]["p50"] == -80
    assert req["intersection"]["timely"] == 1
    for arm in ("adapted", "union"):
        assert req[arm]["premature_added"] == req[arm]["timely_lost"] == 1
        assert {"new_premature", "lost_timely_request"} <= set(report["blockers"][arm])


def test_f32_gate_and_zero_margin_are_different_decisions(lab):
    lab.quiet = float(np.nextafter(np.float32(0.9), np.float32(0)))
    lab.margin = -0.0
    all_rows = lab.run()["groups"]["all"]
    assert all_rows["p12"]["any"] == 4
    assert all_rows["adapted"]["any"] == 0
    assert all_rows["window"]["tied_margin"] == 5
    lab.quiet = float(np.float32(0.9))
    assert lab.run()["groups"]["all"]["p12"]["premature"] == len(lab.ids)


@pytest.mark.parametrize(
    "attack",
    [
        "missing",
        "extra",
        "manifest",
        "short",
        "symlink",
        "hardlink",
        "asset",
        "changed",
        "metadata",
        "trailing",
        "wav_alias",
    ],
)
def test_reject_an_unverified_bank_before_observation(lab, attack, monkeypatch):
    other = lab.root / "substitute"
    if attack == "missing":
        lab.wave.unlink()
    elif attack == "extra":
        (lab.bank / "unexpected").write_bytes(b"x")
    elif attack == "manifest":
        lab.manifest.write_bytes(lab.manifest.read_bytes() + b" ")
    elif attack == "short":
        lab.wave.write_bytes(lab.wave.read_bytes()[:-1])
    elif attack == "symlink":
        lab.wave.rename(other)
        lab.wave.symlink_to(other)
    elif attack == "hardlink":
        os.link(lab.wave, other)
    elif attack == "asset":
        lab.model.write_bytes(b"substituted")
    elif attack == "changed":
        raw = lab.wave.read_bytes()
        lab.wave.write_bytes(raw[:-2] + b"\x00\x00")
    elif attack == "wav_alias":
        lab.wave.write_bytes((lab.bank / (lab.cases[-1]["id"] + ".wav")).read_bytes())
    else:
        raw = lab.wave.read_bytes()
        if attack == "trailing":
            raw += b"trailing bytes outside RIFF"
        else:
            # A formally readable WAV with a different byte-rate header.
            raw = raw[:28] + struct.pack("<I", 64000) + raw[32:]
        lab.wave.write_bytes(raw)
        lab.cases[0]["sha256"] = ag.digest(lab.wave)
        write(lab.manifest, *lab.cases)
        monkeypatch.setitem(ag.ctc_crops.BANKS, "tune", ag.digest(lab.manifest))
        # Ordinary wave.open and matching manifest hashes would both pass.
        assert ag.exp.validate_bank(lab.bank)[1]["cases"] == len(lab.cases)
    with pytest.raises(Invalid):
        lab.run()
    assert not lab.seen and not lab.scanned


@pytest.mark.parametrize(
    "attack",
    ["same_bytes", "asset", "manifest", "other_wave", "substitute", "new_file"],
)
def test_changes_during_inference_fail_even_after_last_wave(lab, attack):
    def on_last(pcm):
        item = lab.observe(pcm)
        if len(lab.seen) == len(lab.ids):
            if attack == "same_bytes":
                lab.wave.write_bytes(lab.wave.read_bytes())
            elif attack == "asset":
                lab.model.write_bytes(b"other")
            elif attack == "manifest":
                write(lab.manifest, *reversed(lab.cases))
            elif attack == "other_wave":
                lab.wave.write_bytes(b"invalid")
            elif attack == "new_file":
                (lab.bank / "extra").touch()
            else:
                copy = lab.root / "copy"
                copy.write_bytes(lab.wave.read_bytes())
                copy.replace(lab.wave)
        return item

    with pytest.raises(Invalid):
        ag.evaluate(lab.root, "tune", on_last, False)
    assert lab.seen == lab.ids


def test_reject_short_read_of_pinned_wav_before_affected_callback(lab, monkeypatch):
    real = ag.spanish_inputs.os.read

    def short(fd, n):
        raw = real(fd, n)
        return raw[:-2] if n == lab.wave.stat().st_size + 1 else raw

    monkeypatch.setattr(ag.spanish_inputs.os, "read", short)
    with pytest.raises(Invalid):
        lab.run()
    assert not lab.seen


def test_p12_length_cannot_silently_change_clock(lab, monkeypatch):
    monkeypatch.setattr(
        ag.wake, "Stream", lambda paths: lambda pcm: np.zeros((29, 96), np.float32)
    )
    with pytest.raises(Invalid, match="sc2g_p12_length"):
        lab.run()


@pytest.mark.parametrize("split", ["blind", "hf2", "../guard", "tune/", None, [], True])
def test_disallowed_banks_rejected_before_lookup(split, monkeypatch):
    monkeypatch.setattr(ag.exp, "outside", lambda p: pytest.fail("filesystem"))
    with pytest.raises(Invalid, match="sc2g_split"):
        ag.evaluate(None, split, lambda x: None, False)


@pytest.mark.parametrize("flag", [0, 1, "True", None])
def test_traversal_flag_must_be_bool(lab, flag):
    with pytest.raises(Invalid):
        lab.run(flag)
    assert not lab.seen


def test_incomplete_observer_never_yields_partial_metrics(lab):
    def stop(pcm):
        value = lab.observe(pcm)
        if len(lab.seen) == len(lab.ids):
            raise RuntimeError("untrusted value in callback")
        return value

    with pytest.raises(Invalid, match="^sc2g_failed$"):
        ag.evaluate(lab.root, "tune", stop, False)


def test_unrounded_p12_gate_would_drop_exact_ties(lab, monkeypatch):
    monkeypatch.setattr(ag.wake, "GATE_F32", 0.90)
    with pytest.raises(Invalid, match="sc2g_contract"):
        lab.run()
    assert not lab.seen and not lab.scanned
