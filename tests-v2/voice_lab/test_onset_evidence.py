"""FT97-V. Numeric S16 frames, synthetic activities and existing capture readers."""

from copy import deepcopy
import json
from math import sqrt

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
import onset_evidence as lab
from test_boundary_trace import _manifest
from test_dual_phase_events import idle
from test_fresh_measure import _install
from test_wake_onset_gate import below, event, f32, tick
import voice_design_matrix as matrix

F = 1280


def _ticks(first=11, last=30, n=37):
    ticks = [tick()] * n
    ticks[first:last] = [tick(800, 0.35)] * (last - first)
    for i in range(30, min(34, n)):
        ticks[i] = tick(bank=0.55)
    return ticks


def _case(ticks, *, request=True, cohort="reference", profile="near"):
    data = np.repeat(np.array([t.rms for t in ticks], dtype="<f4"), F)
    data[1::2] *= -1
    e = event(ticks)
    units = (data * 32768).astype("<i2")
    e["sha256"] = sha(to_wave(units.tobytes()))
    c = dict(
        request=request,
        cohort=cohort if request else "control",
        profile=profile,
        split="holdout",
        goal="f02" if request else None,
    )
    m = dict(
        profile=profile, samples=len(data), sha256=e["sha256"], pcm_sha256=sha(units)
    )
    a = dict(id=e["id"], sha256=e["sha256"], activity=[[t.vad, t.rms] for t in ticks])
    return (c, data, m), e, a


def _report(*cases):
    return lab._report("ba1", *map(list, zip(*cases, strict=True)))["groups"]


@pytest.mark.parametrize("first,extra", [(10, 0), (11, 1), (12, 1), (13, 0)])
def test_lead_bounds_and_pending_crossings_count_once(first, extra):
    result = _report(_case(_ticks(first)))["all"]
    assert result["eligible"] == 1
    assert result["high_frames"] == 4
    assert result["candidates"] == 1
    assert result["opportunities"] == extra
    assert result["opportunity_positions"] == ([0] if extra else [])
    assert result["at_cross"] == {"ok": 1}
    if extra:
        assert result["outcome"] == {"short_lead": 1}
    if first == 13:
        assert result["outcome"] == {"acoustic_pass": 1}


def test_strict_silence_before_and_after_and_all_five_ticks():
    ticks = _ticks()
    [candidate] = lab.gate.describe(ticks, event(ticks))["candidates"]
    assert lab._opportunity(ticks, candidate)
    # The first two levels are measured at crossing. The third sample
    # clears that ceiling and fails the stricter limit at expiration.
    assert candidate["at_cross"]["quiet_limit"] > candidate["at_fire"]["quiet_limit"]
    for amp, count in [(65, 1), (66, 0)]:
        changed = ticks.copy()
        changed[8] = tick(amp)
        result = _report(_case(changed))["all"]
        assert result["outcome"] == {"short_lead": 1}
        assert result["opportunities"] == count
    for pos in range(6, 11):
        for vad, allowed in [(below(0.35), True), (f32(0.35), False)]:
            changed = ticks.copy()
            changed[pos] = tick(vad=vad)
            assert lab._opportunity(changed, candidate) is allowed
    for key in ("at_cross", "at_fire"):
        altered = deepcopy(candidate)
        altered[key]["quiet_limit"] = ticks[6].rms
        assert not lab._opportunity(ticks, altered)


def test_multiple_reasons_and_repeated_opportunities_are_partitioned():
    first = _case(_ticks(10, 26))
    repeated = _case(_ticks() + _ticks(), cohort="variant", profile="far")
    end = _case(_ticks(n=33), request=False)
    no_voice = _case([tick(bank=0.55)] * 2, request=False)
    data = _report(first, repeated, end, no_voice)
    all_rows = data["all"]
    assert all_rows["outcome"] == {
        "short_lead+loud_head+no_recent_vad": 1,
        "short_lead": 2,
        "unfinished": 1,
        "no_prior_vad": 2,
    }
    assert all_rows["eligible_wave_outcomes"].total() == 4
    assert all_rows["candidates"] == 6 and all_rows["opportunity_candidates"] == 2
    assert all_rows["opportunity_positions"] == [1]
    assert data["profile/far/off_variant"]["opportunity_positions"] == [1]
    assert data["off_literal"]["opportunities"] == 0
    assert data["control"]["slots"] == 2
    assert data["split/holdout/f02"] == data["request"]


def test_never_replay_excluded_or_missing_positions(monkeypatch):
    def forbidden(*args):
        pytest.fail("ineligible replay")

    monkeypatch.setattr(lab.gate, "describe", forbidden)
    cases = []
    for fields in (
        dict(guard=1),
        dict(dropped=1, detected=1),
        dict(detected=1),
        dict(no_speech=1, detected=1),
        dict(guard=2, incomplete=1, detected=1),
    ):
        slot, e, a = _case(_ticks())
        cases.append((slot, dict(e, **fields), a))
    crossed = _ticks()
    crossed[20] = tick(primary=0.4)
    cases.append(_case(crossed))
    cases.append(_case([tick(bank=below(0.55))]))
    result = _report(*cases)["all"]
    assert result["eligible"] == result["opportunities"] == 0
    assert result["crossing"] == dict(both=1, neither=1, secondary_only=5)
    assert result["secondary_only"] == {
        "detected": 1,
        "guard": 1,
        "dropped": 1,
        "guard+incomplete": 1,
        "no_speech": 1,
    }
    assert result["disposition"].total() == 7


@pytest.mark.parametrize(
    "change",
    [
        "rms",
        "vad",
        "nonfinite",
        "negative",
        "type",
        "short",
        "wide",
        "pcm",
        "signed_zero",
        "fraction",
        "sha",
        "id",
        "frames",
        "trace",
    ],
)
def test_check_every_frame_even_without_a_candidate(change):
    (case, pcm, marks), e, a = _case([tick(), tick()])
    pair = a["activity"][-1]
    if change == "rms":
        pair[1] = below(pair[1])
    elif change == "vad":
        pair[0] = 0.35
    elif change == "nonfinite":
        pair[0] = float("nan")
    elif change == "negative":
        pair[0] = -0.1
    elif change == "type":
        pair[0] = False
    elif change == "short":
        a["activity"].pop()
    elif change == "wide":
        pair.append(0.0)
    elif change == "pcm":
        pcm[-1] *= -1
    elif change == "signed_zero":
        pcm[0] = -0.0
    elif change == "fraction":
        pcm[0] = 0.5 / 32768
    elif change == "sha":
        a["sha256"] = "a" * 64
    elif change == "id":
        a["id"] += "-x"
    elif change == "frames":
        e["frames"] -= 1
    elif change == "trace":
        e["trace"].pop()
    with pytest.raises(Invalid):
        lab._inspect((case, pcm, marks), e, a)


def _activity(pcm, key, wav):
    levels = [
        f32(sqrt(sum(float(x) ** 2 for x in frame) / F)) for frame in pcm.reshape(-1, F)
    ]
    return dict(id=key, sha256=wav, activity=[[0.0, rms] for rms in levels])


def _write(root, name, data):
    lab.store.publish(root / name, data)
    return sha(data)


def _activity_files(root, suite, streams):
    folder, names = lab.SUITES[suite]
    path = root / folder
    path.mkdir(mode=0o700)
    _write(path, "build", lab.BUILD)
    pins = []
    for stem, rows in zip(names, streams, strict=True):
        _write(path, stem + ".time", b"auxiliary")
        _write(path, stem + ".sha256", b"ignore this absolute path")
        pins.append(_write(path, stem + ".jsonl", b"".join(encode(r) for r in rows)))
    return pins


def _install_prefix(root, suite, streams):
    folder = root / lab.prefix.FOLDERS[suite]
    folder.mkdir(mode=0o700)
    _write(folder, "builds", lab.prefix.BUILDS)
    pins = []
    for name in lab.prefix._paths(suite):
        rows = streams[name.split("-")[1].split(".")[0]]
        pins.append(_write(folder, name, b"".join(map(encode, rows))))
    return lab.prefix.evaluate(root, suite, pins)


def _ba1(root, monkeypatch):
    root.chmod(0o700)
    cases, events, activities = {}, {}, []
    for j, split in enumerate(lab.prefix.SPLITS):
        folder = root / split
        folder.mkdir(mode=0o700)
        rows, readings = [], []
        for i, case in enumerate(_manifest(split)):
            key = case["id"]
            units = np.full(F, j * 500 + i, dtype="<i2")
            wav = to_wave(units.tobytes())
            case.update(
                lab.prefix.inputs.fj._annotation(case),
                samples=F,
                sha256=sha(wav),
                onset=0,
                end=F,
            )
            _write(folder, key + ".wav", wav)
            cases[key] = case
            rows.append(idle(case))
            readings.append(_activity(lab.bank._decode(units.tobytes()), key, sha(wav)))
        events[split] = rows
        activities.append(readings)
    monkeypatch.setattr(lab.prefix.inputs, "bank", lambda _: cases)
    return _install_prefix(root, "ba1", events), _activity_files(
        root, "ba1", activities
    )


def test_ba1_cli_reconstruction_and_closed_pin_order(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    seal, pins = _ba1(root, monkeypatch)
    args = [str(root), "ba1", "--seal", seal, "--activity", *pins]
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    out = root / "ft97-ba1" / "summary.json"
    body = out.read_bytes()
    assert pin == sha(body) and b"tune-0" not in body and b"absolute path" not in body
    assert lab.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    slots, events, activities, summary = lab.verified(root, "ba1", seal, pins, pin)
    assert len(slots) == len(events) == len(activities) == 1204
    assert all(not x.flags.writeable for _, x, _ in slots)
    assert [e["id"] for e in events] == [a["id"] for a in activities]
    assert [
        summary["groups"][key]["slots"] for key in ("reference", "variant", "control")
    ] == [80, 142, 982]
    assert not summary["production_authorized_by_report"]
    assert lab.main(args) == 2
    assert lab.main([*args[:-3], *pins[::-1]]) == 2
    assert lab.main([*args[:-1]]) == 2
    assert str(root) not in capsys.readouterr().err
    assert out.read_bytes() == body


def _vd54(root, monkeypatch):
    root.chmod(0o700)
    for name in (
        "vd54-native-forward",
        "vd54-native-reverse",
        "vd54-bank",
        "vd54-adapter",
    ):
        (root / name).mkdir(mode=0o700)
    for order in ("forward", "reverse"):
        (root / "vd54-adapter" / order).mkdir(mode=0o700)
    _write(root / "vd54-adapter", "index.json", b"synthetic")
    cases = matrix.cases()
    grid, records, activities, manifest = [], [], [], []
    for i in range(480):
        pos = i % 240
        case, profile = cases[pos // 2], ("near", "far")[pos % 2]
        order = ("forward", "reverse")[i // 240]
        key = lab.adapter.label(i)
        if pos in (90, 91, 144, 145):
            pcm = None
            marks = dict(
                profile=profile,
                status="truncated",
                native_status="truncated",
                samples=None,
                sha256=None,
                pcm_sha256=None,
                wav=None,
            )
        else:
            if pos == 0:
                (_, pcm, _), e, a = _case(_ticks())
                e["id"] = a["id"] = key
            else:
                pcm = np.full(37 * F, (pos + 100) / 32768, dtype="<f4")
                digest = sha(to_wave((pcm * 32768).astype("<i2").tobytes()))
                e = idle(dict(samples=pcm.size, id=key, sha256=digest))
                a = dict(id=key, sha256=digest, activity=[[0.0, float(pcm[0])]] * 37)
            onset = 30 * F + (case["seed"] % 4) * 320
            marks = dict(
                profile=profile,
                status="ok",
                native_status="ok",
                samples=pcm.size,
                sha256=e["sha256"],
                pcm_sha256=sha((pcm * 32768).astype("<i2")),
                onset=onset,
                end=onset + 6 * F,
                raw_samples=6 * 1920,
                clipped=0,
                active_onset=31 * F,
                active_end=35 * F,
                wav=f"{order}-{case['id']}-{profile}.wav",
            )
            records.append(e)
            activities.append(a)
            manifest.append(
                encode(
                    dict(
                        schema="nexa-synthetic-v1",
                        id=key,
                        split="blind",
                        samples=pcm.size,
                        sha256=e["sha256"],
                    )
                )
            )
        grid.append((case, order, profile, pcm, marks))
    monkeypatch.setattr(lab.prefix.house, "_MANIFEST", sha(b"".join(manifest)))
    monkeypatch.setattr(lab.adapter, "load", lambda *args: grid)
    seal = _install_prefix(root, "vd54", dict(forward=records, reverse=records[::-1]))
    return seal, _activity_files(root, "vd54", (activities, activities[::-1]))


def test_vd54_both_schedules_and_generations_leave_first_alias_and_holes(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    seal, pins = _vd54(root, monkeypatch)
    slots, events, activities, data = lab.verified(root, "vd54", seal, pins)
    assert len(slots) == len(events) == len(activities) == 240
    assert [i for i, a in enumerate(activities) if a is None] == [90, 91, 144, 145]
    assert data["groups"]["all"]["readable"] == 236
    assert data["groups"]["all"]["opportunity_positions"] == [0]
    assert data["eligible_positions"] == [
        dict(
            position=0,
            candidates=[dict(at_cross="ok", outcome="short_lead", opportunity=True)],
        )
    ]
    assert data["groups"]["profile/near/all"]["slots"] == 120
    for i, ((_, pcm, m), e, a) in enumerate(
        zip(slots, events, activities, strict=True)
    ):
        if pcm is None:
            assert a is e is None
        else:
            assert a["id"] == e["id"] == lab.adapter.label(i)
            assert a["sha256"] == e["sha256"] == m["sha256"]
            assert not pcm.flags.writeable


@pytest.mark.parametrize(
    "change",
    [
        "forward",
        "reverse",
        "twin",
        "order",
        "id",
        "sha",
        "extra",
        "count",
        "lf",
        "duplicate",
    ],
)
def test_activity_alias_and_paired_bytes_cannot_be_resealed(tmp_path, change):
    root = tmp_path.resolve()
    slot, _, a = _case(_ticks())
    slots = [slot] + [(slot[0], None, None)] * 239
    k = lab.adapter.label
    rows = [dict(deepcopy(a), id=k(i)) for i in (0, 240)]
    forward, reverse = deepcopy(rows), deepcopy(rows[::-1])
    if change == "forward":
        forward[0]["activity"][0][0] = 0.5
    elif change == "reverse":
        reverse[1]["activity"][0][0] = 0.5
    elif change == "twin":
        reverse[0]["activity"][0][0] = forward[1]["activity"][0][0] = 0.5
    elif change == "order":
        reverse.reverse()
    elif change == "id":
        reverse[0]["id"] = k(1)
    elif change == "sha":
        reverse[1]["sha256"] = "0" * 64
    elif change == "extra":
        forward[0]["extra"] = 1
    elif change == "count":
        forward.pop()
    pins = _activity_files(root, "vd54", (forward, reverse))
    files = dict(
        zip(
            ("vd54-adapter-forward.jsonl", "vd54-adapter-reverse.jsonl"),
            pins,
            strict=True,
        )
    )
    if change in ("lf", "duplicate"):
        key = next(iter(files))
        path = root / "rc97a1" / key
        raw = path.read_bytes()
        raw = (
            raw[:-1]
            if change == "lf"
            else raw.replace(b'{"activity"', b'{"id":"wrong","activity"', 1)
        )
        path.write_bytes(raw)
        files[key] = sha(raw)
    with pytest.raises(Invalid):
        lab._activities(root, "vd54", slots, files)


def _vd86(root):
    pins = _install(root)
    seal = lab.fresh.evaluate(root, pins)
    activities = []
    for i, (_, m, x) in enumerate(lab.fresh.audio.load(root, *pins[:3])):
        if x is not None:
            activities.append(_activity(x, lab.fresh.audio.label(i), m["sha256"]))
    return seal, _activity_files(root, "vd86", (activities, activities[::-1]))


def test_vd86_full_sparse_replay_and_resealed_summary_rejection(tmp_path):
    root = tmp_path.resolve()
    seal, pins = _vd86(root)
    pin = lab.evaluate(root, "vd86", seal, pins)
    slots, events, activity, report = lab.verified(root, "vd86", seal, pins, pin)
    assert len(slots) == 1536 and report["groups"]["all"]["readable"] == 7
    assert sum(e is not None for e in events) == 7
    assert [i for i, x in enumerate(activity) if x is None] == [
        i for i, s in enumerate(slots) if s[1] is None
    ]
    assert all(
        report["groups"][f"profile/{p}/all"]["slots"] == 384
        for p in ("near", "far", "music", "overlap")
    )
    dst = root / "ft97-vd86" / "summary.json"
    data = encode(dict(report, production_authorized_by_report=True))
    dst.write_bytes(data)
    with pytest.raises(Invalid):
        lab.evaluate(root, "vd86", seal, pins, sha(data))
    assert dst.read_bytes() == data
    path = root / lab.fresh.OUT / "summary.json"
    forged = encode(dict(json.loads(path.read_bytes()), synthetic_only=False))
    path.write_bytes(forged)
    with pytest.raises(Invalid, match="ft97_rebuild"):
        lab.verified(root, "vd86", sha(forged), pins)


@pytest.mark.parametrize(
    "change", ["build", "pin", "private", "extra", "source", "late"]
)
def test_activity_integrity_and_input_immutability(tmp_path, monkeypatch, change):
    root = tmp_path.resolve()
    seal, pins = _vd86(root)
    path = root / "rc97v1" / "vd86-adapter-forward.jsonl"
    if change == "build":
        (path.parent / "build").write_bytes(lab.BUILD + b"\n")
    elif change == "private":
        path.chmod(0o644)
    elif change == "pin":
        pins[0] = "0" * 64
    elif change == "extra":
        _write(path.parent, "other.jsonl", b"unknown")
    elif change == "source":
        (root / lab.fresh.FOLDER / "forward.jsonl").write_bytes(b"changed")
    elif change == "late":
        old = lab._report

        def report(*args):
            data = old(*args)
            _write(root, "temporary", path.read_bytes())
            (root / "temporary").replace(path)
            return data

        monkeypatch.setattr(lab, "_report", report)
    with pytest.raises(Invalid):
        lab.evaluate(root, "vd86", seal, pins)
    assert not (root / "ft97-vd86").exists()


def test_first_permitted_crossing_and_complete_fire_are_inclusive():
    ticks = _ticks(n=34)
    edge = _report(_case(ticks[6:]))["all"]
    short = _report(_case(ticks[7:]))["all"]
    eof = _report(_case(ticks[6:-1]))["all"]
    assert edge["at_cross"] == {"ok": 1} and edge["opportunities"] == 1
    assert short["at_cross"] == {"short_history": 1} and not short["opportunities"]
    assert eof["outcome"] == {"unfinished": 1} and not eof["opportunities"]


def test_full_scale_signed_and_single_unit_pcm_preserve_exact_energy():
    units = np.zeros(2 * F, dtype="<i2")
    units[:3] = [-32768, 32767, -1]
    pcm = lab.bank._decode(units.tobytes())
    key = "synthetic"
    wav = sha(to_wave(units.tobytes()))
    a = _activity(pcm, key, wav)
    markers = dict(samples=pcm.size, sha256=wav)
    e = idle(dict(markers, id=key))
    assert lab._levels(pcm, markers, e, a).tolist() == [32768**2 + 32767**2 + 1, 0]
    a["activity"][-1][1] = -0.0
    with pytest.raises(Invalid):
        lab._levels(pcm, markers, e, a)
