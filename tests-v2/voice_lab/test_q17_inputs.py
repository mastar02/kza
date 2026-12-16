"""Q17. Generated noise, artificial detections and frozen mock reads only."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import q17_inputs as q
import test_bridge_reserves_contract as toy
from experiment import Invalid
from fresh_bank import publish
from hybrid_run import encode, sha
from test_pair_safety import turbo
from test_speaker_reads import must_not_run
from test_speaker_score import bank

FIRST = "  synthetic first!  "
SECOND = "synthetic reread"


def _pair(*_):
    value = toy._pair()
    value["reads"][0]["text"] = FIRST
    value["reads"][1]["text"] = SECOND
    return value


def _fixture(root, patch, suite, writer, reader, native):
    """Use all real readers and validation. Only fixture seals are artificial."""
    staging = root / suite
    staging.mkdir()
    spec, name = q.aux_tempo.FIXTURES[suite]
    with patch.context() as build:
        sample = toy._capture(staging, build, writer, reader, full=True)
        cases = {r["id"]: r for r in sample.rows}
        _, meta = reader._capture(staging, sample.binding)
        streams = {
            a: list(
                map(
                    json.loads,
                    (sample.folder / f"{a}-{native}.jsonl").read_bytes().splitlines(),
                )
            )
            for a in q.ARMS
        }
        columns, counts = q.endpoint_reads.compare(
            cases, streams, sample.bank, infer=_pair
        )
        assert not sample.calls
        fields = (
            ("MANIFEST", "INPUTS", "PINS") if suite == "lq1" else ("MANIFEST", "INPUTS")
        )
        pins = {k: getattr(reader, k) for k in fields}
        sample.bank.rename(root / name)
        sample.folder.rename(root / sample.binding[0])

    for k, v in pins.items():
        patch.setattr(reader, k, v)
    folder = root / spec.reader
    folder.mkdir(mode=0o700)
    for arm, body in columns.items():
        publish(folder / (arm + ".jsonl"), body)
    record = encode(
        dict(
            schema=f"nexa-{suite}-reads-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=dict(git=spec.producer),
            manifest=reader.MANIFEST,
            capture=meta,
            files={arm: sha(body) for arm, body in columns.items()},
            **counts,
        )
    )
    publish(folder / q.historical.ks.REPORT, record)
    fixture = replace(
        spec, capture=sample.binding, seal=sha(record), manifest=reader.MANIFEST
    )
    patch.setitem(q.aux_tempo.FIXTURES, suite, (fixture, name))
    return cases, streams


def test_full_504_wave_chain_and_every_raw_interval(tmp_path, monkeypatch):
    with TemporaryDirectory(dir=tmp_path) as tmp:
        root = Path(tmp).resolve()
        sources = {
            suite: _fixture(root, monkeypatch, suite, writer, reader, native)
            for suite, writer, reader, native in toy.SUITES
        }
        assert q.PIN != q._contract()
        monkeypatch.setattr(q, "PIN", q._contract())
        monkeypatch.setattr(q.historical.ks, "_decode", must_not_run)
        result = q.load(root)
        assert type(result.rows) is type(result.pcm) is type(result.keys) is tuple
        assert len(result.rows) == result.meta["rows"] == 504
        assert result.meta["requests"] == result.meta["controls"] == 252
        assert result.meta["publications"] == 10 and result.meta["reused"] == 4
        assert result.meta["signals"] == len(result.pcm) == len(result.keys) == 510
        assert result.meta["samples"] == sum(p.size for p in result.pcm)
        assert result.meta["pcm_sha256"] == sha(encode(result.keys))
        assert result.meta["rows_sha256"] == sha(encode(result.rows))
        assert result.meta["contract_sha256"] == q.PIN
        metadata = encode(result.meta)
        for sentinel in (FIRST, SECOND, "blind-", "synthetic verifier", tmp):
            assert sentinel.encode() not in metadata
        next_index = 0
        rows = iter(result.rows)
        spans = []
        for suite, (cases, streams) in sources.items():
            counts = result.meta["banks"][suite]
            assert counts["rows"] == len(cases) == (216 if suite == "ks2" else 288)
            assert counts["arms"]["cur"]["multiple"] == 1
            assert counts["arms"]["h90"]["publications"] == 2
            assert counts["arms"]["cur"]["empty"] == len(cases) - 2
            name = q.aux_tempo.FIXTURES[suite][1]
            for raw, cur, h90 in zip(
                cases.values(), streams["cur"], streams["h90"], strict=True
            ):
                row = next(rows)
                assert row.keys() == {
                    "suite",
                    "id",
                    "request",
                    "expected",
                    "text",
                    "pair",
                    "profile",
                    "voice_index",
                    "whole",
                    "cur",
                    "h90",
                }
                assert row["suite"] == suite and row["whole"] == next_index
                assert all(row[k] == raw[k] for k in q.FIELDS)
                wav = (root / name / (raw["id"] + ".wav")).read_bytes()
                signal = np.frombuffer(wav[44:], "<i2").astype("<f4") / np.float32(
                    32768
                )
                assert signal.size == raw["samples"]
                intervals = {(0, len(signal)): next_index}
                spans.append((0, len(signal), next_index))
                next_index += 1
                for arm, event in (("cur", cur), ("h90", h90)):
                    for entry, clip in zip(row[arm], event["clips"], strict=True):
                        start, end = key = (clip["start"], clip["end"])
                        if key not in intervals:
                            intervals[key] = next_index
                            next_index += 1
                        spans.append((start, end, intervals[key]))
                        assert entry == dict(
                            index=intervals[key],
                            kind=clip["kind"],
                            complete=start <= raw["onset"] and end >= raw["end"],
                            turbo=FIRST,
                            shadow=clip["shadow"],
                        )
                for (a, b), index in intervals.items():
                    pcm = result.pcm[index]
                    assert pcm.dtype.str == "<f4" and pcm.shape == (b - a,)
                    assert pcm.flags.c_contiguous and not pcm.flags.writeable
                    expected = signal[a:b].tobytes()
                    assert pcm.tobytes() == expected == pcm.base
                    assert result.keys[index] == sha(expected)
        assert next(rows, None) is None and next_index == 510
        assert result.meta["schedule_sha256"] == sha(encode(spans))
        with pytest.raises(ValueError):
            result.pcm[0].setflags(write=True)
        # A control with no publication has no ASR rows. Its WAV still matters.
        control = next(
            r for r in result.rows if not r["request"] and not r["cur"] and not r["h90"]
        )
        path = root / "ks1-bank-a" / (control["id"] + ".wav")
        body = bytearray(path.read_bytes())
        body[-1] ^= 1
        path.write_bytes(body)
        with pytest.raises(Invalid):
            q.load(root)


def _coordinates(key="a"):
    """Equal bytes at different coordinates. Include a delivered whole wave."""
    f = 1280
    n = 8 * f
    case = dict(
        schema="nexa-synthetic-v1",
        id=key,
        sha256="1" * 64,
        request=False,
        expected="none",
        text="synthetic control",
        pair=1,
        profile="pause",
        voice_index=0,
        samples=n,
        onset=f,
        first_end=f + 100,
        second_start=3 * f,
        end=4 * f,
    )
    events, slots = [], {}
    for arm, ranges in (
        ("cur", [(0, n), (f, 4 * f), (2 * f, 5 * f)]),
        ("h90", [(2 * f, 5 * f), (0, n), (f, 4 * f), (f, 4 * f - 1), (f, 4 * f)]),
    ):
        clips = []
        entries = slots[arm] = {}
        for i, (start, end) in enumerate(ranges):
            clip = dict(
                start=start,
                end=end,
                kind=5 if arm == "h90" else 1,
                score=0.9,
                solo=False,
                rms=0.01,
                shadow="  " if arm == "h90" else "",
                shadow_ms=3,
                leading_speech_cut=True,
                command_tail="quiet",
            )
            clips.append(clip)
            item = entries[key, i] = turbo(case, clip, i)
            item["reads"][0]["text"] = ""
            item["reads"][1]["text"] = SECOND
        events.append(dict(id=key, sha256=case["sha256"], frames=8, clips=clips))
    return case, events, slots, np.zeros(n, dtype="<f4")


def test_reuse_only_within_one_wave_and_only_for_same_bounds():
    signals, schedule = [], []
    for key, offset in (("a", 0), ("b", 4)):
        row = q._row("lq1", *_coordinates(key), signals, schedule)
        assert row["whole"] == offset and row["request"] is False
        assert [d["index"] - offset for d in row["cur"]] == [0, 1, 2]
        assert [d["index"] - offset for d in row["h90"]] == [2, 0, 1, 3, 1]
        assert [d["complete"] for d in row["h90"]] == [False, True, True, False, True]
        assert all(d["turbo"] == "" and d["shadow"] == "  " for d in row["h90"])
    assert len(signals) == 8 and len(schedule) == 18
    assert sha(signals[1]) == sha(signals[2]) == sha(signals[5])
    assert not np.shares_memory(signals[1], signals[2])
    assert not np.shares_memory(signals[1], signals[5])


@pytest.mark.parametrize(
    "fault",
    [
        "wave",
        "dtype",
        "id",
        "hash",
        "frames",
        "zero",
        "negative",
        "long",
        "index",
        "kind",
        "shadow",
        "reading",
    ],
)
def test_bad_intervals_or_mixed_reader_never_return_a_row(fault):
    case, events, slots, wave = _coordinates()
    event = events[0]
    clip = event["clips"][0]
    obs = slots["cur"]["a", 0]
    if fault == "wave":
        wave = wave[:-1]
    elif fault == "dtype":
        wave = wave.astype(np.float64)
    elif fault == "id":
        event["id"] = "b"
    elif fault == "hash":
        event["sha256"] = "2" * 64
    elif fault == "frames":
        event["frames"] -= 1
    elif fault in ("zero", "negative", "long"):
        if fault == "zero":
            clip["end"] = 0
        elif fault == "negative":
            clip["start"] = -1
        else:
            clip["end"] += 1
        obs["samples"] = clip["end"] - clip["start"]
    elif fault == "index":
        obs["clip"] = False
    elif fault == "kind":
        clip["kind"] = obs["kind"] = True
    elif fault == "shadow":
        obs["shadow"] = "other"
    elif fault == "reading":
        obs["reads"][0]["text"] = None
    with pytest.raises(Invalid):
        q._row("lq1", case, events, slots, wave, [], [])


@pytest.mark.parametrize(
    "part", ["reader", "capture", "manifest", "adapter", "order", "root"]
)
def test_fixed_pins_before_reading_any_input(tmp_path, monkeypatch, part):
    assert q._contract() == q.PIN
    assert q.PIN == "5dc32dc12e6eb852912eb46e883ae220c94a00a6996d32ae0bcd737ffe0772bf"
    root = tmp_path.resolve()
    monkeypatch.setattr(q.tr, "_frozen", must_not_run)
    fixtures = q.aux_tempo.FIXTURES
    spec, name = fixtures["ks2"]
    if part == "adapter":
        monkeypatch.setattr(
            q.historical, "ADAPTERS", list(reversed(q.historical.ADAPTERS))
        )
    elif part == "order":
        monkeypatch.setattr(q.aux_tempo, "FIXTURES", dict(reversed(fixtures.items())))
    elif part == "root":
        link = root / "alias"
        link.symlink_to(root)
        root = link
    else:
        field = "seal" if part == "reader" else part
        value = (spec.capture[0], "0" * 64) if part == "capture" else "0" * 64
        monkeypatch.setitem(fixtures, "ks2", (replace(spec, **{field: value}), name))
    with pytest.raises(Invalid, match="q17_root" if part == "root" else "q17_pin"):
        q.load(root)


@pytest.mark.parametrize("fault", ["reorder", "missing", "label", "arms", "extra"])
def test_bad_grid_cannot_reach_pcm(tmp_path, monkeypatch, fault):
    cases, events, _, _ = bank()
    streams = {a: list(events.values()) for a in q.ARMS}
    columns = {a: b"" for a in q.ARMS}
    if fault == "reorder":
        cases = dict(reversed(cases.items()))
    elif fault == "missing":
        cases.popitem()
    elif fault == "label":
        cases[next(iter(cases))]["request"] = False
    elif fault == "arms":
        streams = dict(reversed(streams.items()))
    else:
        columns["cur"] = b"{}\n"
    monkeypatch.setattr(q.tr, "_frozen", lambda *_: (cases, streams, columns))
    monkeypatch.setattr(q, "read", must_not_run)
    with pytest.raises(Invalid):
        q.load(tmp_path.resolve())
