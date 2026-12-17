"""WN2. Synthetic ticks, sealed WN1 doubles and causal classifier doubles."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_wake_sequence_ceiling as prior
import wake_sequence_ceiling as wn1
import wake_sequence_report as report

ON = (0.95, 0.0, 0.05)
OFF = (0.0, 0.95, 0.05)
ABSTAIN = (0.0, 0.0, 0.0)
lab = prior.lab


def _unexpected(_):
    pytest.fail("unexpected classification")


def _wav(frames):
    samples = np.repeat(np.arange(frames, dtype="<i2"), report.FRAME)
    samples[0] = -32768
    samples[46 * report.FRAME - 1] = 32767
    return wn1.ai.bank.io.to_wave(samples.tobytes())


@pytest.fixture
def prefix(tmp_path):
    folder = tmp_path.resolve() / wn1.ai.BANK
    folder.mkdir(mode=0o700)
    raw = _wav(74)
    key = "blind-40-000-0"
    prior.ba15.write(folder / (key + ".wav"), raw)
    return folder.parent, dict(id=key, samples=74 * report.FRAME, sha256=sha(raw))


def _row(cross=None, item=0, history="undetected"):
    ticks = prior._wave()
    if cross is not None:
        ticks[cross] = replace(ticks[cross], bank=prior.f32(0.55))
    return wn1.evaluate(ticks) | dict(
        item=item,
        category=wn1.CATEGORIES[item // 12],
        history=history,
        voice=0,
        profile="near",
    )


@pytest.mark.parametrize(
    "cross,emitted,opportunity",
    [
        (44, False, False),
        (45, False, False),
        (46, True, False),
        (47, True, False),
        (48, True, False),
        (49, True, True),
        (None, True, True),
    ],
)
def test_diagnose_even_if_ordinary_closed_and_never_read_beyond_pulse(
    prefix, cross, emitted, opportunity
):
    calls = []

    def classify(pcm):
        assert pcm.flags.owndata and pcm.base is None and pcm.flags.c_contiguous
        assert pcm.dtype == np.dtype("<f4") and pcm.shape == (46 * report.FRAME,)
        assert pcm[0] == -1 and pcm[-1] == 32767 / 32768
        assert pcm[-2] == 45 / 32768
        calls.append(True)
        return OFF

    row = report._decision(*prefix, _row(cross), classify)
    assert calls == [True] and row["model"] == "off"
    assert (row["emit"], row["opportunity"]) == (emitted, opportunity)
    assert report._summarize([row])["discard"] == (cross is not None)


def test_missing_or_short_pulse_never_reads_or_predicts_even_if_ordinary():
    ticks = [prior.tick(primary=0.4)] * 45
    rows = []
    for wave in (ticks, prior._wave()[:45], ticks[:30] + prior._wave()[30:45]):
        row = _row() | wn1.evaluate(wave)
        rows.append(report._decision(None, None, row, _unexpected))
    counts = report._group(rows)
    assert counts["no_vad"] == 1 and counts["short_pulse"] == 2
    assert counts["classified"] == counts["model"]["total"] == 0


def test_pulse_at_eof_and_failed_onset_still_expose_controls(prefix):
    root, case = prefix
    ticks = prior._wave()
    truncated = _wav(46)
    prior.ba15.write(root / wn1.ai.BANK / "partial.wav", truncated)
    partial = dict(id="partial", samples=46 * report.FRAME, sha256=sha(truncated))
    control = _row(item=24)
    late = report._decision(
        root, partial, control | wn1.evaluate(ticks[:46]), lambda _: OFF
    )
    ticks[43:48] = [prior.tick()] * 5
    veto = report._decision(root, case, control | wn1.evaluate(ticks), lambda _: ON)
    ok = report._decision(*prefix, _row(), lambda _: OFF)
    result = report._summarize([ok, late, veto])
    assert result["blockers"] == ["controls"] and result["discard"]
    counts = result["categories"]["cancelled"]
    assert counts["pulse_outcomes"] == {"short_wait": 1, "onset_veto": 1}
    assert counts["pulse"]["total"] == 2 and counts["opportunity"]["total"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        [1.0, 0.0, 0.0],
        (),
        (0.0,) * 4,
        (True, 0.0, 0.0),
        (1, 0, 0),
        (0.9, 0.1, 0.01),
        (-0.01, 0.0, 0.0),
        (0.0, 1.1, 0.0),
        (np.nan, 0.0, 0.0),
        (0.0, 0.0, np.inf),
    ],
)
def test_invalid_probability_contract(prefix, bad):
    with pytest.raises(Invalid, match="wn2_masses"):
        report._decision(*prefix, _row(), lambda _: bad)


def test_discrete_and_mass_stability_are_independent_and_ordered(prefix):
    def decide(value):
        return report._decision(*prefix, _row(), lambda _: value)

    accepted = decide(OFF)
    stronger = decide((0.0, 1.0, 0.0))
    below = decide((0.0, np.nextafter(0.95, 0.0), 0.0))
    assert below["model"] is None and not below["emit"]
    a = report._summarize([accepted, below])
    b = report._summarize([stronger, below])
    c = report._summarize([below, accepted])
    assert a["decisions_sha256"] == b["decisions_sha256"] != c["decisions_sha256"]
    assert len({r["masses_sha256"] for r in (a, b, c)}) == 3
    assert not a["discard"] and a["all"]["below_threshold"] == 1


@pytest.mark.parametrize(
    "item,answer,blocker",
    [
        (4, OFF, "wrong_direction"),
        (6, ON, "wrong_direction"),
        (8, OFF, "other_intent"),
        (12, ON, "controls"),
        (24, ON, "controls"),
        (36, ON, "controls"),
        (48, OFF, "controls"),
        (60, OFF, "controls"),
    ],
)
def test_single_emittable_error_blocks_even_with_ordinary_publication(
    prefix, item, answer, blocker
):
    correct = report._decision(*prefix, _row(), lambda _: OFF)
    for cross in (45, 46, 49):
        candidate = report._decision(
            *prefix, _row(cross, item, "published"), lambda _: answer
        )
        result = report._summarize([correct, candidate])
        assert result["all"]["model"][blocker] == 1
        assert result["blockers"] == ([] if cross == 45 else [blocker])
        if blocker == "controls":
            counts = result["categories"][candidate["category"]]["pulse"]
            assert counts["control_published"] == int(cross != 45)
            assert counts["control_new"] == 0


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    """Real WN1 serialization and inventory, two synthetic buffers for all WAVs."""
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / wn1.ai.BANK
    folder.mkdir(mode=0o700)
    rows = prior._matrix()
    blobs = {n: _wav(n) for n in (124, 125)}
    pins = {n: sha(raw) for n, raw in blobs.items()}
    cases = [
        label | dict(samples=r["frames"] * report.FRAME, sha256=pins[r["frames"]])
        for label, r in zip(wn1.ai.bank.grid(), rows, strict=True)
    ]
    manifest = b"".join(map(encode, cases))
    prior.ba15.write(folder / "manifest.jsonl", manifest)
    inputs = dict(
        manifest=sha(manifest), cache="a" * 64, native="b" * 64, replay="c" * 64
    )
    monkeypatch.setattr(wn1, "_measure", lambda _: (rows, inputs))
    monkeypatch.setattr(wn1.exp, "source", lambda: dict(git=report.WN1_GIT))
    digest = wn1.run(root, root / report.WN1_FILE)
    monkeypatch.setattr(report, "WN1_PIN", digest)
    real = wn1.ai.cache.read
    reads = []

    def read(path, name, pin):
        if name == "manifest.jsonl":
            return real(path, name, pin)
        case = cases[len(reads) % len(cases)]
        assert path == folder and name == case["id"] + ".wav"
        assert pin == case["sha256"]
        reads.append(name)
        return blobs[case["samples"] // report.FRAME]

    monkeypatch.setattr(wn1.ai.cache, "read", read)
    return SimpleNamespace(root=root, rows=rows, inputs=inputs, reads=reads)


def test_full_population_unchanged_and_only_literal_cells_are_individual(sealed):
    def score():
        predictions = iter([OFF, *([ABSTAIN] * 47), ON, *([ABSTAIN] * 1103)])
        return report.run(sealed.root, lambda _: next(predictions))

    result = score()
    assert len(sealed.reads) == 1152
    assert encode(result) == encode(score())
    assert result["wn1_decisions_sha256"] == sha(encode(sealed.rows))
    assert result["all"]["classified"] == result["all"]["waves"] == 1152
    assert [g["waves"] for g in result["directions"].values()] == [48, 80, 64]
    assert [g["waves"] for g in result["categories"].values()] == [192] * 6
    assert result["named_controls"]["waves"] == 384
    assert result["unnamed_controls"]["waves"] == 576
    assert result["missing_requests"]["waves"] == 102
    assert result["literal"]["waves"] == len(result["literal_grid"]) == 16
    assert result["missing_literal"]["waves"] == 7
    assert result["missing_literal"]["opportunity"]["correct_clear"] == 1
    assert result["categories"]["negated"]["pulse"]["control_new"] == 1
    assert result["discard"] and not result["production_authorized_by_report"]
    assert result["literal_grid"][0]["masses"] == list(OFF)
    raw = encode(result)
    assert json.loads(raw) == result
    assert raw.count(b'"masses":') == 16
    assert all(
        v not in raw for v in (b"blind-", b"Nexa", b".wav", str(sealed.root).encode())
    )


@pytest.mark.parametrize("change", ["seal", "producer", "inventory", "trace", "labels"])
def test_no_inference_if_the_authenticated_wn1_changes(sealed, monkeypatch, change):
    if change == "seal":
        monkeypatch.setattr(report, "WN1_PIN", "0" * 64)
    elif change == "producer":
        monkeypatch.setattr(report, "WN1_GIT", "0" * 40)
    elif change == "inventory":
        sealed.inputs["cache"] = "e" * 64
    elif change == "trace":
        sealed.rows[-1]["first_vad"] += 1
    else:
        sealed.rows[-1]["profile"] = "near"
    with pytest.raises(
        Invalid, match="ac7_seal" if change == "seal" else "wn2_ceiling"
    ):
        report.run(sealed.root, _unexpected)
    assert not sealed.reads


def test_swapped_wav_after_inventory_is_rejected_before_classification(prefix):
    root, case = prefix
    with pytest.raises(Invalid, match="file_identity"):
        report._decision(root, case | {"sha256": "0" * 64}, _row(), _unexpected)


def test_pinned_report_still_requires_ba15_reverse_replay(lab, monkeypatch):
    root = prior._seal(lab, monkeypatch)
    root.chmod(0o700)
    assert len(wn1._measure(root)[0]) == 2
    sentinel = encode({})
    prior.ba15.write(root / report.WN1_FILE, sentinel)
    monkeypatch.setattr(report, "WN1_PIN", sha(sentinel))
    replay = root / wn1.ai.REPLAY / "reverse-ba15-bank-a-current.jsonl"
    replay.write_bytes(replay.read_bytes() + b" ")
    with pytest.raises(Invalid, match="file_identity"):
        report.run(root, _unexpected)


def test_wn1_and_manifest_must_match_in_order_even_if_resealed(sealed, monkeypatch):
    sealed.rows[-2], sealed.rows[-1] = sealed.rows[-1], sealed.rows[-2]
    monkeypatch.setattr(report, "WN1_FILE", "wn1-reordered.json")
    digest = wn1.run(sealed.root, sealed.root / report.WN1_FILE)
    monkeypatch.setattr(report, "WN1_PIN", digest)
    with pytest.raises(Invalid, match="wn2_inventory"):
        report.run(sealed.root, _unexpected)
    assert not sealed.reads


def test_correct_other_light_does_not_count_as_an_absent_literal(prefix):
    rows = [
        report._decision(*prefix, _row(item=i), lambda _: ON if i in (4, 5, 7) else OFF)
        for i in range(1, 8)
    ]
    result = report._summarize(rows)
    assert result["all"]["opportunity"]["correct_clear"] == 7
    assert result["blockers"] == ["no_clear_missing_literal"]
