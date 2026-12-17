"""HF6-S synthetic test doubles. No model execution or external input."""

from collections import Counter

import numpy as np
import pytest

import peer_phase as study
import peer_phase_events as ev
import peer_voice as hf
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from test_peer_voice import bank as bank

F = hf.FRAME


def test_opportunities_at_full_blocks_after_warmup_and_single_terminal():
    for frames in range(752):
        want = [n for n in range(1, frames + 1) if n > 50 and n % 25 == 0]
        for closed in (True, False):
            plan = ev.schedule(frames, closed)
            assert [n for n, phase in plan if phase == "hf5"] == want
            assert [n for n, phase in plan if phase == "early"] == [
                n for n in (25, 50) if n <= frames
            ]
            terminal = closed and frames >= 25 and frames % 25 != 0
            assert [n for n, phase in plan if phase == "closing"] == (
                [frames] if terminal else []
            )
            assert len({n for n, _ in plan}) == len(plan)
    assert ev.schedule(24) == ()
    assert ev.schedule(25) == ((25, "early"),)
    assert ev.schedule(75) == ((25, "early"), (50, "early"), (75, "hf5"))
    assert len(ev.schedule(275)) == 11
    # Two contiguous spans separated by an absence cannot combine.
    assert all(kind != "hf5" for _, kind in ev.schedule(74, False) + ev.schedule(1))
    for value in (-1, 1.25, True):
        with pytest.raises(Invalid):
            ev.schedule(value)


def test_closing_after_valid_high_only_and_worker_risk():
    def run(n, closed=True):
        return ev.classify(n, (n - 1) * F, F, lambda _: ev.Check(True), closed=closed)

    for n in (76, 80, 81, 99, 166, 274):
        t = run(n)
        assert t["hf5_no_contact"] == t["closing_gain"] == t["gained"] == 1
        assert t["dense_first_ready_frame_sum"] == n + 1
        assert t["gain_at_risk"] == (n in (76, 80))
        assert not run(n, False)["gained"]
    assert not run(275)["gained"]


def test_censored_is_not_negative_and_earlier_pos_does_not_become_hit_by_background():
    t = ev.classify(75, 0, 5 * F, lambda _: ev.Check(True))
    assert t["hf5_any_hit"] == t["hf5_positive_outside"] == t["hf5_no_contact"] == 1
    assert t["early_gain"] == 1 and not t["hf5_hit"]
    t = ev.classify(100, 0, 100 * F, lambda _: ev.Check(None))
    assert t["hf5_incomplete"] == 1 and t["hf5_unavailable"] == 2
    assert t["dense_incomplete"] == 1 and t["dense_unavailable"] == 4
    assert not t["hf5_negative"] and not t["dense_hit"]
    t = ev.classify(74, 0, 20 * F, lambda _: ev.Check(False))
    assert t["hf5_no_opportunity"] == t["dense_negative"] == 1
    assert not t["hf5_negative"]
    t = ev.classify(275, 0, 275 * F, lambda _: ev.Check(True))
    assert t["advance_frames"] == 50 and t["earlier"] == 1
    assert t["dense_opportunities"] == 11 and t["hf5_opportunities"] == 9


def test_frame_phases_and_exact_half_open_edges():
    for n in (1, 25, 75, 99, 275):
        for length in (1, F - 1, F, F + 1, 30 * F, 41 * F + 257):
            rows = list(ev.placements(n, length))
            assert [a for a, _ in rows] == [
                f * F for f in range(-43, n + 2) if f * F < n * F and f * F + length > 0
            ]
            assert all(d["phase"] == a // F % 25 for a, d in rows)
            tallies = {
                k: ev.classify(75, a, length, lambda _: ev.Check(True))
                for k, a in ev.boundaries(length).items()
            }
            assert all(t["hf5_hit"] == (k == "one_scored") for k, t in tallies.items())
            assert all(
                t["hf5_tail_only"] == (k == "only_tail") for k, t in tallies.items()
            )
    assert {p["phase"] for _, p in ev.placements(75, 1)} == set(range(25))


def test_lookup_keeps_unchanged_samples_marks_padding_and_wraps_control():
    class Seen:
        def observe(self, i, delta, pcm, padded=False):
            return i, delta, pcm, padded

    src = np.arange(hf.N * 2, dtype=np.float32)
    lookup = study._voice(Seen(), 2, src, 4567, 0.2)
    for delta in (-80000, -4567, -4566, 0, 24567, 45678, 82999, 100000):
        i, d, x, pad = lookup(delta)
        absolute = delta + 4567
        idx = np.arange(absolute - hf.N, absolute)
        good = (idx >= 0) & (idx < len(src))
        expected = np.zeros(hf.N, dtype="<i2")
        expected[good] = np.rint(src[idx[good]].astype(float) * 0.2).astype("<i2")
        assert i == 2 and d == delta and pad == (not good.all())
        np.testing.assert_array_equal(x, expected)
    signal = np.arange(hf.N, dtype="<i2")
    control = study._control(Seen(), 0, signal)
    for n in (25, 75, 76, 87, 99):
        np.testing.assert_array_equal(control(n * F)[2], np.roll(signal, -(n * F)))


class Cold:
    count = 0

    def run(self, targets, inputs):
        q = self.count % 62
        self.count += 1
        assert np.all(inputs["state"] == q)
        return np.array([[0.5 if q < 6 else 0.0]], np.float32), inputs["state"] + 1


def test_one_cold_run_per_pcm_even_when_sources_or_slots_differ():
    session = Cold()
    pool = study.Pool(session=session)
    pcm = np.zeros(hf.N, dtype="<i2")
    for index in (0, 1):
        assert pool.observe(index, 0, pcm).bit
    pcm[-1] += 1
    assert pool.observe(1, 0, pcm).bit
    assert session.count == 124
    assert pool.receipt(3)["reused"] == 1
    with pytest.raises(Invalid, match="hf6_unused"):
        study.Pool(prior=bytes(pool.scores)).receipt(3)
    for bad in (b"", bytes(study.STRIDE - 1), np.full(25, np.nan, "<f4").tobytes()):
        with pytest.raises(Invalid):
            study.Pool(prior=bad).observe(1, 0, pcm)


def _extend(root, monkeypatch):
    folder = root / "tune"
    path = folder / "manifest.jsonl"
    original = path.read_bytes()
    labels = [original]
    for line in original.splitlines():
        row = parse(line)
        key = row["id"]
        if "-001-" not in key:
            continue
        for item in ("000", "056"):
            name = key.replace("-001-", "-" + item + "-")
            (folder / (name + ".wav")).write_bytes(
                (folder / (key + ".wav")).read_bytes()
            )
            labels.append(encode(dict(row, id=name)))
    data = b"".join(labels)
    path.write_bytes(data)
    monkeypatch.setitem(hf.ep.SPLITS, "tune", 36)
    monkeypatch.setitem(hf.ep.BANKS, "tune", sha(data))
    monkeypatch.setattr(hf, "TUNE", sha(data))
    monkeypatch.setattr(
        study, "SERIES", hf._seal(pin for pin, _, _ in hf.windows(root))
    )


def legacy_readers(monkeypatch):
    """Reconstruct the complete HF16 reference before varying one component."""
    base = study.exp.ROOT / "crates/nexa-audiod/src"
    old = {
        "paired/incomplete/coverage.rs": "de68cfbfa6580322739239452ddc405063ac0977718d8c20fc158fab90dc4b29",
        "paired/incomplete/coverage/floor.rs": "5fc67656b42c5c4c22f31ca08aa44a917a0496747107b46392eecf61b8531684",
        "paired/incomplete/coverage/peer.rs": "f8df96dac502b0ace04ad3c24e425890d6194286f7814a66bb781471bc9191e8",
        "signal_watchdog.rs": "3ba32f99bc888f4ccb08a9c31432700b0a6e424894f1b83775330d0fb60c3c5f",
        "channel_comparison.rs": study.MIXED_FILES["channel_comparison.rs"],
    }
    pins = {base / key: value for key, value in old.items()}
    digest = study.exp.digest
    monkeypatch.setattr(study.exp, "digest", lambda p: pins.get(p) or digest(p))


def test_source_rejects_unregistered_native_floor(monkeypatch):
    monkeypatch.setattr(hf, "_source", dict)
    digest = study.exp.digest

    def replaced(path):
        return "a" * 64 if path.name == "floor.rs" else digest(path)

    monkeypatch.setattr(study.exp, "digest", replaced)
    with pytest.raises(Invalid, match="hf6_hf5"):
        study._source()


@pytest.mark.parametrize(
    "floor",
    [
        "a7acba444a7ce6dcd2eadf4cbdb70957a8598e9c980fe28460d17c5286583714",
        "633627e9e33cf7ea70206bc2e5d566d26b07980ca043b5365a4563c76d2508e1",
    ],
)
def test_soft_counter_requires_the_exact_channel_floor(monkeypatch, floor):
    legacy_readers(monkeypatch)
    monkeypatch.setattr(hf, "_source", dict)
    key = "crates/nexa-audiod/src/channel_comparison.rs"
    original = study.exp.digest
    monkeypatch.setattr(
        study.exp,
        "digest",
        lambda path: {
            "floor.rs": floor,
            "channel_comparison.rs": study.SOFT_CHANNEL,
        }.get(path.name)
        or original(path),
    )
    assert study._source()["hf6"][key] == study.SOFT_CHANNEL
    digest = study.exp.digest
    previous = "6457b81d92a196e27ba6c5a955f607cb858fca58ec0024ed9fd02b5bffe6d875"
    monkeypatch.setattr(
        study.exp,
        "digest",
        lambda path: previous if path.name == "channel_comparison.rs" else digest(path),
    )
    with pytest.raises(Invalid, match="hf6_channel"):
        study._source()


@pytest.mark.parametrize(
    "version,target",
    [
        (v, k)
        for v, files in [
            (16, study.MIXED_FILES),
            (18, study.LIVE_FILES),
            (19, study.QUEUE_FILES),
        ]
        for k in files
    ],
)
def test_new_floor_requires_all_the_paired_s16_sources(monkeypatch, version, target):
    if version == 16:
        legacy_readers(monkeypatch)
    elif version == 18:
        old = {
            "signal_watchdog.rs": "3e12674f560daa3db5b568b42aff19f63b9672e431c4d2cc838c50624646b26d",
            "runtime.rs": study.LIVE_FILES["runtime.rs"],
        }
        actual = study.exp.digest
        monkeypatch.setattr(
            study.exp, "digest", lambda path: old.get(path.name) or actual(path)
        )
    expected = {16: study.MIXED_FILES, 18: study.LIVE_FILES, 19: study.QUEUE_FILES}[
        version
    ]
    monkeypatch.setattr(hf, "_source", dict)
    base = study.exp.ROOT / "crates/nexa-audiod/src"
    info = study._source()["hf6"]
    for name, pin in expected.items():
        assert info["crates/nexa-audiod/src/" + name] == pin
    digest = study.exp.digest
    monkeypatch.setattr(
        study.exp,
        "digest",
        lambda p: study.SOFT_CHANNEL if p == base / target else digest(p),
    )
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


def test_hf12_floor_cannot_mix_old_and_new_readers(monkeypatch):
    legacy_readers(monkeypatch)
    monkeypatch.setattr(hf, "_source", dict)
    digest = study.exp.digest
    old = "34c04d793202960c6e22f68ba1fe6aa54f37105715861d4a810aa3c7bce858c3"
    monkeypatch.setattr(
        study.exp, "digest", lambda p: old if p.name == "floor.rs" else digest(p)
    )
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    channel = study.RAW_FILES["channel_comparison.rs"]
    monkeypatch.setattr(
        study.exp,
        "digest",
        lambda p: {"floor.rs": old, "channel_comparison.rs": channel}.get(p.name)
        or digest(p),
    )
    info = study._source()["hf6"]
    for name, pin in study.RAW_FILES.items():
        assert info["crates/nexa-audiod/src/" + name] == pin
    assert not any(k.endswith("/mixed.rs") for k in info)


def test_cli_with_doubles_reuse_and_verified_without_engine(
    request, monkeypatch, capsys
):
    root = request.getfixturevalue("bank")
    _extend(root, monkeypatch)
    calls = Counter()

    def synthetic(_, pcm):
        calls[sha(pcm.tobytes())] += 1
        values = np.zeros(25, dtype="<f4")
        if np.max(pcm) > 100:
            values[:3] = 0.5
        return values

    monkeypatch.setattr(hf, "_engine", lambda _: (object(), study.ORT))
    monkeypatch.setattr(hf, "peaks", synthetic)
    out = root / "hf6-phase-fixture"
    args = [str(root), str(out)]
    assert study.main(args) == 0
    seal = capsys.readouterr().out.strip()
    body = (out / "report.json").read_bytes()
    report = parse(body)
    assert seal == sha(body) and b"private-marker" not in body
    assert set(calls.values()) == {1} and len(calls) == report["cost"]["unique_windows"]
    assert report["cost"]["calls"] == 62 * len(calls)
    assert report["spoken"]["total"]["events"] == 72 * sum(n + 12 for n in ev.LENGTHS)
    target = report["whole_requests"]
    assert target["total"] == report["spoken"]["by_cohort"]["whole_requests_75"]
    assert target["total"]["events"] == 24 * sum(n - 12 for n in ev.LENGTHS if n >= 75)
    assert set(target["by_content"]) == {"on", "off"}
    assert report["boundaries"]["total"]["events"] == 4 * 72
    assert report["controls"]["total"]["events"] == 40 * len(ev.LENGTHS)
    assert "new_speech_free_exposure" in report["blockers"]
    for n in ev.LENGTHS:
        summary = report["spoken"]["by_n"][str(n)]
        m = summary["events"]
        assert summary["hf5"]["opportunities"] == m * max(n // 25 - 2, 0)
        assert summary["dense"]["opportunities"] == m * (
            n // 25 + int(n >= 25 and n % 25 != 0)
        )
        assert summary["lost"] == 0
    monkeypatch.setattr(hf, "_engine", lambda *_: pytest.fail("unexpected model load"))
    monkeypatch.setattr(hf, "peaks", lambda *_: pytest.fail("unexpected inference"))
    assert study.main([*args, "--verify", seal]) == 0
    assert study.main(args) == 2
    assert study.main([*args, "--verify", "a" * 64]) == 2
    assert study.main([*args, "--verify", ""]) == 2
    extra = out / "extra"
    extra.write_bytes(b"foreign")
    with pytest.raises(Invalid, match="hf6_output"):
        study.run(root, out, seal)
    extra.unlink()
    path = out / "peaks.f32le"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    assert study.main([*args, "--verify", seal]) == 2
    path.write_bytes(original)
    (root / "tune/tune-1-000-0.wav").write_bytes(b"invalid")
    with pytest.raises(Invalid, match="ep_wav"):
        study.run(root, out, seal)
