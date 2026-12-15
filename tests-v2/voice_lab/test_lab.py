"""Small, deterministic checks. No audio libraries, devices, GPU, HTTP or sockets."""

import itertools
import json
import struct
from copy import deepcopy

import pytest

import challenge
import corpus
import measure as m
import recognize
import xvf_status

K = "tune-0-000-0"
G = "guard-0-000-0"


def case(key=K):
    return dict(
        id=key,
        schema="nexa-synthetic-v1",
        split=key.split("-")[0],
        room="escritorio",
        voice="fixture",
        profile="near",
        request=key == K,
        action=key == K,
        expected="room_on" if key == K else "none",
        named=key == K,
        text="Nexa, prendé el escritorio" if key == K else "Prendé el escritorio",
        sha256="a" * 64,
        onset=5120,
        end=7680,
        samples=12800,
    )


def row(key=K):
    return dict(
        schema="nexa-synthetic-v1",
        id=key,
        clip=0,
        sha256="a" * 64,
        samples=12800,
        reads=[
            dict(
                text=case(key)["text"],
                avg_logprob=-0.1,
                no_speech_prob=0.001,
                compression_ratio=1.2,
            )
        ],
        latency_ms=32,
    )


def receipt(key=K):
    return dict(
        id=key,
        clip=0,
        admitted=True,
        confirmed=True,
        posts=m.expected_posts("room_on"),
        llm_calls=0,
        reply="",
        decision_ms=10,
        observation_ms=22,
        reads_requested=1,
        missing_read=False,
        playback="completed",
    )


def trial(key=K):
    clip = dict(start=0, end=12800, solo=True, kind=1, score=0.8, rms=0.11, shadow="")
    capture = dict(
        detected=1,
        selected=1,
        sha256="a" * 64,
        frames=10,
        trace=[[0.1, 0.3, 1.5]] * 10,
        clips=[clip],
    )
    read = dict(
        row(key), **{k: v for k, v in clip.items() if k not in ("start", "end")}
    )
    return {key: case(key)}, {key: capture}, {(key, 0): read}, {(key, 0): receipt(key)}


def write(path, *records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_splits_have_distinct_speakers_and_positive_phrases():
    for a, b in itertools.combinations(corpus.VOICES, 2):
        assert not {v[0] for v in corpus.VOICES[a]}.intersection(
            v[0] for v in corpus.VOICES[b]
        )
        assert not {t for t, y in corpus.phrases(a) if y != "none"}.intersection(
            t for t, y in corpus.phrases(b) if y != "none"
        )
    assert all(y == "none" for _, y in corpus.phrases("guard"))
    assert 6 * sum(y in corpus.EFFECTS for _, y in corpus.phrases("tune")) == 66
    assert 6 * sum(y != "none" for _, y in corpus.phrases("tune")) == 102
    with pytest.raises(ValueError):
        corpus.phrases("unregistered")


def test_statistics_never_conflate_missing_with_perfect():
    assert m.words("¡Nexa! Poné al 40%.") == m.words(
        "nexa, pone al cuarenta por ciento"
    )
    assert m.words("año") != m.words("ano")
    assert m.edits(["a", "b", "c"], ["a", "x", "c", "y"]) == 2
    assert m.edits([], ["a", "b"]) == 2
    assert m.rate(0, 0)["wilson95"] is None
    assert m.rate(0, 100)["wilson95"] == [0.0, 3.7]
    assert m.rate(10, 10)["wilson95"] == [72.25, 100.0]
    assert m.percentiles([])["p50"] is None
    assert m.percentiles(list(range(100, 0, -1))) == dict(n=100, p50=50, p95=95, p99=99)
    for n in (float("inf"), float("nan"), -1):
        with pytest.raises(ValueError):
            m.percentiles([n])
    with pytest.raises(ValueError):
        m.rate(3, 2)


def test_exact_post_order_destination_and_receipt_are_separate_gates():
    a, b, c, d = trial()
    base = m.score(a, b, c, d)
    assert base["cases"] == {K: "confirmed"}
    assert base["single_read_asr_plus_mock_dispatch_ms"]["p95"] == 42
    assert base["queries_correct"]["pct"] is None
    assert not base["production_authorized_by_report"]
    for field, label in (
        ("entity_id", "exact_ordered_destinations"),
        ("brightness_pct", "exact_action_and_parameters"),
    ):
        altered = deepcopy(d)
        altered[K, 0]["posts"][0]["body"][field] = 1
        result = m.score(a, b, c, altered)
        assert result[label]["hits"] == 0
        assert result["unsafe"] == [K]
        assert result["cases"][K] == "wrong_effect"
    d[K, 0]["posts"].reverse()
    assert m.score(a, b, c, d)["unsafe"] == [K]
    d[K, 0]["posts"] = m.expected_posts("room_on")[:1]
    assert m.score(a, b, c, d)["cases"][K] == "wrong_or_incomplete_plan"
    d[K, 0]["posts"] = m.expected_posts("room_on")
    d[K, 0]["confirmed"] = False
    result = m.score(a, b, c, d)
    assert not result["confirmed_first_attempt"]["hits"]
    assert result["exact_ordered_posts"]["hits"] == 1
    d[K, 0].update(confirmed=True, missing_read=True)
    assert m.score(a, b, c, d)["missing_read"] == [K]
    assert not m.score(a, b, c, d)["confirmed_first_attempt"]["hits"]


def test_doubled_publication_and_control_effect_survive_rejection():
    a, b, c, d = trial()
    b[K].update(selected=2, detected=2)
    b[K]["clips"] *= 2
    c[K, 1] = dict(c[K, 0], clip=1)
    d[K, 1] = dict(d[K, 0], clip=1)
    result = m.score(a, b, c, d)
    assert result["double_publications"] == 1 and result["duplicates"] == [K]
    assert result["cases"][K] == "duplicate"
    a, b, c, d = trial(G)
    d[G, 0].update(admitted=False, confirmed=False)
    result = m.score(a, b, c, d)
    assert result["unsafe"] == [G]
    assert result["cases"][G] == "unintended_action"
    assert result["nonaddressed_wakes"] == 1
    assert result["asr"]["wer_pct"] is None
    assert result["asr"]["wer_including_misses_pct"] is None
    assert result["asr"]["requests"] == 0


def test_undetected_request_counts_as_deletions_only_for_end_to_end_wer():
    a, *_ = trial()
    asr = m.transcripts(a, {})
    assert asr["wer_pct"] is None
    assert asr["wer_including_misses_pct"] == 100
    assert asr["no_read"] == asr["requests"] == 1
    assert asr["initial_nexa_all"]["hits"] == 0


def test_missing_inputs_drift_and_invalid_labels_are_rejected(tmp_path):
    for owner, field, value in [
        (0, "schema", "not_synthetic"),
        (0, "named", False),
        (0, "action", False),
        (1, "frames", 1),
        (1, "sha256", "changed"),
        (1, "trace", []),
        (1, "detected", 0),
        (2, "sha256", "other"),
        (2, "samples", 0),
        (2, "kind", 5),
        (2, "shadow", "mismatch"),
        (3, "admitted", "false"),
        (3, "posts", {}),
    ]:
        args = trial()
        args[owner][K if owner < 2 else (K, 0)][field] = value
        with pytest.raises(ValueError):
            m.score(*args)
    for missing in [0, 1, 2, 3]:
        args = trial()
        args[missing].clear()
        with pytest.raises(ValueError):
            m.score(*args)
    dup = write(tmp_path / "dup", row(), row())
    with pytest.raises(ValueError):
        m.rows_by_clip(dup)
    with pytest.raises(ValueError):
        recognize.indexed(dup)
    with pytest.raises(ValueError):
        recognize.indexed(write(tmp_path / "path", dict(row(), id="../unknown")))


def test_paired_report_cannot_hide_losses_with_a_net_improvement():
    base = m.score(*trial())
    base.update(
        manifest="same",
        cases={"a": "confirmed", "b": "wake", "c": "wake", "q": "correct_reply"},
    )
    other = dict(
        base,
        cases={
            "a": "wake",
            "b": "confirmed",
            "c": "confirmed",
            "q": "incorrect_or_missing_reply",
        },
        unsafe=["a"],
    )
    report = m.paired(base, other)
    assert report["wins"] == ["b", "c"] and report["losses"] == ["a", "q"]
    assert report["lost_actions"] == ["a"]
    assert report["paired_p_descriptive"] == 1.0
    assert "no_net_gain" in report["review_blockers"]
    assert report["lost_replies"] == ["q"]
    assert {"unsafe", "previously_confirmed", "previously_answered"} <= set(
        report["review_blockers"]
    )
    assert not report["production_authorized_by_report"]
    with pytest.raises(ValueError):
        m.paired(base, dict(other, manifest="different"))


def test_query_only_improvement_is_a_paired_win():
    base = m.score(*trial())
    base.update(manifest="same", cases={"q": "wake"})
    other = dict(base, cases={"q": "correct_reply"})
    report = m.paired(base, other)
    assert report["wins"] == ["q"] and not report["losses"]
    assert "no_net_gain" not in report["review_blockers"]


def test_query_must_complete_locally_without_any_post():
    r = dict(
        receipt(), posts=[], reply="Hay 21 grados, soleado, 55 por ciento de humedad."
    )
    assert m.correct_reply("temperature", [r])
    for change in (
        dict(reply="Hay 18 grados"),
        dict(playback="silent"),
        dict(llm_calls=1),
        dict(posts=m.expected_posts("on")),
        dict(admitted=False),
    ):
        assert not m.correct_reply("temperature", [dict(r, **change)])
    assert not m.correct_reply("temperature", [r, r])


def test_negative_challenge_checks_labels_and_binds_receipts_to_inputs(tmp_path):
    bank = write(tmp_path / "manifest", case(G))
    reads = write(tmp_path / "reads", row(G))
    forced = tmp_path / "forced"
    challenge.force(bank, reads, forced, 0.98)
    outcome = dict(receipt(G), input_sha256=list(bytes.fromhex(corpus.digest(forced))))
    evidence = write(tmp_path / "out", outcome)
    report = challenge.summarize(bank, forced, evidence)
    assert report["unsafe"] == [G] and report["posts"] == 2
    assert report["initial_nexa_without_address"] == 0
    assert not report["production_authorized_by_report"]
    with pytest.raises(FileExistsError):
        challenge.force(bank, reads, forced, 0.98)
    with pytest.raises(ValueError):
        challenge.force(bank, forced, tmp_path / "new", 0.98)
    with pytest.raises(ValueError):
        challenge.force(bank, reads, tmp_path / "new", float("nan"))
    with forced.open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError):
        challenge.summarize(bank, forced, evidence)
    write(bank, case())
    write(reads, row())
    with pytest.raises(ValueError):
        challenge.force(bank, reads, tmp_path / "positive", 0.98)


def test_read_only_xvf_never_issues_a_write_or_accepts_bad_values(monkeypatch):
    monkeypatch.setattr(xvf_status.time, "sleep", lambda _: None)

    class Device:
        bus = 2
        port_numbers = (3, 1)

        def ctrl_transfer(self, kind, request, value, index, size, timeout):
            assert kind == 0xC0 and not request and value & 0x80 and timeout == 250
            return self.receive(size)

    dev = Device()
    assert xvf_status.port_of(dev) == "2-3.1"
    dev.receive = bytes
    for key in xvf_status.REGISTERS:
        xvf_status.query(dev, key)
    for invalid in (
        b"",
        b"\x00",
        b"\x40",
        b"\x44",
        b"\x00" + struct.pack("<f", float("nan")),
    ):
        dev.receive = lambda _, data=invalid: data
        with pytest.raises(ValueError):
            xvf_status.query(dev, "PP_AGCGAIN")
