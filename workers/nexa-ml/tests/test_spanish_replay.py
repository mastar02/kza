"""RT55. Real private gRPC boundary on a local UDS, synthetic REVIEW results only."""

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_review_rates as rates
import test_signal_trial as trial
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from nexa_ml import server
from nexa_ml._spanish_marks import Marks
from nexa_ml.literal_probe import LiteralReading
from nexa_ml.pb import common_pb2
from nexa_ml.pb import ml_pb2 as pb
from nexa_ml.review_spanish import Pair
from nexa_ml.whisper_slot import Transcription

config = trial.config
N = 5120
EMPTY = Marks(0, 0, 0, 0)
PLAIN = Marks(2, 0, 2, 4)
LEAD = Marks(1, 3, 3, 0)
PAIR = Pair(N, PLAIN, LEAD)


def request(n=N, mode=pb.STT_MODE_REVIEW, **changes):
    options = dict(include_wake_rates=True, include_literal_probe=True, spanish_pair_recipe=1)
    return trial.tx(n, mode, **(options | changes))


@pytest.fixture
def lane(harness, monkeypatch):
    """Observe the grant before injecting results, including unsolicited ones."""
    state = SimpleNamespace(grants=[], change=lambda req: None)

    async def transcribe(audio, opts, *, timing, replay):
        state.grants.append(
            (
                getattr(replay, "spanish_pair_recipe", 0),
                replay.include_rates,
                replay.include_literal,
                replay.include_voice,
                replay.revoked is not None and not replay.revoked.is_set(),
            )
        )
        replay.result = rates.BASE
        replay.rates = rates.RATES
        replay.literal = LiteralReading(len(audio), 0, 0)
        replay.spanish_pair = replace(PAIR, samples=len(audio))
        state.change(replay)
        return Transcription("private-marker", 1.1, -0.1, 0.01, 0, "fixture")

    monkeypatch.setattr(harness.runtime.review, "transcribe", transcribe)
    return state


@pytest.mark.parametrize("n", [N, N + 1, 64_000])
async def test_pair_and_literal_share_the_original_samples_and_grant(harness, lane, n, caplog):
    caplog.set_level("INFO", logger="nexa_ml.server")
    out = await harness.stub.Transcribe(request(n), timeout=3)
    assert lane.grants == [(1, True, True, False, True)]
    assert out.text == "private-marker"
    wake = out.wake_replay
    assert wake.HasField("primary_peak") and wake.HasField("probe_peak") and wake.HasField("rates")
    assert not wake.HasField("trial_voice")
    assert wake.literal_probe == pb.LiteralProbe(recipe="char-es-wn9-v1", samples=n, label=0, band=0)
    assert wake.spanish_pair == pb.SpanishPair(
        recipe=pb.SPANISH_PAIR_RECIPE_ES_RNNT_160_V1,
        samples=n,
        plain=pb.SpanishMarks(address=2, caution=0, target=2, action=4),
        lead160=pb.SpanishMarks(address=1, caution=3, target=3, action=0),
    )
    assert wake.spanish_pair.HasField("samples")
    assert "ml_rpc" in caplog.text
    for forbidden in (out.text, "spanish_pair", "lead160", "caution", "address=", "action=", "target="):
        assert forbidden not in caplog.text


async def test_zero_codes_are_all_present_and_absence_is_distinct(harness, lane):
    lane.change = lambda req: setattr(req, "spanish_pair", Pair(N, EMPTY, EMPTY))
    pair = (await harness.stub.Transcribe(request(), timeout=3)).wake_replay.spanish_pair
    for view in (pair.plain, pair.lead160):
        assert view == pb.SpanishMarks(address=0, caution=0, target=0, action=0)
        assert all(view.HasField(field) for field in Marks._fields)
    lane.change = lambda req: delattr(req, "spanish_pair")
    out = await harness.stub.Transcribe(request(), timeout=3)
    assert not out.wake_replay.HasField("spanish_pair") and out.wake_replay.HasField("literal_probe")


@pytest.mark.parametrize(
    "changes",
    [
        {"spanish_pair_recipe": -1},
        {"spanish_pair_recipe": 2},
        {"spanish_pair_recipe": 2147483647},
        {"include_trial_voice": True},
        {"include_literal_probe": False},
        {"include_wake_rates": False},
        {"include_wake_rates": False, "include_literal_probe": False},
        {"n": N - 1},
        {"n": 64_001},
    ],
)
async def test_bad_opt_in_before_pcm_and_admission(harness, lane, monkeypatch, changes):
    def forbidden(*args, **kwargs):
        raise AssertionError("decoded before checking recipe")

    monkeypatch.setattr(server, "decode_pcm_f32le", forbidden)
    await trial.reject(harness, request(**changes))
    assert not lane.grants


async def test_no_live_or_trial_access_and_review_restrictions_still_apply(harness, lane, monkeypatch):
    for mode in (trial.COMMAND, trial.AMBIENT, trial.TRIAL, 0, 99):
        await trial.reject(harness, trial.tx(N, mode, spanish_pair_recipe=1))
        await trial.reject(harness, request(mode=mode))
    for changes in (
        dict(sample_rate=8000),
        dict(beam_size=2),
        dict(language="en"),
        dict(pcm_f32le=bytes(N * 4 + 1)),
        dict(initial_prompt="private-marker"),
        dict(hotwords="private-marker"),
    ):
        await trial.reject(harness, request(**changes))
    rt = harness.runtime
    monkeypatch.setattr(rt, "config", replace(rt.config, offline=False))
    await trial.reject(harness, request())
    assert not lane.grants


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "private-marker",
        replace(PAIR, samples=N + 1),
        replace(PAIR, samples=float(N)),
        replace(PAIR, plain=None),
        replace(PAIR, lead160=None),
        replace(PAIR, plain=tuple(PLAIN)),
        SimpleNamespace(samples=N, plain=PLAIN, lead160=LEAD, valid=lambda: True),
        replace(PAIR, plain=Marks(3, 0, 1, 0)),
        replace(PAIR, plain=Marks(2, -1, 2, 0)),
        replace(PAIR, lead160=Marks(2, 0, 4, 0)),
        replace(PAIR, lead160=Marks(2, 0, 1, 5)),
        replace(PAIR, lead160=Marks(2, 0, 1, True)),
        replace(PAIR, plain=Marks(2, 0.0, 2, 0)),
        replace(PAIR, plain=Marks(0, 1, 0, 0)),
        replace(PAIR, lead160=Marks(2, 3, 1, 2)),
        replace(PAIR, plain=Marks(1, 0, 2, 1)),
        replace(PAIR, lead160=Marks(2, 0, 0, 1)),
    ],
)
async def test_no_single_view_coercion_or_illegal_codes(harness, lane, bad, caplog):
    caplog.set_level("INFO", logger="nexa_ml.server")
    lane.change = lambda req: setattr(req, "spanish_pair", bad)
    out = await harness.stub.Transcribe(request(), timeout=3)
    assert out.text == "private-marker" and out.wake_replay.HasField("literal_probe")
    assert out.wake_replay.HasField("rates") and not out.wake_replay.HasField("spanish_pair")
    assert out.text not in caplog.text


@pytest.mark.parametrize("broken", ["empty", "invalid", "LiteralProbe", "SpanishPair", "SpanishMarks"])
async def test_sibling_survives_missing_result_invalid_literal_or_old_bindings(
    harness, lane, monkeypatch, broken
):
    if broken in ("empty", "invalid"):
        value = None if broken == "empty" else LiteralReading(N, 1, 0)
        lane.change = lambda req: setattr(req, "literal", value)
    else:
        monkeypatch.delattr(pb, broken)
    out = await harness.stub.Transcribe(request(), timeout=3)
    assert out.text == "private-marker" and out.wake_replay.HasField("rates")
    spanish_broken = broken in ("SpanishPair", "SpanishMarks")
    assert out.wake_replay.HasField("spanish_pair") is not spanish_broken
    assert out.wake_replay.HasField("literal_probe") is spanish_broken


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("result", None),
        ("result", replace(rates.BASE, probe_peak=float("nan"))),
        ("rates", None),
        ("rates", replace(rates.RATES, frame_12=100)),
        ("revoked", None),
        ("revoked", threading.Event()),
        ("spanish_pair_recipe", True),
        ("spanish_pair_recipe", 0),
        ("spanish_pair_recipe", 2),
        ("include_rates", False),
        ("include_literal", False),
        ("include_voice", True),
    ],
)
async def test_pair_cannot_outlive_valid_peaks_rates_and_consent(harness, lane, key, bad):
    lane.change = lambda req: setattr(req, key, bad)
    out = await harness.stub.Transcribe(request(), timeout=3)
    assert out.text == "private-marker"
    assert not out.wake_replay.HasField("spanish_pair")
    if key == "revoked":
        assert not out.HasField("wake_replay")


async def test_revocation_before_publication_also_covers_construction(harness, lane, monkeypatch):
    lane.change = lambda req: req.revoked.set()
    early = await harness.stub.Transcribe(request(), timeout=3)
    assert early.text == "private-marker" and not early.HasField("wake_replay")
    events = []
    lane.change = lambda req: events.append(req.revoked)
    original = pb.SpanishPair

    def revoke(**kwargs):
        result = original(**kwargs)
        events[-1].set()
        return result

    monkeypatch.setattr(pb, "SpanishPair", revoke)
    late = await harness.stub.Transcribe(request(), timeout=3)
    assert len(events) == 1 and not late.HasField("wake_replay")


async def test_unsolicited_results_and_unknown_fields_do_not_grant_or_break_legacy(harness, lane):
    def inject(req):
        req.spanish_pair_recipe = 1
        req.include_literal = req.include_rates = True

    lane.change = inject
    for enabled in (False, True):
        current = request(spanish_pair_recipe=int(enabled))
        # Extra field 15 is for an unknown future option. Proto3 ignores it.
        current.MergeFromString(b"\x78\x01")
        result = await harness.stub.Transcribe(current, timeout=3)
        assert result.wake_replay.HasField("spanish_pair") is enabled
        assert result.wake_replay.HasField("literal_probe")
    assert [grant[0] for grant in lane.grants] == [0, 1]
    for old in (request(64_001, spanish_pair_recipe=0), trial.tx(N, pb.STT_MODE_REVIEW)):
        out = await harness.stub.Transcribe(old, timeout=3)
        assert out.text == "private-marker" and not out.wake_replay.HasField("spanish_pair")


async def test_bind_to_request_length_before_the_lane_can_change_its_buffer(harness, monkeypatch):
    async def reshape(audio, opts, *, timing, replay):
        audio.resize((N, 2))  # Same storage, wrong reported length.
        replay.result, replay.rates = rates.BASE, rates.RATES
        replay.spanish_pair = replace(PAIR, samples=len(audio))
        return Transcription("private-marker", 1.1, -0.1, 0.01, 0, "fixture")

    monkeypatch.setattr(harness.runtime.review, "transcribe", reshape)
    out = await harness.stub.Transcribe(request(2 * N), timeout=3)
    assert out.wake_replay.HasField("rates") and not out.wake_replay.HasField("spanish_pair")


async def test_forged_trial_results_and_live_modes_never_expose_private_pair(harness, lane, monkeypatch):
    async def inject(audio, replay):
        replay.result, replay.rates = rates.BASE, rates.RATES
        replay.include_rates = replay.include_literal = True
        replay.spanish_pair_recipe = 1
        replay.spanish_pair = PAIR
        replay.revoked = threading.Event()

    monkeypatch.setattr(harness.runtime.review, "trial_replay", inject)
    for mode in (trial.COMMAND, trial.AMBIENT, trial.TRIAL):
        out = await harness.stub.Transcribe(trial.tx(N, mode), timeout=3)
        assert out.text and out.HasField("wake_replay") == (mode == trial.TRIAL)
        assert not out.wake_replay.HasField("spanish_pair")
    assert not lane.grants


async def test_noncanonical_float_keeps_review_text_when_reader_abstains(harness, lane):
    lane.change = lambda req: setattr(req, "spanish_pair", None)
    pcm = bytes(N * 4 - 4) + bytes.fromhex("00000080")  # Negative zero, finite but not S16.
    out = await harness.stub.Transcribe(request(pcm_f32le=pcm), timeout=3)
    assert out.text == "private-marker" and out.wake_replay.HasField("rates")
    assert not out.wake_replay.HasField("spanish_pair")


async def test_pre_pair_receiver_reads_all_prior_fields_unchanged(harness, lane):
    # Parse a real gRPC response with a private descriptor pool lacking field 9.
    schema = descriptor_pb2.FileDescriptorProto.FromString(pb.DESCRIPTOR.serialized_pb)
    wake = next(item for item in schema.message_type if item.name == "WakeReplay")
    field = next(field for field in wake.field if field.name == "spanish_pair")
    assert field.number == 9
    wake.field.remove(field)
    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(common_pb2.DESCRIPTOR.serialized_pb)
    pool.Add(schema)
    legacy = message_factory.GetMessageClass(pool.FindMessageTypeByName("nexa.v1.TranscribeResponse"))
    out = await harness.stub.Transcribe(request(), timeout=3)
    assert out.wake_replay.HasField("spanish_pair")
    old = legacy.FromString(out.SerializeToString())
    assert not hasattr(old.wake_replay, "spanish_pair")
    old.DiscardUnknownFields()
    prior = await harness.stub.Transcribe(request(spanish_pair_recipe=0), timeout=3)
    assert old.SerializeToString() == prior.SerializeToString()
