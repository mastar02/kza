"""PC4-C cache amendment. Only the native clock and two adapter IDs may vary."""

from copy import deepcopy

import pytest

import ambient_contrast_cache as cache
import test_rearm_proof as prior
from experiment import Invalid
from hybrid_run import sha


@pytest.fixture
def archives(monkeypatch):
    fake = prior.fixtures(monkeypatch)
    side = fake["sides"]["current"]
    ordered = {k: side["stored"][k] for k in cache.history.KEY_ORDER}
    ordered["adapter"] = cache.OLD_ADAPTERS.copy()
    old = dict(key=ordered, waves=fake["records"])
    new = deepcopy(old)
    new["key"]["adapter"] = cache.NEW_ADAPTERS.copy()
    new["waves"][0]["scores"][7]["native_wake_ms"] = prior.bits(2.5)
    monkeypatch.setattr(cache.flow_pairs_bank, "TOTAL", 1)
    monkeypatch.setattr(cache.flow_pairs_inputs, "MANIFEST", ordered["manifest"])
    seal = cache.history.archive_sha(new["key"], new["waves"])
    monkeypatch.setattr(cache, "FRESH", seal)
    side.update(
        stored=new["key"],
        requested=new["key"] | dict(probe=None),
        cache_sha256=seal,
        recorded_wake_sum_ms=1.25 * (prior.N + 1),
    )
    return old, new, side


def test_old_and_new_times_reported_separately_without_changing_either_archive(
    archives,
):
    old, new, side = archives
    original = deepcopy(archives)
    summary, clock = cache.compare(old, new)
    assert summary["native_wake_ms_different_bits"] == 1
    assert summary["different_adapters"] == [0, 1, 2]
    assert summary["scores_identical"] and summary["frames"] == prior.N
    assert summary["pc3"]["native_wake_sum_ms"] == prior.N * 1.25
    assert summary["pc4"]["native_wake_sum_ms"] == prior.N * 1.25 + 1.25
    assert clock[prior.ID]["trace"][7][2] == 2.5
    cache.sidecar(side, clock, new["key"], side["capture_sha256"])
    assert archives == original


@pytest.mark.parametrize("field", ["primary", "probe", "bank", "vad"])
def test_one_score_bit_even_far_below_threshold_is_fatal(archives, field):
    old, new, _ = archives
    new["waves"][0]["scores"][0][field] ^= 1
    with pytest.raises(Invalid, match="different_score"):
        cache.compare(old, new)


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize(
    "value",
    [
        -1,
        2**32,
        True,
        0.0,
        prior.bits(-0.01),
        prior.bits(float("inf")),
        prior.bits(float("nan")),
    ],
)
def test_finite_unsigned_bit_patterns_only(archives, which, value):
    archives[which]["waves"][0]["scores"][10]["native_wake_ms"] = value
    with pytest.raises(Invalid, match="timing"):
        cache.compare(*archives[:2])


@pytest.mark.parametrize(
    "field",
    [
        "extra",
        "adapter",
        "model",
        "voice",
        "frames",
        "order",
        "pcm",
        "signal",
        "score_count",
        "score_field",
        "type",
    ],
)
def test_reject_metadata_drift_after_repinned_file(archives, field):
    old, new, _ = archives
    key = new["key"]
    wave = new["waves"][0]
    if field == "extra":
        key["other"] = 0
    if field == "adapter":
        key["adapter"][2] = "e" * 64
    if field == "model":
        key["probe"][0] = "f" * 64
    if field == "voice":
        wave["signal"]["id"] = "other"
    if field == "frames":
        wave["signal"]["frames"].pop()
    if field == "order":
        wave["signal"]["frames"].reverse()
    if field == "pcm":
        wave["signal"]["pcm"] = "a" * 64
    if field == "signal":
        wave["extra"] = None
    if field == "score_count":
        wave["scores"].pop()
    if field == "score_field":
        wave["scores"][0]["ms"] = 0
    if field == "type":
        wave["scores"][0]["primary"] = float(wave["scores"][0]["primary"])
    with pytest.raises(Invalid):
        cache.compare(old, new)


@pytest.mark.parametrize(
    "field", ["sha", "stored", "requested", "policy", "clock", "extra", "capture"]
)
def test_batch_cannot_reuse_old_sidecar_or_claim_a_different_policy(archives, field):
    old, new, side = archives
    _, events = cache.compare(old, new)
    bad = deepcopy(side)
    if field == "sha":
        bad["cache_sha256"] = cache.history.CACHE[cache.history.PAIRS]
    if field == "stored":
        bad["stored"] = old["key"]
    if field == "requested":
        bad["requested"]["probe"] = new["key"]["probe"]
    if field == "policy":
        bad["policy"]["probe_min"] = 0.9
    if field == "clock":
        bad["recorded_wake_sum_ms"] = prior.N * 1.25
    if field == "extra":
        bad["follow_report"] = None
    if field == "capture":
        bad["capture_sha256"] = "e" * 64
    with pytest.raises(Invalid):
        cache.sidecar(bad, events, new["key"], side["capture_sha256"])


def test_both_envelope_seals_and_closed_format(archives):
    old, new, _ = archives
    for bank in (old, new):
        saved = dict(sha256=sha(prior.compact(bank)), bank=bank)
        digest = sha(prior.compact(saved))
        assert cache.authenticated(saved, digest) == bank
        for damaged, pin in (
            (saved, "0" * 64),
            (saved | dict(sha256="0" * 64), digest),
            (saved | dict(extra=[]), digest),
        ):
            with pytest.raises(Invalid):
                cache.authenticated(damaged, pin)


@pytest.mark.parametrize("bank", [0, 1])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_both_adapter_triples_are_fixed_and_ordered(archives, bank, index):
    original = archives[bank]["key"]["adapter"]
    alternate = archives[1 - bank]["key"]["adapter"]
    original[index] = alternate[index]
    with pytest.raises(Invalid, match="different_key"):
        cache.compare(*archives[:2])


def test_registered_protocols_bind_both_cache_files_and_exact_adapter_pairs():
    from experiment import LAB
    from experiment import digest

    document = LAB / "AMBIENT_CONTRAST_ADAPTERS.md"
    assert digest(document) == cache.ADAPTER_SPEC
    text = document.read_text()
    assert cache.FRESH in text
    for a, b in zip(cache.OLD_ADAPTERS, cache.NEW_ADAPTERS, strict=True):
        assert a != b and f"`{a}` | `{b}`" in text
    assert cache.history.CACHE[cache.history.PAIRS] == cache.HISTORICAL
    assert cache.HISTORICAL in (LAB / "AMBIENT_CONTRAST_CACHE.md").read_text()
