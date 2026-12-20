"""HF31-F. Reject a valid transcript paired to the wrong capture."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

import after_cut_bind as lab
from experiment import Invalid
from hybrid_run import encode

K = "blind-40-013-1"
PCM = "c" * 64


def setup():
    old = dict(
        start=32000,
        end=80640,
        kind=5,
        score=0.67,
        solo=True,
        leading_speech_cut=False,
        shadow="prueba",
        command_tail="quiet",
        rms=0.05,
    )
    wave = dict(
        pcm_sha256=PCM,
        start=old["start"],
        end=old["end"],
        samples=48640,
        ordinal=1,
        kind="MultiRateWake",
        wake_score=0.67,
        uncontested_wake=True,
        leading_speech_cut=False,
        has_parent=False,
        parent=None,
        continues_segment=False,
        ambiguous_source=False,
        shadow_nonempty=True,
    )
    read = dict(
        text="ensayo", avg_logprob=-0.2, compression_ratio=1.1, no_speech_prob=0.01
    )
    heard = dict(
        old,
        schema="nexa-synthetic-v1",
        id=K,
        samples=48640,
        reads=[read, deepcopy(read)],
    )
    arms = ["current", "observe"]
    slots = {a: {K: 0} for a in arms}
    columns = {a: {K: deepcopy(heard)} for a in arms}
    events = {a: {K: {"clips": [deepcopy(old)]}} for a in arms}
    case = {"sha256": "d" * 64, "category": "negated"}
    bank = SimpleNamespace(slots=slots, keys=[PCM], batch=({K: case}, events, None))
    return bank, columns, wave


def test_identical_columns_keep_one_exact_record():
    bank, columns, wave = setup()
    reason, data = lab._find(bank, columns, K, wave)
    row = lab.stage.record(data, "test")
    assert reason == "paired" and row["kind"] == 5 and not row["parent"]
    assert row["reads"] == columns["current"][K]["reads"]
    assert row["start"] == 32000 and row["clip"] == 1 and row["samples"] == 48640
    assert "category" not in row


@pytest.mark.parametrize(
    "changes,reason",
    [
        (dict(start=30720, end=79360), "no_frozen_match"),
        (dict(pcm_sha256="5" * 64), "no_frozen_match"),
        (dict(kind="Command"), "no_frozen_match"),
        (dict(wake_score=0.68), "no_frozen_match"),
        (dict(shadow_nonempty=False), "no_frozen_match"),
        (dict(leading_speech_cut=True), "no_frozen_match"),
        (dict(uncontested_wake=False), "no_frozen_match"),
        (dict(kind="Ambient"), "not_a_wake"),
        (dict(kind="FollowUp", parent=0, has_parent=True), "not_a_wake"),
        (dict(continues_segment=True), "unrepresented_flags"),
        (dict(ambiguous_source=True), "unrepresented_flags"),
        (dict(ordinal=2), "later_turn"),
        (dict(start=None, end=None), "cross_boundary"),
    ],
)
def test_evidence_never_moves_between_boundaries_sources_or_utterances(changes, reason):
    bank, columns, clip = setup()
    assert lab._find(bank, columns, K, clip | changes) == (reason, None)


def test_column_disagreement_rejects_the_batch():
    bank, columns, wave = setup()
    columns["observe"][K]["reads"][1]["text"] = "otro"
    with pytest.raises(Invalid, match="hf31f_arms_disagree"):
        lab._find(bank, columns, K, wave)


def test_keep_unpaired_waves_distinct_from_intact_and_excluded():
    bank, columns, clip = setup()
    event = dict(id=K, index=0, mode="cut", schema="nexa-hf31c-v1", sha256="d" * 64)
    for value, reason in [
        (None, "not_run"),
        ([], "no_publication"),
        ([clip | {"start": 0}], "no_frozen_match"),
    ]:
        obs = (
            None
            if value is None
            else dict(first={"leading_speech_cut": True}, clips=value)
        )
        raw, report = lab._build(bank, columns, [event | dict(observation=obs)], "cut")
        assert not raw and report["counts"][reason] == 1
    with pytest.raises(Invalid, match="hf31f_first"):
        lab._build(
            bank,
            columns,
            [
                event
                | dict(
                    observation=dict(first={"leading_speech_cut": False}, clips=[clip])
                )
            ],
            "cut",
        )


def test_pin_precedes_any_data_read(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(Invalid, match="hf31f_pin"):
        lab._receipt(missing, None, ())
    p = tmp_path / "report"
    p.write_bytes(encode({}))
    p.chmod(0o600)
    with pytest.raises(Invalid, match="ac7_seal"):
        lab._receipt(p, "0" * 64, ())
