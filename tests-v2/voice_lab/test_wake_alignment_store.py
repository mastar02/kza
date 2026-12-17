from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import wake_alignment_store as timing


@pytest.mark.parametrize(
    "lo,hi", [(4000, 4000), (4000, 3999), (3999, 5000), (4000, 5001), (4000, False)]
)
def test_closed_span(lo, hi):
    with pytest.raises(Invalid):
        timing._bound([5, lo, hi], 5, 4000, 5000)
    with pytest.raises(Invalid):
        timing._bound([4, 4000, 5000], 5, 4000, 5000)
    assert timing._bound((5, 4000, 5000), 5, 4000, 5000) == 5000


def test_bind_and_load_twice(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    e = SimpleNamespace(voice=1, line=SimpleNamespace(role="a"), key="synthetic")
    n = 3240
    bank = [(e, bytes(18000))] * n
    monkeypatch.setattr(timing.fit, "bank", lambda _: bank)
    monkeypatch.setattr(timing.fit.model.dec, "labels", lambda e: (5,))
    spans = [[[5, 4000, 4200]]] * (n - 1) + [None]
    digest = sha(bank[0][1])
    evidence = [
        [i, e.key, digest, row, None if row else "empty"] for i, row in enumerate(spans)
    ]
    producer = "b" * 40
    r = dict(
        count=n,
        pcm_equal=n,
        training_only=True,
        production_authorized_by_report=False,
        pilot=False,
        protocol_sha256=timing.align.PLAN,
        wla2_sha256=timing.fit.pairs.WLA2,
        wn2_sha256=timing.fit.PCM,
        producer=dict(git=producer),
        unaligned=[dict(index=n - 1, cause="empty", role="a", voice=1)],
        aligned=n - 1,
        causes={"empty": 1},
        evidence_sha256=sha(encode(evidence)),
    )
    counts = {k: r[k] for k in ("count", "pcm_equal", "aligned", "causes")}
    r.update(by_role={"a": counts}, by_voice={"1": counts})
    raw = timing._encode(spans, r)
    a, b = (root / p for p in timing.OUTPUTS)
    timing.store.publish(a, raw)
    pin = sha(raw)
    with pytest.raises(Invalid):
        timing.load(root, pin, producer)
    timing.store.publish(b, raw)
    assert timing.load(root, pin, producer)[1:] == (spans, r)
    with pytest.raises(Invalid):
        timing.load(root, pin, "a" * 40)
    spans[1] = [[5, 4000, 4201]]
    with pytest.raises(Invalid):
        timing._validate(spans, r, bank)
    b.write_bytes(timing._encode(spans, r))
    with pytest.raises(Invalid):
        timing.load(root, pin, producer)


@pytest.mark.parametrize("field", range(3))
@pytest.mark.parametrize("cast", [float, bool])
def test_bound_rejects_numerically_equal_types(field, cast):
    part = [1, 0, 1]
    assert timing._bound(part, 1, 0, 1) == 1
    part[field] = cast(part[field])
    assert part == [1, 0, 1]
    with pytest.raises(Invalid, match="^wn3a_span$"):
        timing._bound(part, 1, 0, 1)


@pytest.fixture
def trial(monkeypatch):
    # The first three missing rows exercise both voices, both roles, two
    # reasons and integers that compare equal to booleans in Python.
    n = 3240
    pcm = bytes(18000)
    digest = sha(pcm)
    bank = [
        (
            SimpleNamespace(
                voice=i % 2,
                line=SimpleNamespace(role=("a", "b")[i // 2 % 2]),
                key=f"sample-{i}",
            ),
            pcm,
        )
        for i in range(n)
    ]
    monkeypatch.setattr(timing.fit.model.dec, "labels", lambda e: (1,))
    spans = [None] * 3 + [[(1, 4000, 4200)]] * (n - 3)
    causes = ["empty_word", "word_count", "word_count"]
    evidence = [
        [i, e.key, digest, spans[i], causes[i] if i < 3 else None]
        for i, (e, _) in enumerate(bank)
    ]

    def counts(n, **reasons):
        return dict(
            count=n, pcm_equal=n, aligned=n - sum(reasons.values()), causes=reasons
        )

    report = dict(
        **counts(n, empty_word=1, word_count=2),
        training_only=True,
        production_authorized_by_report=False,
        pilot=False,
        protocol_sha256=timing.align.PLAN,
        wla2_sha256=timing.fit.pairs.WLA2,
        wn2_sha256=timing.fit.PCM,
        producer=dict(git="b" * 40),
        evidence_sha256=sha(encode(evidence)),
        by_role=dict(
            a=counts(n // 2, empty_word=1, word_count=1), b=counts(n // 2, word_count=1)
        ),
        by_voice={
            "0": counts(n // 2, empty_word=1, word_count=1),
            "1": counts(n // 2, word_count=1),
        },
        unaligned=[
            dict(
                index=i, role=bank[i][0].line.role, voice=bank[i][0].voice, cause=cause
            )
            for i, cause in enumerate(causes)
        ],
    )
    return spans, report, bank


def test_fixture_and_json_round_trip_are_both_accepted(trial):
    spans, report, bank = trial
    timing._validate(spans, report, bank)
    decoded = timing.store.record(timing._encode(spans, report), "json")
    timing._validate(decoded["spans"], decoded["report"], bank)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(count=3240.0),
        lambda r: r.update(pcm_equal=3240.0),
        lambda r: r.update(aligned=3237.0),
        lambda r: r["causes"].update(empty_word=True),
        lambda r: r["causes"].update(word_count=0),
        lambda r: r["causes"].update(spurious=0),
        lambda r: r["by_voice"]["0"].update(aligned=1619),
        lambda r: r["by_role"]["a"].update(count=1621),
        lambda r: r["by_voice"]["1"]["causes"].update(word_count=True),
        lambda r: r["by_role"]["b"].update(pcm_equal=1620.0),
        lambda r: r["by_role"]["a"].update(extra=0),
        lambda r: r["by_role"].pop("a"),
        lambda r: r["by_voice"].update(extra=r["by_voice"]["1"]),
        lambda r: r["by_voice"].update({1: r["by_voice"].pop("1")}),
        lambda r: r.pop("by_role"),
        lambda r: r.pop("by_voice"),
        lambda r: r.pop("causes"),
        # Preserve even the total across roles. Neither role is correct.
        lambda r: r.update(by_role=dict(a=r["by_role"]["b"], b=r["by_role"]["a"])),
    ],
)
def test_changed_counts_without_changing_token_evidence(trial, mutate):
    spans, report, bank = trial
    pin = report["evidence_sha256"]
    mutate(report)
    assert pin == report["evidence_sha256"]
    with pytest.raises(Invalid, match="^wn3a_totals$"):
        timing._validate(spans, report, bank)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows.reverse(),
        lambda rows: rows.append(None),
        lambda rows: rows.pop(0),
        lambda rows: rows[1].update(index=0),
        lambda rows: rows[1].update(index=True),
        lambda rows: rows[0].update(index=0.0),
        lambda rows: rows[0].update(voice=False),
        lambda rows: rows[1].update(voice=1.0),
        lambda rows: rows[0].update(role="b"),
        lambda rows: rows[0].update(voice=1),
        lambda rows: rows[0].update(extra=True),
        lambda rows: rows[0].pop("cause"),
        lambda rows: rows[0].update(cause=""),
        lambda rows: rows[0].update(cause=False),
    ],
)
def test_unaligned_follows_null_spans_in_bank_order(trial, mutate):
    spans, report, bank = trial
    mutate(report["unaligned"])
    with pytest.raises(Invalid, match="^wn3a_(missing|cause)$"):
        timing._validate(spans, report, bank)


def test_a_relabel_preserving_every_total_still_changes_the_witness(trial):
    spans, report, bank = trial
    # Swap two causes in one role and update the only affected per-voice counts.
    x, y = report["unaligned"][:2]
    x["cause"], y["cause"] = y["cause"], x["cause"]
    report["by_voice"]["0"]["causes"] = {"word_count": 2}
    report["by_voice"]["1"]["causes"] = {"empty_word": 1}
    with pytest.raises(Invalid, match="^wn3a_witness$"):
        timing._validate(spans, report, bank)


ORIGINAL = "892e17c23135e1613eaf7e24185400c4f927f12b"
ORIGINAL_SHA = "d00cdd31712fb29625c0d92c72f3cafc99838e4eb847665eff6ebf9dd31b432c"


@pytest.mark.parametrize(
    "variant",
    [
        "original",
        "current",
        "new_git_old_code",
        "old_git_new_code",
        "mixed",
        "wrong_producer",
        "wrong_pin",
        "altered_totals",
    ],
)
def test_fixed_original_code_only_for_the_explicit_producer_and_pin(
    variant, trial, tmp_path, monkeypatch
):
    spans, report, bank = trial
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(timing.fit, "bank", lambda _: bank)
    assert sha(encode(timing._ORIGINAL_CODE)) == ORIGINAL_SHA
    current = timing.source()
    assert current != timing._ORIGINAL_CODE
    newer = "c" * 40
    producer = newer if variant in ("current", "new_git_old_code") else ORIGINAL
    report["producer"]["git"] = producer
    code = dict(
        current if variant in ("current", "old_git_new_code") else timing._ORIGINAL_CODE
    )
    if variant == "mixed":
        code["wake_alignment_map"] = "e" * 64
    if variant == "altered_totals":
        report["by_role"]["a"]["aligned"] += 1
    # Match the old writer exactly. Sign each mutation separately so that
    # the pair's outer hash and byte equality cannot mask an inner defect.
    raw = encode(dict(schema=timing.SCHEMA, code=code, report=report, spans=spans))
    pin = sha(raw)
    for name in timing.OUTPUTS:
        timing.store.publish(root / name, raw)
    if variant == "wrong_pin":
        pin = "a" * 64
    if variant == "wrong_producer":
        producer = newer
    if variant == "original":
        monkeypatch.setattr(
            timing, "source", lambda: pytest.fail("expected frozen source")
        )
    if variant in ("current", "original"):
        saved, decoded, metadata = timing.load(root, pin, producer)
        assert saved is bank and metadata == report
        assert encode(decoded) == encode(spans)
        assert timing._encode(decoded, metadata, producer=producer) == raw
    else:
        reason = {
            "wrong_pin": "ac7_seal",
            "altered_totals": "wn3a_totals",
        }.get(variant, "wn3a_repeat")
        with pytest.raises(Invalid, match=f"^{reason}$"):
            timing.load(root, pin, producer)
