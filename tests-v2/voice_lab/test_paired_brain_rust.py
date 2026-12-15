"""Explicit offline contract test. No ASR, native audio service or real devices."""

import os
import tempfile
from pathlib import Path

import experiment as exp
import paired_brain_io as proof
import paired_brain_score as scoring
import pytest
from ablate_transcript import write_rows

# Expected leaf operations are specified independently of expected_posts and
# the Python marker generator. These are diagnostics, outside the paired grid.
LAMP = "light.fixture"
COSMOS = "switch.escritorio_cosmos"
CASES = [
    ("on", "prendé la luz", "turn_on", [LAMP]),
    ("off", "apagá la luz", "turn_off", [LAMP]),
    ("room_on", "prendé el escritorio", "turn_on", [LAMP, COSMOS]),
    ("room_off", "apagá el escritorio", "turn_off", [COSMOS, LAMP]),
    ("yellow", "poné la luz amarilla", "rgb_color", [LAMP]),
    ("forty", "poné la luz al 40 por ciento", "brightness", [LAMP]),
]


def fixture(index, phrase):
    return dict(
        schema="nexa-synthetic-v1",
        id=f"tune-contract-{index}",
        clip=0,
        kind=1,
        score=0.98,
        solo=True,
        rms=0.08,
        samples=42000,
        shadow="",
        leading_speech_cut=False,
        command_tail="quiet",
        reads=[
            dict(
                text="Nexa, " + phrase,
                avg_logprob=-0.1,
                compression_ratio=1.0,
                no_speech_prob=0.001,
            )
        ],
    )


@pytest.mark.skipif(
    os.environ.get("KZA_PAIRED_RUST_TEST") != "1",
    reason="requires explicit opt-in, Cargo offline and local loopback mocks",
)
def test_six_operations_from_real_brain_match_the_python_contract(monkeypatch):
    monkeypatch.setenv("CARGO_BUILD_JOBS", "1")
    with tempfile.TemporaryDirectory() as temp:
        root = exp.outside(Path(temp))
        path = root / "decisions.jsonl"
        dest = root / "receipts.jsonl"
        rows = [fixture(i, phrase) for i, (_, phrase, _, _) in enumerate(CASES)]
        decisions = {(row["id"], row["clip"]): row for row in rows}
        write_rows(path, rows)
        sha = exp.digest(path)
        run = {"steps": [], "artifacts": {}}
        exp.rust(
            run,
            "synthetic_voice_decisions",
            dest,
            dict(
                DECISIONS=path,
                RECEIPTS=dest,
                CONCURRENCY=proof.CONCURRENCY,
            ),
        )
        assert (
            exp.digest(path) == sha and exp.digest(dest) == run["artifacts"][dest.name]
        )
        receipts = proof.receipts(dest, decisions, sha, None)
        clip = dict(kind=1, cut=False, unverified=False, contested=False)
        for (label, _, operation, targets), row in zip(
            CASES, receipts.values(), strict=True
        ):
            assert row["confirmed"], label
            assert [p["body"]["entity_id"] for p in row["posts"]] == targets, label
            assert len(row["receipts"]) == 1, label
            root_receipt = row["receipts"][0]
            assert root_receipt["operation"] == operation, label
            assert sorted(
                (e["entity_id"], e["operation"]) for e in root_receipt["effects"]
            ) == sorted((t, operation) for t in targets), label
            assert scoring.correct(label, clip, row), label
            print(label, operation, len(targets), "confirmed")
