"""WN2. Score one causal prefix per eligible BA15 wave against frozen WN1."""

from collections import Counter
from pathlib import Path

import numpy as np

import addressed_inputs as ai
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import wake_sequence_ceiling as wn1

WN1_FILE = "wn1-rc52wn1a1.json"
WN1_PIN = "0aaf17409d0518727fb1e66f0b0192b6abb7e10e1be3091792ee4d39efa0c355"
WN1_GIT = "ee6c2368db5d1564baf3b567583af0d59d4909c1"
FRAME = ai.evidence.FRAME
TARGETS = ("off", "off", "off", "off", "on", "on", "off", "on") + ("other",) * 4


def _verified(root):
    """Repeat WN1 acquisition checks and reproduce the original report bytes."""
    stage.private(root, folder=True)
    frozen = stage.locked(root / WN1_FILE, WN1_PIN)
    rows, seals = wn1._measure(root)
    baseline = wn1.summarize(rows)
    source = dict(
        git=WN1_GIT,
        plan=exp.digest(exp.LAB / "WAKE_SEQUENCE.md"),
        code=exp.digest(Path(wn1.__file__)),
    )
    require(
        frozen
        == encode(
            dict(
                schema="nexa-wn1-ceiling-v1",
                synthetic_only=True,
                production_authorized_by_report=False,
                source=source,
                inputs=seals,
                **baseline,
            )
        ),
        "wn2_ceiling",
    )

    # _measure authenticates both complete banks. Reopen only the pinned
    # manifest and the individual WAVs needed for classification.
    raw = ai.cache.read(root / ai.BANK, "manifest.jsonl", seals["manifest"])
    cases = list(ai.live.stream.mapping(raw).values())
    require(
        len(cases) == len(rows)
        and all(
            ai.bank.ID.fullmatch(c["id"])
            and c["voice_index"] == r["voice"]
            and c["profile"] == r["profile"]
            and c["item"] == r["item"]
            and c["category"] == r["category"]
            and c["samples"] == r["frames"] * FRAME
            for c, r in zip(cases, rows, strict=True)
        ),
        "wn2_inventory",
    )
    return rows, cases, baseline["decisions_sha256"]


def _predict(root, case, row, classify):
    pulse = row["pulse"]
    if pulse is None or pulse >= row["frames"]:
        return None, None
    wav = ai.cache.read(root / ai.BANK, case["id"] + ".wav", case["sha256"])
    require(len(wav) == 44 + 2 * case["samples"], "wn2_wav")
    # A dedicated allocation, not a slice whose base could expose the suffix.
    prefix = np.frombuffer(wav, dtype="<i2", count=(pulse + 1) * FRAME, offset=44)
    pcm = prefix.astype("<f4")
    pcm /= np.float32(32768)
    masses = classify(pcm)
    require(
        type(masses) is tuple
        and len(masses) == 3
        and all(isinstance(x, (float, np.floating)) and 0 <= x <= 1 for x in masses),
        "wn2_masses",
    )
    on, off, reject = map(float, masses)
    require(on + off + reject <= 1, "wn2_masses")
    direction = None
    if max(on, off) >= 0.95:
        direction = "on" if on > off else "off"
    return [on, off, reject], direction


def _decision(root, case, row, classify):
    masses, model = _predict(root, case, row, classify)
    # A crossing during the wait (including its last frame) blocks the
    # opportunity, but cannot erase an already emittable pulse.
    emit = model is not None and row["when"] in ("none", "wait", "fire", "after")
    target = TARGETS[row["item"]] if row["category"] == "request" else "control"
    return row | dict(
        masses=masses,
        model=model,
        emit=emit,
        opportunity=emit and row["result"] == "opportunity",
        target=target,
    )


def _counts(rows):
    controls = [r for r in rows if r["target"] == "control"]
    published = sum(r["history"] == "published" for r in controls)
    return dict(
        total=len(rows),
        on=sum(r["model"] == "on" for r in rows),
        off=sum(r["model"] == "off" for r in rows),
        correct=sum(r["model"] == r["target"] for r in rows),
        correct_clear=sum(
            r["model"] == r["target"] and r["when"] == "none" for r in rows
        ),
        wrong_direction=sum(
            r["target"] in ("on", "off") and r["target"] != r["model"] for r in rows
        ),
        other_intent=sum(r["target"] == "other" for r in rows),
        controls=len(controls),
        control_new=len(controls) - published,
        control_published=published,
        by_history={h: sum(r["history"] == h for r in rows) for h in wn1.HISTORY},
        when=dict(Counter(r["when"] for r in rows)),
    )


def _group(rows):
    classified = [r for r in rows if r["masses"] is not None]
    models = [r for r in classified if r["model"] is not None]
    pulses = [r for r in models if r["emit"]]
    return dict(
        waves=len(rows),
        by_history={h: sum(r["history"] == h for r in rows) for h in wn1.HISTORY},
        no_vad=sum(r["pulse"] is None for r in rows),
        short_pulse=sum(
            r["pulse"] is not None and r["pulse"] >= r["frames"] for r in rows
        ),
        classified=len(classified),
        below_threshold=len(classified) - len(models),
        wn1_opportunities=sum(r["result"] == "opportunity" for r in rows),
        model=_counts(models),
        pulse=_counts(pulses),
        pulse_outcomes=dict(Counter(r["result"] for r in pulses)),
        opportunity=_counts([r for r in pulses if r["opportunity"]]),
    )


def _summarize(rows):
    requests = [r for r in rows if r["category"] == "request"]
    controls = [r for r in rows if r["category"] != "request"]
    missing = [r for r in requests if r["history"] != "published"]
    literal = [r for r in requests if r["item"] == 0]
    absent = _group([r for r in missing if r["item"] == 0])
    total = _group(rows)
    # Every control pulse counts, even for an already published wave.
    # Replica and streaming parity are separate checks by the caller.
    blockers = [
        key
        for key in ("wrong_direction", "other_intent", "controls")
        if total["pulse"][key]
    ]
    if not absent["opportunity"]["correct_clear"]:
        blockers.append("no_clear_missing_literal")
    return dict(
        discard=bool(blockers),
        blockers=blockers,
        all=total,
        categories={
            c: _group([r for r in rows if r["category"] == c]) for c in wn1.CATEGORIES
        },
        directions={
            d: _group([r for r in requests if r["target"] == d])
            for d in ("on", "off", "other")
        },
        controls=_group(controls),
        named_controls=_group(
            [r for r in controls if r["category"] in wn1.CATEGORIES[1:3]]
        ),
        unnamed_controls=_group(
            [r for r in controls if r["category"] in wn1.CATEGORIES[3:]]
        ),
        missing_requests=_group(missing),
        literal=_group(literal),
        missing_literal=absent,
        literal_grid=[
            {
                k: r[k]
                for k in (
                    "voice",
                    "profile",
                    "history",
                    "when",
                    "result",
                    "masses",
                    "model",
                    "emit",
                    "opportunity",
                )
            }
            for r in literal
        ],
        decisions_sha256=sha(
            encode(
                [
                    [r["masses"] is not None, r["model"], r["emit"], r["opportunity"]]
                    for r in rows
                ]
            )
        ),
        masses_sha256=sha(encode([r["masses"] for r in rows])),
    )


def run(root: Path, classify) -> dict:
    """Return aggregates and the 16 literal cells, never an action.

    Each group distinguishes thresholded model wins, emittable pulses and
    WN1 opportunities. Clear means no ordinary crossing in the whole wave.
    Control history describes publication, not the timing or audibility of
    a cancellation. This pass does not evaluate replica or block stability.
    """
    rows, cases, decisions = _verified(root)
    measured = [
        _decision(root, case, row, classify)
        for case, row in zip(cases, rows, strict=True)
    ]
    return dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        wn1_sha256=WN1_PIN,
        wn1_decisions_sha256=decisions,
        **_summarize(measured),
    )
