"""Q17. Authenticate TR1's synthetic banks and index their exact PCM intervals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

import aux_tempo
import aux_tempo_bind
import bridge_reserves as historical
import endpoint_reads
import experiment as exp
import literal_stages_score as literal
import modal_score
import pair_safety_inputs
import speaker_score
import transition_report as tr
from boundary_audit import read
from experiment import Invalid, require
from hybrid_run import encode, sha

SIZES = {"ks2": 216, "lq1": 288}
ARMS = ("cur", "h90")
FIELDS = ("id", "request", "expected", "text", "pair", "profile", "voice_index")


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Inputs:
    """The runner gives the engine PCM alone. Rows stay with the scorer."""

    pcm: tuple[np.ndarray, ...]
    keys: tuple[str, ...]
    rows: tuple[dict, ...]
    meta: dict


def _pins(suite: str) -> dict:
    spec, _ = aux_tempo.FIXTURES[suite]
    reader = historical.ks if suite == "ks2" else historical.lq
    pins = dict(
        manifest_sha256=spec.manifest,
        capture_sha256=spec.capture[1],
        capture_git=reader.PRODUCER,
        inputs_sha256=reader.INPUTS,
        reader_sha256=spec.seal,
        reader_git=spec.producer,
    )
    if suite == "lq1":
        pins["inventory_sha256"] = reader.PINS
    return pins


def _contract() -> str:
    # Bind the source tuple independently of the runner's Git revision.
    entries = [historical.ADAPTERS]
    for suite, n in SIZES.items():
        spec, folder = aux_tempo.FIXTURES[suite]
        entries.append(
            [suite, n, spec.bank, folder, spec.reader, spec.capture[0], _pins(suite)]
        )
    return sha(encode(entries))


PIN = "5dc32dc12e6eb852912eb46e883ae220c94a00a6996d32ae0bcd737ffe0772bf"


def _row(suite, case, events, slots, wave, signals, schedule):
    """Append first occurrences in whole, cur, h90 order for one waveform."""
    n = case["samples"]
    require(
        type(wave) is np.ndarray
        and wave.dtype == np.dtype("<f4")
        and wave.shape == (n,)
        and wave.flags.c_contiguous,
        "q17_wave",
    )
    shared = {}

    def index(start, end):
        require(
            type(start) is type(end) is int and 0 <= start < end <= n,
            "q17_bounds",
        )
        key = (start, end)
        if key not in shared:
            shared[key] = len(signals)
            # A view on a read-only ndarray backed by mutable storage could
            # still be made writable. Each crop owns only its interval bytes.
            signals.append(np.frombuffer(wave[start:end].tobytes(), dtype="<f4"))
        schedule.append((start, end, shared[key]))
        return shared[key]

    row = {name: case[name] for name in FIELDS}
    row.update(suite=suite, whole=index(0, n))
    for arm, event in zip(ARMS, events, strict=True):
        require(
            event["id"] == case["id"]
            and event["sha256"] == case["sha256"]
            and event["frames"] * 1280 == n,
            "q17_order",
        )
        entries = row[arm] = []
        for i, clip in enumerate(event["clips"]):
            obs = slots[arm][case["id"], i]
            require(
                type(clip["kind"]) is int
                and clip["kind"] in (1, 5)
                and type(clip["shadow"]) is str
                and obs["id"] == case["id"]
                and type(obs["clip"]) is int
                and obs["clip"] == i,
                "q17_publication",
            )
            pair_safety_inputs._read(event, i, obs)
            entries.append(
                dict(
                    index=index(clip["start"], clip["end"]),
                    kind=clip["kind"],
                    complete=literal._window(case, clip, set()) == "complete",
                    turbo=obs["reads"][0]["text"],
                    shadow=obs["shadow"],
                )
            )
    return row


def _summary(rows, signals):
    total = sum(len(r[a]) for r in rows for a in ARMS)
    return dict(
        rows=len(rows),
        requests=sum(r["request"] for r in rows),
        controls=sum(not r["request"] for r in rows),
        signals=len(signals),
        samples=sum(s.size for s in signals),
        publications=total,
        reused=total + len(rows) - len(signals),
        arms={
            arm: dict(
                publications=sum(len(r[arm]) for r in rows),
                complete=sum(c["complete"] for r in rows for c in r[arm]),
                multiple=sum(len(r[arm]) > 1 for r in rows),
                empty=sum(not r[arm] for r in rows),
            )
            for arm in ARMS
        },
    )


def _bank(root, suite, signals, rows, schedule):
    original, folder = aux_tempo.FIXTURES[suite]
    # TR1 sealed the earlier native adapter. As in BA9/BA10, verify that
    # exact ordered triple, the two traces and every underlying PCM frame.
    spec = replace(original, inputs=partial(historical.historical_inputs, suite=suite))
    cases, streams, columns = tr._frozen(root, spec)
    require(
        spec.bank == suite
        and len(cases) == SIZES[suite]
        and tuple(streams) == tuple(columns) == ARMS,
        "q17_grid",
    )
    (speaker_score if suite == "ks2" else modal_score)._grid(cases)
    slots = aux_tempo_bind._slots(streams, columns)
    start, first = len(rows), len(signals)
    for key, cur, h90 in zip(cases, streams["cur"], streams["h90"], strict=True):
        case = cases[key]
        # Reopen every signed WAV, including controls with no deliveries.
        wave = endpoint_reads.pcm(read(root / folder / (key + ".wav"), 2**20), case)
        rows.append(_row(suite, case, (cur, h90), slots, wave, signals, schedule))
    stats = _summary(rows[start:], signals[first:])
    require(
        stats["requests"] == stats["controls"] == SIZES[suite] // 2
        and all(stats["arms"][arm]["publications"] == len(slots[arm]) for arm in ARMS),
        "q17_population",
    )
    return dict(
        **_pins(suite), columns_sha256={a: sha(columns[a]) for a in ARMS}, **stats
    )


def load(root: Path) -> Inputs:
    """Return every sealed observation and isolated immutable engine input."""
    try:
        require(root == exp.outside(root) and root.is_dir(), "q17_root")
        require(
            tuple(aux_tempo.FIXTURES) == tuple(SIZES) and _contract() == PIN, "q17_pin"
        )
        signals, rows, schedule = [], [], []
        banks = {name: _bank(root, name, signals, rows, schedule) for name in SIZES}
        keys = tuple(sha(pcm) for pcm in signals)
        stats = _summary(rows, signals)
        require(
            len(rows) == len({r["id"] for r in rows}) == 504
            and len(schedule) == len(rows) + stats["publications"]
            and _contract() == PIN,
            "q17_population",
        )
        meta = dict(
            **stats,
            banks=banks,
            contract_sha256=PIN,
            capture_adapters=list(historical.ADAPTERS),
            pcm_sha256=sha(encode(keys)),
            rows_sha256=sha(encode(rows)),
            schedule_sha256=sha(encode(schedule)),
        )
        return Inputs(tuple(signals), keys, tuple(rows), meta)
    except (
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("q17_inputs") from None
