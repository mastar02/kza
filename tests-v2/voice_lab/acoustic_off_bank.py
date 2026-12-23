"""AP954. Sealed synthetic OFF training and BA1/BA14 transfer views in memory."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
import wave

import encoded_off as we
import experiment as exp
from experiment import Invalid, require
import function_journey as fj
import guard_pressure as gp
from hybrid_run import encode, sha
from name_cover import BANK_MIN, native_score
import off_contrast_bank as off_bank
import ssl_guard as guard
import template_prefix_run as banks


def _pcm(raw):
    require(type(raw) is bytes and len(raw) > 0 and len(raw) % 2 == 0, "ap954_pcm")
    return len(raw) // 2, sha(raw)


@dataclass(frozen=True, slots=True, repr=False)
class Bank:
    rows: list[dict]
    off: dict[str, bytes]
    cases: dict[str, dict]
    waves: dict[str, bytes]
    clips: dict[str, tuple[bytes, ...]]
    _intervals: tuple

    def binding(self) -> str:
        """Hash current ordered views and references. Reopen files via prepare()."""
        return sha(
            encode(
                dict(
                    schema="nexa-synthetic-ap954-v1",
                    we1=[
                        we.fa.MANIFEST,
                        we.fa.FREEZE,
                        we.fa.WEIGHTS,
                        we.RECEIPT,
                        we.READS,
                    ],
                    ba1=[fj.BANKS, banks.ba.journey.MATRIX],
                    ba14=[guard.live.PROOF, guard._DONE, gp.ORIGINAL, gp.CACHES],
                    rows=self.rows,
                    off=[(k, _pcm(v)) for k, v in self.off.items()],
                    cases=list(self.cases.items()),
                    waves=[(k, _pcm(v)) for k, v in self.waves.items()],
                    intervals=self._intervals,
                    clips=[
                        (k, [(i, _pcm(v)) for i, v in enumerate(group)])
                        for k, group in self.clips.items()
                    ],
                )
            )
        )


def _off(root):
    folder = root / "rc27off1" / "off-bank"
    pins, rows = we.inputs(folder, root / "rc27off1" / "off-rc27t1")
    cases = tuple(off_bank.grid())
    require(type(rows) is list and len(rows) == len(cases) == 960, "ap954_rows")
    off_bank.check_grid(pins)
    off, train, seen = {}, set(), set()
    for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
        k = case.key
        require(
            type(row) is dict
            and row.keys() == {"id", "wave", "turbo"}
            and row["id"] == k
            and type(row["turbo"]) is bool
            and row["wave"] == pins[k]
            and re.fullmatch("[0-9a-f]{64}", pins[k]),
            "ap954_row",
        )
        raw = off_bank.read(folder, case, pins)
        require(
            type(raw) is bytes
            and 0 < len(raw) <= 2 * 12 * we.HZ
            and len(raw) % (2 * off_bank.corpus.FRAME) == 0,
            "ap954_off_pcm",
        )
        if case.group == "removed_quote" and not case.target:
            prior = rows[i - 1]
            require(
                row["turbo"] == prior["turbo"] and raw == off[prior["id"]],
                "ap954_twin",
            )
        else:
            require(pins[k] not in seen, "ap954_duplicate")
            seen.add(pins[k])
        if case.split == "fit" and case.primary:
            train.add(raw)
        off[k] = raw
    require(
        len(train) == 408 and len(seen) == len(set(off.values())) == 940, "ap954_grid"
    )
    return rows, off, train


def _cut(event, raw, train):
    clips, intervals = [], []
    for i, clip in enumerate(event["clips"]):
        start, end = clip["start"], clip["end"]
        column = 0 if clip["kind"] == 1 else 1
        # GP789 records a native f32 score with a witness in the original
        # trace. This check does not localize the crossing or the verb.
        score = clip["score"]
        require(
            end % (gp.inputs.FRAME // 2) == 0
            and score == native_score(score)
            and score >= (gp.FLOOR[0] if column == 0 else BANK_MIN)
            and any(t[column] == score for t in event["trace"]),
            "ap954_clip",
        )
        pcm = raw[2 * start : 2 * end]
        require(len(pcm) == 2 * (end - start), "ap954_interval")
        require(pcm not in train, "ap954_clip_overlap")
        clips.append(pcm)
        intervals.append((i, start, end, clip["kind"], score))
    return tuple(clips), tuple(intervals)


def prepare(root: Path) -> Bank:
    """Reopen WE1 and KS826. Reject exact training PCM in either transfer view."""
    try:
        require(isinstance(root, Path) and root == exp.outside(root), "ap954_root")
        snapshots = guard.prepare(root).splits
        rows, off, train = _off(root)
        cases, waves = banks._waves(root, "ba1", False)
        require(
            len(cases) == banks._SIZES["ba1"]
            and list(cases) == list(waves)
            and [s for s, _ in snapshots] == list(gp.ORIGINAL),
            "ap954_population",
        )
        clips, intervals = {}, {}
        # GP789 visits guard before holdout. Match within each split, then
        # restore FJ1 order, including absent and repeated publications.
        for split, snapshot in snapshots:
            refs, run, pcm = json.loads(snapshot)
            events = run["original"]
            require(
                list(refs)
                == list(pcm)
                == [k for k, c in cases.items() if c["split"] == split],
                "ap954_order",
            )
            gp.inputs.validate_events(events, refs)
            for k, case in refs.items():
                raw = waves[k]
                require(
                    events[k]["id"] == case["id"] == k
                    and encode(case | fj._annotation(case)) == encode(cases[k])
                    and _pcm(raw) == (case["samples"], pcm[k]),
                    "ap954_identity",
                )
                require(raw not in train, "ap954_wave_overlap")
                clips[k], intervals[k] = _cut(events[k], raw, train)
        require(cases.keys() == clips.keys(), "ap954_missing")
        return Bank(
            rows,
            off,
            cases,
            waves,
            {k: clips[k] for k in cases},
            tuple((k, intervals[k]) for k in cases),
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        EOFError,
        OverflowError,
        wave.Error,
    ):
        raise Invalid("ap954_input") from None
