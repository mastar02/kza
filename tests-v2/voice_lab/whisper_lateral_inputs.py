"""WLA3. Authenticate the GR5 interval catalog and recover synthetic BA15 PCM."""

from __future__ import annotations

import json
from pathlib import Path
import wave

import numpy as np

import granite_inputs as gr
from experiment import Invalid, require
from hybrid_run import encode, sha

_ERRORS = (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError)


def _interval(case, start, end):
    require(
        type(start) is type(end) is int
        and 0 <= start < end <= case["samples"]
        and start % gr.cpu.STEP == end % gr.cpu.STEP == 0,
        "wla3_bounds",
    )


def catalog(bank: gr.Bank) -> bytes:
    """Rebuild GR5's first-occurrence order in memory in the producer process."""
    try:
        cases, runs, _ = bank.batch
        require(
            len(cases) == gr.inputs.CASES
            and tuple(runs) == tuple(bank.slots) == gr.reads.ARMS
            and all(tuple(events) == tuple(cases) for events in runs.values())
            and len(bank.pcm) == len(bank.keys) == len(set(bank.keys)) == gr.COUNT,
            "wla3_population",
        )
        intervals = {}
        for k, case in cases.items():
            for arm, events in runs.items():
                event = events[k]
                clips = event["clips"]
                slots = bank.slots[arm]
                require(
                    k == case["id"] == event["id"]
                    and event["sha256"] == case["sha256"]
                    and type(clips) is list
                    and len(clips) <= 1
                    and (k in slots) == bool(clips),
                    "wla3_event",
                )
                if not clips:
                    continue
                a, b = clips[0]["start"], clips[0]["end"]
                _interval(case, a, b)
                i = intervals.setdefault((k, a, b), len(intervals))
                require(type(slots[k]) is int and slots[k] == i, "wla3_slot")
        require(
            len(intervals) == gr.COUNT
            and all(s.keys() <= cases.keys() for s in bank.slots.values()),
            "wla3_coverage",
        )
        rows = []
        for (k, a, b), i in intervals.items():
            x = bank.pcm[i]
            require(
                type(x) is np.ndarray
                and x.dtype == np.dtype("<f4")
                and x.shape == (b - a,)
                and x.flags.c_contiguous
                and sha(x) == bank.keys[i],
                "wla3_pcm",
            )
            rows.append([k, a, b, bank.keys[i]])
        raw = encode(rows)
        require(sha(raw) == gr.INTERVALS, "wla3_intervals")
        return raw
    except _ERRORS:
        raise Invalid("wla3_bank") from None


def _training(root):
    # Only the computing process needs the two training inventories. Neither
    # encoder caches nor any other evaluation set belongs to this comparison.
    import whisper_contrast_cache as w

    pcm, texts, reject, meta = w.data.training(root)
    pads = meta["padding_samples"]
    original, keys = w._unique(pcm, pads)
    require(
        len(pcm) == w.base.LEARN
        and sha(encode(meta)) == w.base.TRAIN
        and encode(w.data._train_meta(pcm, texts, reject, pads, keys)) == encode(meta),
        "wla3_original",
    )
    del pcm
    rows = w._pair(root)
    signals, pads = map(tuple, zip(*(w.data._padded(raw) for _, raw in rows)))
    extra = tuple(e.line.text for e, _ in rows)
    mask = tuple(e.line.label == "reject" for e, _ in rows)
    added, keys = w._unique(signals, pads)
    require(
        original.isdisjoint(added)
        and sha(encode(keys)) == w.SIGNALS
        and sha(encode(pads)) == w.PADDING
        and sha(encode((texts + extra, reject + mask))) == w.fit.TRAINING
        and w.bank.text.VOICES == w.data.recipe.VOICES,
        "wla3_contrast",
    )
    voices = {(v, i) for v, i, _ in w.data.recipe.VOICES}
    return (original, texts), (added, extra), voices


def _overlap(cases, rows, waves, keys, training):
    import measure

    (first, texts), (added, extra), voices = training
    clips = [r[0] for r in rows]

    def count(values, known):
        hits = {k for k, v in values.items() if v in known}
        return dict(
            distinct=len({values[k] for k in hits}),
            waves=len(hits),
            clips=sum(k in hits for k in clips),
        )

    def words(text):
        return tuple(measure.words(text))

    # The configured foreground voice is (Piper model, speaker), regardless
    # of speed. A shared model alone does not identify a shared speaker.
    voice = {k: (c["voice"], c["speaker"]) for k, c in cases.items()}
    phrases = {k: words(c["text"]) for k, c in cases.items()}

    def against(signals, scripts):
        return dict(
            training=len(scripts),
            wave_pcm=sum(x in signals for x in waves),
            clip_pcm=sum(x in signals for x in keys),
            normalized_text=count(phrases, set(map(words, scripts))),
            voice=count(voice, voices),
            model=count({k: v[0] for k, v in voice.items()}, {v for v, _ in voices}),
        )

    return dict(
        waves=len(waves),
        clips=len(keys),
        wla1=against(first, texts),
        wla2_extra=against(added, extra),
        wla2=against(first | added, texts + extra),
    )


def restore(root: Path, raw: bytes) -> tuple[list, list, dict]:
    """Rebuild ordered, immutable f32 views. Count both raw and padded matches."""
    require(type(raw) is bytes and sha(raw) == gr.INTERVALS, "wla3_intervals")
    try:
        rows = json.loads(raw)
        require(
            type(rows) is list and len(rows) == gr.COUNT and encode(rows) == raw,
            "wla3_encoding",
        )
        cases = gr.inputs._cases(root)  # Sealed BA15 manifest and both full replicas.
        pcm, keys, waves = [], [], []
        for k, case in cases.items():
            name = k + ".wav"
            data = gr.stage.locked(root / gr.inputs.BANK / name, case["sha256"])
            require(
                data == gr.stage.locked(root / "ba15-bank-b" / name, case["sha256"]),
                "wla3_replica",
            )
            signal = gr.ep.pcm(data, case)
            waves.append(sha(signal))
            while len(keys) < len(rows) and rows[len(keys)][0] == k:
                _, a, b, digest = rows[len(keys)]
                _interval(case, a, b)
                x = np.frombuffer(signal[a:b].tobytes(), dtype="<f4")
                require(sha(x) == digest, "wla3_slice")
                pcm.append(x)
                keys.append(digest)
        require(
            len(waves) == gr.inputs.CASES and len(keys) == len(set(keys)) == gr.COUNT,
            "wla3_coverage",
        )
        return pcm, keys, _overlap(cases, rows, waves, keys, _training(root))
    except _ERRORS + (OSError, EOFError, RecursionError, wave.Error):
        raise Invalid("wla3_inputs") from None
