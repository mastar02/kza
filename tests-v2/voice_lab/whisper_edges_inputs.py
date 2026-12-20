"""WLA6-I. First unpadded edges from two frozen, synthetic capture banks.

Only the immutable f32le arrays go to a reader. Layout uses half-open sample
coordinates, with no native closure claim. The causal profiles retain their
own closure, including an open first interval even if a later one closed.
The two syntheses of VD54 must agree. They count once, including four holes.

Overlap indices are zero-based positions within each bank, never script IDs.
References include failed syntheses. A PCM hit is an exact match to either
the raw or right-padded training signal, not a substring or a similarity.
BA1 and both training sets use Piper. Model and (model, speaker) compare
their foreground configurations ignoring tempo. VD54 uses VoiceDesign, not
a Piper speaker. No count establishes identity, independence, or authority.
"""

from pathlib import Path
import re

import numpy as np

import causal_inputs as design
import causal_voice as voice
import delivery_reads as native
from delivery_replay import LEDGER
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import profile_stage as stage
import transfer_pass as transfer
from voice_design_capture import BAD
import voice_design_journey as journey
import voice_design_pass as vd
from whisper_lateral_inputs import _training

VD54 = "9908780ef5535ed6791649f493ce72c5b9ce37dd634156e00574f423ba412f39"
VIEWS = ("native", "short", "pause")
MAX_INPUTS = 4279


def _ba1(root):
    # _rebuild authenticates the FT57-B producer separately from today's
    # checkout. _inventory rebuilds all 16 FJ2 batches and checks the baseline.
    source = transfer._source()
    cases, pcm, columns = transfer._rebuild(root, source)
    original, orders, ledger = native._inventory(root)
    require(
        len(cases) == 1204
        and encode(list(cases.items())) == encode(list(original.items()))
        and list(ledger) == list(cases)
        and sha(encode(ledger)) == LEDGER
        and sum(e is not None for e in ledger.values()) == 312
        and tuple(columns) == VIEWS[1:],
        "wla6_ba1",
    )
    for case, entry, short, pause in zip(
        cases.values(), ledger.values(), columns["short"], columns["pause"], strict=True
    ):
        delivery = []
        if entry is not None:
            delivery.append(
                dict(
                    start=entry["begin"],
                    end=entry["end"],
                    key=entry["key"],
                    closed=None,
                )
            )
        yield (
            case,
            transfer.bank._wave(root, case),
            ((delivery, orders), (short, pcm), (pause, pcm)),
        )
    require(transfer._source() == source, "wla6_ba1_drift")


def _resources(source):
    # Compare every source hash, preserving the original git in the sealed
    # index. The verifier can have another HEAD, never a different recipe.
    base = dict(source["base"])
    require(re.fullmatch("[0-9a-f]{40}", base.pop("git")), "wla6_git")
    return dict(source, base=base)


def _vd54(root):
    folder = root / design.FOLDER
    stage.private(folder, folder=True)
    index = stage.record(stage.locked(folder / design.INDEX, VD54), "wla6_index")
    current = design._source()
    source = index["source"]
    require(encode(_resources(current)) == encode(_resources(source)), "wla6_source")
    pin = index["files"]["scores.json"]
    require(type(pin) is str and vd.PINS.fullmatch(pin), "wla6_scores")
    scores = stage.record(stage.locked(folder / "scores.json", pin), "wla6_values")[
        "scores"
    ]
    inv = design._load(root)
    journey._blocks(inv.slots)
    pcm, columns = design.views(inv, scores)
    # Rebuild *all* FT56-V bytes, including late intervals and padded views.
    # No alternative path to a live VAD if the receipt is missing or stale.
    files = design._files(inv, scores, columns, pcm, source)
    vd._verify(folder, VD54, files)
    first = [parts[0]["key"] if parts else None for parts in columns["native"]]
    require(
        first == inv.views["a"] == inv.views["b"]
        and inv.proof["variants_match"] is True
        and len({k for k in first[:240] if k})
        == sum(k is not None for k in first[:240])
        == 198
        and all(encode(v[:240]) == encode(v[240:]) for v in columns.values()),
        "wla6_native",
    )
    for i, (case, _, _, wave, _) in enumerate(inv.slots[:240]):
        yield case, wave, tuple((columns[name][i], pcm) for name in VIEWS)
    require(design._source() == current, "wla6_vd54_drift")


def _first(pcm, wave, name, parts, source):
    if wave is None:
        require(parts is None, "wla6_hole")
        return None
    require(type(parts) is list, "wla6_segments")
    if not parts:
        return None
    part = parts[0]
    require(
        type(part) is dict and part.keys() == {"start", "end", "key", "closed"},
        "wla6_shape",
    )
    a, b, key, closed = (part[k] for k in ("start", "end", "key", "closed"))
    # The native duration cap can shorten a final frame in VD54.
    require(
        type(a) is type(b) is int
        and 0 <= a < b <= wave.size
        and a % voice.FRAME == 0
        and b - a <= vd.CAPTURE_LIMIT
        and type(key) is str
        and vd.PINS.fullmatch(key)
        and (type(closed) is bool or (name == "native" and closed is None))
        and (
            (b % voice.FRAME == 0 or b - a == vd.CAPTURE_LIMIT or b == wave.size)
            if name == "native"
            else b % voice.FRAME == 0 and b - a <= voice._LIMIT * voice.FRAME
        ),
        "wla6_span",
    )
    x = source[key]
    raw = wave[a:b].tobytes()
    require(
        type(x) is np.ndarray
        and x.dtype.str == "<f4"
        and x.dtype.metadata is None
        and x.shape == (b - a,)
        and x.flags.c_contiguous
        and not x.flags.writeable
        and x.tobytes() == raw
        and sha(raw) == key,
        "wla6_pcm",
    )
    if key not in pcm:
        pcm[key] = np.frombuffer(raw, dtype="<f4")
    else:
        require(pcm[key].tobytes() == raw, "wla6_collision")
    return dict(key=key, start=a, end=b, closed=None if name == "native" else closed)


def _hits(values, known):
    positions = [i for i, x in enumerate(values) if x in known]
    return dict(
        count=len(positions),
        distinct=len({values[i] for i in positions}),
        positions=positions,
    )


def _overlap(bank, cases, waves, layout, training):
    (first, texts), (extra, more), voices = training
    require(
        len(texts) == len(more) == 2160
        and first.isdisjoint(extra)
        and all(type(h) is str and vd.PINS.fullmatch(h) for h in first | extra)
        and all(2160 <= len(s) <= 4320 for s in (first, extra))
        and len(voices) == 3,
        "wla6_training",
    )
    clips = {v: [row[v]["key"] if row[v] else None for row in layout] for v in VIEWS}
    phrases = [tuple(measure.words(c["text"])) for c in cases]
    piper = bank == "ba1"
    models = [c["voice"] if piper else None for c in cases]
    speakers = [(c["voice"], c["speaker"]) if piper else None for c in cases]

    def against(signals, scripts):
        return dict(
            training=len(scripts),
            wave_pcm=_hits(waves, signals),
            clip_pcm={v: _hits(col, signals) for v, col in clips.items()},
            normalized_text=_hits(phrases, {tuple(measure.words(x)) for x in scripts}),
        )

    return dict(
        scheduled=len(cases),
        missing_positions=[i for i, x in enumerate(waves) if x is None],
        present={v: sum(k is not None for k in col) for v, col in clips.items()},
        same_generator=len(cases) if piper else 0,
        model=_hits(models, {v for v, _ in voices}),
        voice=_hits(speakers, voices),
        wla1=against(first, texts),
        wla2_extra=against(extra, more),
        wla2=against(first | extra, texts + more),
    )


def load(root: Path):
    """Return (distinct PCM in first-use order, 1204+240 rows, overlap counts)."""
    require(isinstance(root, Path), "wla6_root")
    stage.private(root, folder=True)
    try:
        training = _training(root)
        pcm, layout, overlap = {}, {}, {}
        for bank, read, size in (("ba1", _ba1, 1204), ("vd54", _vd54, 240)):
            rows, cases, waves = [], [], []
            for case, wave, views in read(root):
                if wave is not None:
                    voice._validate(wave)
                    require(not wave.flags.writeable, "wla6_wave")
                waves.append(sha(wave) if wave is not None else None)
                cases.append(case)
                rows.append(
                    {
                        name: _first(pcm, wave, name, parts, source)
                        for name, (parts, source) in zip(VIEWS, views, strict=True)
                    }
                )
            require(len(rows) == size, "wla6_population")
            layout[bank] = rows
            overlap[bank] = _overlap(bank, cases, waves, rows, training)
        require(1 <= len(pcm) <= MAX_INPUTS, "wla6_count")
        return pcm, layout, overlap
    except (OSError, *BAD):
        raise Invalid("wla6_inputs") from None
