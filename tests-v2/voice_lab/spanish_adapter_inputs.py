"""SC2. Fixed synthetic VP1-D training and Q17 then MA1 evaluation inputs.

Wave and crop hashes refer to immutable F32LE. Check both original and padded
training intervals against every evaluation input. This cannot detect arbitrary
substrings or different renderings. Text counts use whole reference phrases.
Voice equality is a renderer, model and configured speaker, ignoring speed.
A shared model with a different speaker is reported separately. Neither count
establishes identity or independence of the underlying human recordings.
"""

from pathlib import Path

import numpy as np

import experiment as exp
import ma1_report
import ma1_reserve
import measure
import modal_reserve
import polarity_corpus as vp
import polarity_corpus_text as recipe
import q17_inputs as q
import speaker_reserve
import transition_report as tr
from boundary_audit import read
from experiment import Invalid, require
from hybrid_run import encode, sha

FRAME = 1280
PROTOCOL = "da35a4f5789678fe3b42d430d2bbe7bb1836322a66a3ff360bb090be9a6047ca"
BANK = "6663bd5f5043ffaf050cd002e91a1471e80526ca402b6bf8fd9e244d79b7070d"
TRAIN_GRID = "e690d125b0736a66138214a1739c5df6e5f135503363d6d92365b665a98cbaec"
# sha(encode([{suite, **q.FIELDS}, ...])) in KS2, LQ1, MA1 recipe order.
GRID = "03d2a162e66f0e32156e66ae94187419199f89be4e23a7d32633ecb7d4ad1a05"
CONTRACT = "37854afb2a76ddcf376fea43dc144645f5460170a66e193472822bc1b5b1ba8c"
SIZES = {"ks2": 216, "lq1": 288, "ma1": 640}
ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OverflowError,
)


def _root(root):
    require(root == exp.outside(root) and root.is_dir(), "sc2_root")
    require(exp.digest(exp.LAB / "SPANISH_ADAPTER.md") == PROTOCOL, "sc2_plan")


def _keys(pcm):
    require(
        type(pcm) is tuple
        and all(
            type(x) is np.ndarray
            and x.dtype == np.dtype("<f4")
            and x.ndim == 1
            and x.size
            and x.flags.c_contiguous
            and not x.flags.writeable
            and type(x.base) is bytes
            for x in pcm
        ),
        "sc2_pcm",
    )
    return tuple(map(sha, pcm))


def _padded(raw):
    n = len(raw) // 2
    pad = -n % FRAME
    x = np.zeros(n + pad, dtype="<f4")
    x[:n] = np.frombuffer(raw, dtype="<i2")
    x[:n] /= np.float32(32768)
    return np.frombuffer(x.tobytes(), dtype="<f4"), pad


def _train_meta(pcm, texts, reject, pads, keys):
    count = sum(x.size for x in pcm)
    return dict(
        protocol_sha256=PROTOCOL,
        bank_sha256=BANK,
        grid_sha256=TRAIN_GRID,
        rows=len(pcm),
        rejects=sum(reject),
        samples=count,
        original_samples=count - sum(pads),
        padded_rows=sum(p > 0 for p in pads),
        added_samples=sum(pads),
        padding_samples=pads,
        padding_sha256=sha(encode(pads)),
        text_sha256=sha(encode(texts)),
        reject_sha256=sha(encode(reject)),
        pcm_sha256=sha(encode(keys)),
    )


def training(root: Path):
    """Return PCM, exact accented scripts, rejection mask and input seals."""
    try:
        _root(root)
        examples, _ = recipe.grid()
        ordered = sorted(examples, key=lambda e: e.key)
        require(
            len(ordered) == 2160
            and sha(encode([e.identity() for e in ordered])) == TRAIN_GRID,
            "sc2_training_grid",
        )
        records, pcm, texts, reject, pads = [], [], [], [], []
        clips = vp.verified(root / "rc34vp1-training", BANK)
        for e, clip in zip(ordered, clips, strict=True):
            key, label, voice, phrase, raw = clip
            require(
                type(voice) is int
                and type(raw) is bytes
                and (key, label, voice, phrase)
                == (e.key, e.line.label, e.voice, e.line.phrase),
                "sc2_training_order",
            )
            records.append(vp.record(e, raw))
            signal, pad = _padded(raw)
            pcm.append(signal)
            pads.append(pad)
            texts.append(e.line.text)
            reject.append(label == "reject")
        vp.summary(records)  # Includes paired profile lengths and unique S16.
        keys = _keys(tuple(pcm))
        require(len(set(keys)) == 2160 and sum(reject) == 720, "sc2_training_count")
        meta = _train_meta(pcm, texts, reject, pads, keys)
        return tuple(pcm), tuple(texts), tuple(reject), meta
    except ERRORS:
        raise Invalid("sc2_training") from None


def _fixture():
    spec = ma1_report._fixture()
    import ma1_reads as reader

    adapters = reader.ks._cache_key(spec.manifest)["adapter"]
    source = [
        q.PIN,
        spec.name,
        spec.bank,
        spec.capture,
        spec.reader,
        spec.producer,
        spec.seal,
        spec.manifest,
        reader.PRODUCER,
        reader.INPUTS,
        reader.PINS,
        adapters,
    ]
    require(sha(encode(source)) == CONTRACT, "sc2_contract")
    return spec, dict(
        manifest_sha256=spec.manifest,
        capture_sha256=spec.capture[1],
        capture_git=reader.PRODUCER,
        inputs_sha256=reader.INPUTS,
        reader_sha256=spec.seal,
        reader_git=spec.producer,
        inventory_sha256=reader.PINS,
        capture_adapters=adapters,
    )


def _ordinals(rows, size):
    """Whole wave first, then distinct intervals in first-appearance order."""
    cursor = 0
    for r in rows:
        start = r["whole"]
        require(type(start) is int and start == cursor, "sc2_whole")
        cursor += 1
        shared = {}
        for arm in q.ARMS:
            for clip in r[arm]:
                i = clip["index"]
                require(
                    type(i) is int and start <= i <= cursor and i < size, "sc2_index"
                )
                if i == cursor:
                    cursor += 1
                identity = clip["complete"], clip["turbo"]
                require(shared.setdefault(i, identity) == identity, "sc2_shared")
    require(cursor == size, "sc2_unused")


def _ma1(root, spec, signals, schedule):
    cases, streams, columns = tr._frozen(root, spec)
    ma1_reserve.validate_grid(cases)
    slots = q.aux_tempo_bind._slots(streams, columns)
    first = len(signals)
    rows = []
    for key, cur, h90 in zip(cases, streams["cur"], streams["h90"], strict=True):
        case = cases[key]
        raw = read(root / "ma1-bank-a" / (key + ".wav"), 2**20)
        wave = q.endpoint_reads.pcm(raw, case)
        rows.append(q._row("ma1", case, (cur, h90), slots, wave, signals, schedule))
    stats = q._summary(rows, signals[first:])
    require(
        stats["requests"] == stats["controls"] == 320
        and len(schedule) == len(rows) + stats["publications"]
        and all(stats["arms"][a]["publications"] == len(slots[a]) for a in q.ARMS),
        "sc2_population",
    )
    return tuple(rows), dict(
        **stats, columns_sha256={a: sha(columns[a]) for a in q.ARMS}
    )


def _check_rows(rows, size):
    labels = [{k: r[k] for k in ("suite", *q.FIELDS)} for r in rows]
    require(
        len(rows) == len({r["id"] for r in rows}) == 1144
        and sha(encode(labels)) == GRID,
        "sc2_labels",
    )
    _ordinals(rows, size)


def evaluation(root: Path) -> q.Inputs:
    """Retain Q17 ordinals. MA1 starts at len(Q17.pcm), not len(Q17.rows)."""
    try:
        _root(root)
        spec, origins = _fixture()
        base = q.load(root)
        require(
            base.meta["contract_sha256"] == q.PIN
            and tuple(base.meta["banks"]) == tuple(q.SIZES)
            and len(base.rows) == 504
            and base.keys == _keys(base.pcm)
            and base.meta["pcm_sha256"] == sha(encode(base.keys))
            and base.meta["rows_sha256"] == sha(encode(base.rows)),
            "sc2_q17",
        )
        signals, schedule = list(base.pcm), []
        extra, stats = _ma1(root, spec, signals, schedule)
        rows = base.rows + extra
        _check_rows(rows, len(signals))
        keys = base.keys + _keys(tuple(signals[len(base.pcm) :]))
        # Q17 exposes a schedule digest, not its interval table. Commit to
        # both schedule digests without claiming a concatenated raw digest.
        parts = dict(q17=base.meta["schedule_sha256"], ma1=sha(encode(schedule)))
        meta = dict(
            **q._summary(rows, signals),
            banks=base.meta["banks"] | {"ma1": origins | stats},
            protocol_sha256=PROTOCOL,
            contract_sha256=CONTRACT,
            grid_sha256=GRID,
            q17_contract_sha256=q.PIN,
            q17_capture_adapters=base.meta["capture_adapters"],
            pcm_sha256=sha(encode(keys)),
            rows_sha256=sha(encode(rows)),
            schedule_parts_sha256=parts,
            schedule_sha256=sha(encode(parts)),
        )
        return q.Inputs(tuple(signals), keys, rows, meta)
    except ERRORS:
        raise Invalid("sc2_evaluation") from None


def _voices(suite):
    if suite == "ks2":
        return [("kokoro", name, 0) for name in speaker_reserve.VOICES]
    if suite == "ma1":
        return [("mac", name, 0) for name, _ in ma1_reserve.VOICES]
    require(suite == "lq1", "sc2_voice")
    return [("piper", name, speaker) for name, speaker, _ in modal_reserve.VOICES]


def _comparisons(rows, texts, suite):
    def words(t):
        return tuple(measure.words(t))

    def count(train, test):
        hits = [x for x in test if x in train]
        return dict(distinct=len(set(hits)), waves=len(hits))

    training_voices = {("piper", v, i) for v, i, _ in recipe.VOICES}
    configured = _voices(suite)
    voices = [configured[r["voice_index"]] for r in rows]
    return dict(
        waves=len(rows),
        text=count(set(texts), (r["text"] for r in rows)),
        normalized_text=count(set(map(words, texts)), (words(r["text"]) for r in rows)),
        voice=count(training_voices, voices),
        model=count({v[:2] for v in training_voices}, (v[:2] for v in voices)),
    )


def overlaps(training, evaluation):
    """Count overlaps per bank. The caller must stop if either PCM view leaks."""
    try:
        pcm, texts, reject, meta = training
        pads = meta["padding_samples"]
        keys = _keys(pcm)
        require(
            len(keys) == len(texts) == len(reject) == len(pads) == 2160
            and type(texts) is type(reject) is tuple
            and all(type(v) is bool for v in reject)
            and encode(meta) == encode(_train_meta(pcm, texts, reject, pads, keys))
            and all(
                type(p) is int
                and 0 <= p < FRAME
                and x.size % FRAME == 0
                and vp.LOW <= x.size - p <= vp.HIGH
                and not x[x.size - p :].any()
                for x, p in zip(pcm, pads, strict=True)
            ),
            "sc2_training_seal",
        )
        require(
            type(evaluation) is q.Inputs
            and evaluation.meta["contract_sha256"] == CONTRACT
            and evaluation.meta["protocol_sha256"] == PROTOCOL
            and evaluation.keys == _keys(evaluation.pcm)
            and evaluation.meta["pcm_sha256"] == sha(encode(evaluation.keys))
            and evaluation.meta["rows_sha256"] == sha(encode(evaluation.rows))
            and evaluation.meta["grid_sha256"] == GRID,
            "sc2_evaluation_seal",
        )
        _check_rows(evaluation.rows, len(evaluation.keys))
        train = set(keys)
        train.update(sha(x[:-p]) for x, p in zip(pcm, pads, strict=True) if p)
        require(train.isdisjoint(evaluation.keys), "sc2_pcm_overlap")
        banks = {}
        for suite, n in SIZES.items():
            rows = [r for r in evaluation.rows if r["suite"] == suite]
            require(len(rows) == n, "sc2_overlap_count")
            banks[suite] = _comparisons(rows, texts, suite)
        return dict(
            pcm=0, training=len(keys), evaluation=len(evaluation.keys), banks=banks
        )
    except ERRORS:
        raise Invalid("sc2_overlaps") from None
