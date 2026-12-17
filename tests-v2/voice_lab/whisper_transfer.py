"""WLA-S. Paired lexical transfer on prevalidated SC2 labels and decodes only.

A phrase is the normalized *whole reference*, even on a partial publication.
A voice is the synthetic renderer, model and configured speaker, ignoring rate.
Neither label establishes independence or identifies people. Six cells partition
each bank. The pooled subsets overlap them and one another, as do the two
off subsets within requests. Only whole, cur and h90 are separate views.

An absent publication has no reading or WER. First means first even if partial.
All counts every contact, including repeats. Any-control counts each published
control once per arm. Flagged means any Q17 risk,
opposite direction, or supplemental plural warning in the same reading.
These are lexical warnings only. Gains and losses are paired separately.
The companion SC2 score covers historical Turbo.
"""

import measure
import polarity_corpus_text as recipe
import q17_score as q17
import spanish_adapter_inputs as inputs
import spanish_adapter_score as sc
from experiment import Invalid, require
from hybrid_run import encode, sha

# The two label grids bind voice indices, not the names behind those indices.
VOICE_MAP = "c918325ebb9daef5a7be2c47e806d30c6a392da8d565afc291939d1114f1bc93"
PHRASE = ("seen_phrase", "unseen_phrase")
VOICE = ("seen_voice", "other_speaker_seen_model", "unseen_model")
METHODS = ("base", "adapted")


def _reference():
    examples, _ = recipe.grid()
    ordered = sorted(examples, key=lambda e: e.key)
    require(
        len(ordered) == 2160
        and sha(encode([e.identity() for e in ordered])) == inputs.TRAIN_GRID,
        "wla_train_grid",
    )
    mapping = dict(
        training=[("piper", name, speaker) for name, speaker, _ in recipe.VOICES],
        **{k: inputs._voices(k) for k in inputs.SIZES},
    )
    require(sha(encode(mapping)) == VOICE_MAP, "wla_voice_map")
    return tuple(e.line.text for e in ordered), mapping


def _cell(row, voice, phrases, voices, models):
    phrase = tuple(measure.words(row["text"]))
    if voice in voices:
        status = "seen_voice"
    elif voice[:2] in models:
        status = "other_speaker_seen_model"
    else:
        status = "unseen_model"
    return ("seen_phrase" if phrase in phrases else "unseen_phrase", status)


def _risks(groups):
    """Compare unions per control; an ordinary/plural change need not add risk."""
    fields = (*sc.CONTROL, *sc.EXTRA, "exposed_either", "opposite_either", "flagged")

    def flags(group, method):
        found = set().union(*(read[method].flags for read in group))
        for plural, ordinary in sc.EXTRA.items():
            if plural in found or ordinary in found:
                found.add(ordinary + "_either")
        if found.intersection((*q17.RISKS, "opposite", *sc.EXTRA)):
            found.add("flagged")
        return found

    old, new = ([flags(g, m) for g in groups] for m in METHODS)
    return dict(
        n=len(groups),
        base=q17._counts(old, fields),
        adapted=q17._counts(new, fields),
        adapted_vs_base=q17._change(old, new, fields),
    )


def _group(waves, controls):
    whole = [w[1] for w in waves]
    out = dict(n=len(waves), whole=sc._paired(whole, METHODS))
    if controls:
        out["whole"]["any_control"] = _risks([[r] for r in whole])
    for arm in q17.ARMS:
        cuts = [w[2][arm] for w in waves if w[2][arm]]
        first = [g[0] for g in cuts]
        all_cuts = [c for g in cuts for c in g]
        entry = out[arm] = dict(
            published=len(cuts),
            missing=len(waves) - len(cuts),
            multiple=sum(len(g) > 1 for g in cuts),
            first_complete=sum(full for full, _ in first),
            all_complete=sum(full for full, _ in all_cuts),
            first=sc._paired([r for _, r in first], METHODS),
            all=sc._paired([r for _, r in all_cuts], METHODS),
        )
        if controls:
            entry["any_control"] = _risks([[r for _, r in g] for g in cuts])
    return out


def _summary(waves):
    # "off" includes local and explicit-room requests. "off_literal" uses
    # the fixed Q17/MA1 pair, not an ASR result or a choice of best clip.
    groups = {
        k: _group([w for w in waves if k in w[0]], k == "controls")
        for k in ("requests", "off", "off_literal", "controls")
    }
    require(
        groups["requests"]["n"] + groups["controls"]["n"] == len(waves)
        and groups["off_literal"]["n"] <= groups["off"]["n"] <= groups["requests"]["n"],
        "wla_groups",
    )
    return dict(waves=len(waves), **groups)


def _report(rows, base, adapted):
    inputs._check_rows(rows, len(base))
    texts, mapping = _reference()
    phrases = {tuple(measure.words(t)) for t in texts}
    voices = set(mapping["training"])
    models = {v[:2] for v in voices}
    banks, unseen_voice, unseen_model = {}, [], []
    start = 0
    for suite, waves in sc._waves(rows, base, adapted):
        data = rows[start : start + len(waves)]
        start += len(waves)
        cells = {(p, v): [] for p in PHRASE for v in VOICE}
        for row, (groups, entire, arms) in zip(data, waves, strict=True):
            voice = mapping[suite][row["voice_index"]]
            cell = _cell(row, voice, phrases, voices, models)
            if row["expected"] in ("off", "room_off"):
                groups.add("off")
            cells[cell].append((groups, entire, arms))
        overlap = inputs._comparisons(data, texts, suite)
        n = len(waves)
        require(
            n == inputs.SIZES[suite] == sum(map(len, cells.values()))
            and sum(len(cells[PHRASE[0], v]) for v in VOICE)
            == overlap["normalized_text"]["waves"]
            and sum(len(cells[p, VOICE[0]]) for p in PHRASE)
            == overlap["voice"]["waves"]
            and n - sum(len(cells[p, VOICE[2]]) for p in PHRASE)
            == overlap["model"]["waves"],
            "wla_partition",
        )
        banks[suite] = dict(
            overlap=overlap,
            counts={p: {v: len(cells[p, v]) for v in VOICE} for p in PHRASE},
            # Always report empty cells in counts; omit undefined breakdowns.
            strata={
                p: {v: _summary(cells[p, v]) for v in VOICE if cells[p, v]}
                for p in PHRASE
            },
        )
        for v in VOICE[1:]:
            unseen_voice.extend(cells[PHRASE[1], v])
        unseen_model.extend(cells[PHRASE[1], VOICE[2]])
    require(start == len(rows) and banks.keys() == inputs.SIZES.keys(), "wla_banks")
    return dict(
        waves=len(rows),
        signals=len(base),
        training=dict(
            rows=len(texts), normalized_phrases=len(phrases), voices=len(voices)
        ),
        banks=banks,
        unseen_phrase_and_voice=_summary(unseen_voice),
        unseen_phrase_and_model=_summary(unseen_model),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    )


def summarize(rows, base, adapted) -> dict:
    """The same three ordered tuples as spanish_adapter_score.summarize."""
    try:
        return _report(rows, base, adapted)
    except inputs.ERRORS:
        raise Invalid("wla_inputs") from None
