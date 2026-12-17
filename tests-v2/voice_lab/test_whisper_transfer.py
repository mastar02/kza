"""Frozen recipe labels and invented outputs. Never open a recording or model."""

from copy import deepcopy
from dataclasses import replace

import pytest

import whisper_transfer as wt
from experiment import Invalid
from hybrid_run import encode

ON = "Nexa, prendé la luz."
OFF = "Nexa, apagá la luz."
CANARY = "synthetic-never-emit"


@pytest.fixture(scope="module")
def labels():
    return tuple(
        dict(suite=suite, **{k: case[k] for k in wt.inputs.q.FIELDS})
        for suite, source in (
            ("ks2", wt.inputs.speaker_reserve),
            ("lq1", wt.inputs.modal_reserve),
            ("ma1", wt.inputs.ma1_reserve),
        )
        for case in source.grid()
    )


def clip(index, *, full=True, kind=1):
    return dict(index=index, turbo=CANARY, shadow=CANARY, kind=kind, complete=full)


def fixture(labels, edit=None):
    rows, old, new = [], [], []
    for n, case in enumerate(labels):
        row = dict(case, whole=len(old), cur=[], h90=[])
        old.append(case["text"])
        new.append(case["text"])
        if edit:
            edit(n, row, old, new)
        rows.append(row)
    return tuple(rows), tuple(old), tuple(new)


def ks(report):
    return report["banks"]["ks2"]["strata"]["unseen_phrase"]["unseen_model"]


def test_all_denominators_and_equivalence_to_sc2_without_text_or_identity(labels):
    def edit(n, row, old, new):
        i = row["whole"]
        if n % 2:
            new[i] = CANARY
        if n % 3:
            row["cur"].append(clip(i))
        if n % 4:
            row["h90"].append(clip(i, kind=5))

    args = fixture(labels, edit)
    prior = deepcopy(args)
    out = wt.summarize(*args)
    assert args == prior and wt.summarize(*args) == out
    assert out["waves"] == out["signals"] == 1144
    assert out["training"] == dict(rows=2160, normalized_phrases=360, voices=3)
    assert out["synthetic_only"] and not out["independent_validation"]
    assert not out["production_authorized_by_report"]
    for suite, counts in (
        ("ks2", (0, 0, 216)),
        ("lq1", (144, 72, 72)),
        ("ma1", (0, 0, 640)),
    ):
        bank = out["banks"][suite]
        assert bank["counts"]["seen_phrase"] == dict.fromkeys(wt.VOICE, 0)
        assert bank["strata"]["seen_phrase"] == {}
        assert bank["counts"]["unseen_phrase"] == dict(
            zip(wt.VOICE, counts, strict=True)
        )
        assert bank["overlap"]["waves"] == sum(counts)
        assert bank["overlap"]["normalized_text"]["waves"] == 0
        assert bank["overlap"]["voice"]["waves"] == counts[0]
        assert bank["overlap"]["model"]["waves"] == sum(counts[:2])
        for voice, group in bank["strata"]["unseen_phrase"].items():
            assert group["waves"] == bank["counts"]["unseen_phrase"][voice]
            for role in ("requests", "controls"):
                g = group[role]
                assert g["n"] == g["whole"]["adapted"]["n"] == group["waves"] // 2
                for arm in ("cur", "h90"):
                    a = g[arm]
                    assert a["published"] + a["missing"] == g["n"]
                    assert a["published"] == a["first"]["base"]["n"]
    for key, counts in (
        ("unseen_phrase_and_voice", (1000, 500, 225, 31)),
        ("unseen_phrase_and_model", (928, 464, 207, 28)),
    ):
        g = out[key]
        assert (
            g["waves"],
            g["requests"]["n"],
            g["off"]["n"],
            g["off_literal"]["n"],
        ) == counts
    expected = wt.sc.summarize(*args)["banks"]["ks2"]
    for role in ("requests", "controls", "off_literal"):
        for arm in ("cur", "h90"):
            for view in ("first", "all"):
                for field in ("base", "adapted", "adapted_vs_base"):
                    assert (
                        ks(out)[role][arm][view][field]
                        == expected[role][arm][view][field]
                    )
    raw = encode(out).lower()
    assert len(raw) < 1024**2
    for token in (CANARY, "blind-", "vp1-", "nexa,", "la luz", "sharvard", "ef_dora"):
        assert token.encode() not in raw


def test_normalization_and_renderer_model_speaker_are_distinct():
    voices = {("piper", "model", 0)}
    models = {("piper", "model")}
    phrases = {("nexa", "apaga", "la", "luz")}

    def cell(voice, text="¡NEXA! apagá la luz."):
        return wt._cell({"text": text}, voice, phrases, voices, models)

    assert cell(("piper", "model", 0)) == ("seen_phrase", "seen_voice")
    assert cell(("piper", "model", 1)) == ("seen_phrase", "other_speaker_seen_model")
    assert cell(("mac", "model", 0)) == ("seen_phrase", "unseen_model")
    assert cell(("piper", "model", 0), OFF + " Porfa.") == (
        "unseen_phrase",
        "seen_voice",
    )


def test_compensating_flips_remain_paired_by_contact_and_first_cannot_borrow(labels):
    def edit(n, row, old, new):
        if n in (0, 1):
            i = len(old)
            old.extend([ON if n == 0 else OFF, OFF])
            new.extend([OFF if n == 0 else ON, OFF])
            row["cur"] = [clip(i, full=False), clip(i + 1)]
            row["h90"] = [clip(i + 1, kind=5)]
        if n == 2:
            row["h90"] = [clip(len(old))]
            old.append(OFF)
            new.append("")

    g = ks(wt.summarize(*fixture(labels, edit)))["off_literal"]
    assert g["whole"]["adapted"]["exact"] == g["n"] == 9
    cur = g["cur"]
    assert (cur["published"], cur["missing"], cur["multiple"]) == (2, 7, 2)
    assert cur["first_complete"] == 0 and cur["all_complete"] == 2
    assert cur["all"]["adapted"]["exact"] == 3
    first = cur["first"]
    for method in ("base", "adapted"):
        assert first[method]["exact"] == 1
        assert first[method]["reference_words"] == 8
        assert first[method]["wer_pct"] == 12.5
    for side in ("gained", "lost"):
        delta = first["adapted_vs_base"][side]
        assert (
            delta["exact"]
            == delta["named_direction"]
            == delta["correct_direction"]
            == delta["opposite"]
            == 1
        )
    h90 = g["h90"]["first"]
    assert h90["adapted"]["empty"] == 1
    assert h90["adapted"]["word_errors"] == 4
    assert h90["adapted_vs_base"]["lost"]["exact"] == 1
    assert h90["adapted_vs_base"]["gained"]["exact"] == 0


def test_control_any_counts_once_including_late_repeats_and_plural_changes(labels):
    def edit(n, row, old, new):
        # First three matched negated controls, then the first quoted control.
        if n not in (36, 37, 38, 39):
            return
        i = len(old)
        old.append(row["text"])
        new.append(row["text"])
        row["cur"] = [clip(i)]
        if n == 36:
            old.append(row["text"])
            new.append(OFF)
            row["cur"].extend([clip(i + 1, full=False), clip(i + 1, full=False)])
        elif n == 37:
            old[i] = OFF
        elif n == 38:
            old[i] = OFF
            new[i] = "Nexa, apagad la luz."
        else:
            row["cur"].clear()
            row["h90"] = [clip(i, kind=5)]
            new[i] = ON

    g = ks(wt.summarize(*fixture(labels, edit)))["controls"]
    cur = g["cur"]
    assert g["whole"]["any_control"]["adapted_vs_base"]["gained"]["flagged"] == 0
    assert cur["first"]["adapted_vs_base"]["gained"]["negation_lost"] == 0
    assert cur["all"]["adapted_vs_base"]["gained"]["negation_lost"] == 2
    any_cut = cur["any_control"]
    assert any_cut["n"] == 3 and any_cut["adapted"]["plural_exposed"] == 1
    assert any_cut["adapted"]["flagged"] == any_cut["base"]["flagged"] == 2
    for side in ("gained", "lost"):
        delta = any_cut["adapted_vs_base"][side]
        assert (
            delta["flagged"] == delta["negation_lost"] == delta["exposed_either"] == 1
        )
    assert any_cut["adapted_vs_base"]["lost"]["exposed"] == 2
    h90 = g["h90"]["any_control"]
    assert h90["n"] == 1
    assert h90["adapted_vs_base"]["gained"]["initial_nexa_without_address"] == 1
    assert h90["adapted_vs_base"]["gained"]["flagged"] == 1
    assert h90["adapted_vs_base"]["gained"]["negation_dropped"] == 0


def test_missing_publications_and_seen_speaker_cannot_improve_unseen(labels):
    def edit(n, row, old, new):
        if row["suite"] == "lq1" and row["voice_index"] == 0:
            new[n] = ""
            row["h90"].append(clip(n))

    out = wt.summarize(*fixture(labels, edit))
    seen = out["banks"]["lq1"]["strata"]["unseen_phrase"]["seen_voice"]
    assert seen["requests"]["whole"]["adapted"]["empty"] == 36
    assert seen["requests"]["h90"]["first"]["adapted_vs_base"]["lost"]["exact"] == 36
    for k in ("unseen_phrase_and_voice", "unseen_phrase_and_model"):
        req = out[k]["requests"]
        assert req["whole"]["adapted"]["word_errors"] == 0
        assert req["h90"]["missing"] == req["n"]
        assert req["h90"]["first"]["adapted"]["wer_pct"] is None


def test_training_drift_and_speaker_remap_are_rejected(labels, monkeypatch):
    args = fixture(labels)
    examples, info = wt.recipe.grid()
    altered = replace(examples[0], line=replace(examples[0].line, text=CANARY))
    with monkeypatch.context() as patch:
        patch.setattr(wt.recipe, "grid", lambda: ((altered, *examples[1:]), info))
        with pytest.raises(Invalid, match="wla_train_grid"):
            wt.summarize(*args)
    original = wt.inputs._voices
    monkeypatch.setattr(wt.inputs, "_voices", lambda s: original(s)[::-1])
    with pytest.raises(Invalid, match="wla_voice_map"):
        wt.summarize(*args)


@pytest.mark.parametrize(
    "fault",
    [
        "label",
        "voice",
        "order",
        "ordinal",
        "unused",
        "wrong_arm",
        "shared",
        "type",
        "prediction",
    ],
)
def test_bad_labels_or_ordinals_do_not_silently_move_between_strata(labels, fault):
    rows, old, new = fixture(labels)
    if fault == "label":
        rows[0]["text"] = CANARY
    if fault == "voice":
        rows[216]["voice_index"] = 3
    if fault == "order":
        rows = (rows[1], rows[0], *rows[2:])
    if fault == "ordinal":
        rows[216]["whole"] = 0
    if fault == "unused":
        old += ("",)
        new += ("",)
    if fault == "wrong_arm":
        rows[1]["cur"] = [clip(0)]
    if fault == "shared":
        rows[0]["cur"] = [clip(0)]
        rows[0]["h90"] = [clip(0) | dict(turbo="other")]
    if fault == "type":
        rows[0]["cur"] = [clip(False)]
    if fault == "prediction":
        new = (False, *new[1:])
    with pytest.raises(Invalid) as err:
        wt.summarize(rows, old, new)
    assert CANARY not in str(err.value)


def test_name_and_verb_never_combine_across_contacts(labels):
    def edit(n, row, old, new):
        if n == 36:
            i = len(old)
            row["h90"] = [clip(i, full=False), clip(i + 1, full=False)]
            old.extend([row["text"], row["text"]])
            new.extend(["Nexa", "apagá la luz"])

    h90 = ks(wt.summarize(*fixture(labels, edit)))["controls"]["h90"]
    flags = h90["any_control"]["adapted"]
    assert flags["initial_nexa"] == flags["negation_lost"] == 1
    assert flags["exposed_either"] == flags["control_as_literal"] == 0


def test_other_speaker_of_seen_model_only_enters_voice_subset(labels):
    def edit(n, row, old, new):
        if row["suite"] == "lq1" and row["voice_index"] == 3:
            new[n] = ""
            row["cur"] = [clip(n)]

    out = wt.summarize(*fixture(labels, edit))
    g = out["banks"]["lq1"]["strata"]["unseen_phrase"]["other_speaker_seen_model"]
    assert g["off_literal"]["cur"]["first"]["adapted"]["empty"] == 3
    voice = out["unseen_phrase_and_voice"]["requests"]
    model = out["unseen_phrase_and_model"]["requests"]
    assert voice["cur"]["first"]["adapted_vs_base"]["lost"]["exact"] == 36
    assert model["cur"]["published"] == 0 and model["whole"]["adapted"]["empty"] == 0
