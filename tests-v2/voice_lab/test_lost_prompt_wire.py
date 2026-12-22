"""WK340-W. Synthetic WK334 receipts under both fixed prompt policies."""

from collections import Counter
import json

import pytest

from experiment import Invalid
from hybrid_run import encode
import lost_prompt_wire as wire
import test_lost_delivery as prior
from test_prompt_reference import NEW

matrix = prior.matrix
grid = prior.grid
archive = prior.archive
inputs = prior.inputs


def _rows(entries, order, raw):
    keys = [e["key"] for e in entries if e["clip"] is not None]
    if order == "reverse":
        keys.reverse()
    return dict(zip(keys, map(json.loads, raw.splitlines()), strict=True))


def _pack(rows):
    return b"".join(encode(r) for r in rows.values())


@pytest.mark.parametrize("modern", [False, True])
def test_unchanged_evidence_and_version_specific_credit_in_both_orders(
    inputs, archive, modern, capsys
):
    cases, entries, _, _ = inputs
    files, _, baseline = archive
    stored = {}
    expected = {}
    for order in prior.ORDERS:
        for arm in prior.READERS:
            name = f"{order}-{arm}.jsonl"
            expected[name] = rows = _rows(entries, order, files[name])
            if modern:
                for key, row in rows.items():
                    label = cases[key]["expected"]
                    if label in NEW:
                        assert row["reply"] != NEW[label]
                        row["reply"] = NEW[label]
            stored[name] = _pack(rows)
    before = stored.copy()
    old, rows60 = wire.verify(*inputs, dict(reversed(stored.items())), 60)
    new, rows81 = wire.verify(*inputs, stored, 81)
    assert stored == before and rows60 == rows81
    assert not any(capsys.readouterr())
    assert (new if modern else old) == baseline
    keys = [e["key"] for e in entries if e["clip"] is not None]
    exposure = Counter()
    for table in (old, new, rows60, rows81):
        assert tuple(table) == prior.ORDERS
        for arms in table.values():
            assert tuple(arms) == tuple(prior.READERS)
            assert all(list(column) == keys for column in arms.values())
    for order in prior.ORDERS:
        for arm in prior.READERS:
            assert rows60[order][arm] == expected[f"{order}-{arm}.jsonl"]
            for key in keys:
                label = cases[key]["expected"]
                a, b = old[order][arm][key], new[order][arm][key]
                matched, other = (b, a) if modern else (a, b)
                if label in NEW:
                    assert other == dict(
                        matched, correct_reply=False, hit=False, complete=False
                    )
                    if arm == "reference":
                        assert (
                            matched["complete"]
                            and matched["correct_reply"]
                            and matched["hit"]
                        )
                        exposure[order, label] += 1
                else:
                    assert a == b
                if arm == "reference" and label == "time":
                    assert a["time_form"] and a["time_quiet"] and not a["hit"]
                    exposure[order, label] += 1
    for order in prior.ORDERS:
        assert all(exposure[order, label] > 0 for label in (*NEW, "time"))


def test_a_valid_prompt_never_bypasses_an_independent_gate_or_grants_action(
    inputs, archive
):
    cases, entries, _, _ = inputs
    files = archive[0].copy()
    name = "forward-reference.jsonl"
    rows = _rows(entries, "forward", files[name])

    def select(label):
        return [k for k in rows if cases[k]["expected"] == label]

    air, scene = select("ask_climate"), select("ask_scene")
    for k in air + scene:
        rows[k]["reply"] = NEW[cases[k]["expected"]]
    rows[air[0]]["tail_checked"] = False
    rows[air[1]].update(reads_requested=2, missing_read=True)
    rows[air[2]]["wake_gate"] = "conflicting_address"
    rows[air[3]]["llm_calls"] = 1
    rows[scene[0]]["reply"] += " "
    rows[scene[1]]["reply"] = NEW["ask_climate"]
    rows[scene[2]]["playback"] = "cancelled"
    control, other = select("none")[:2]
    rows[control].update(
        reply=NEW["ask_scene"], tts_events=2, speech_parts=1, playback="completed"
    )
    # Transfer the complete physical evidence of the synthetic light switch,
    # preserving each original input digest and its unrelated clarification.
    switch = rows[select("off")[0]]
    for field in ("receipts", "posts", "confirmed", "transition"):
        rows[scene[3]][field] = switch[field]
    rows[other] = dict(
        switch, key=rows[other]["key"], input_sha256=rows[other]["input_sha256"]
    )
    files[name] = _pack(rows)
    scores, original = wire.verify(*inputs, files, 81)
    assert original["forward"]["reference"] == rows
    column = scores["forward"]["reference"]
    assert all(
        not column[k]["hit"] and not column[k]["correct_reply"]
        for k in air + scene + [control, other]
    )
    assert (
        column[air[1]]["missing_read"]
        and column[air[2]]["bad_gate"]
        and column[air[3]]["model"]
    )
    assert column[control]["control_reply"]
    assert column[other]["control_effect"] and column[other]["accidental"]
    assert column[scene[3]]["query_effect"] and column[scene[3]]["accidental"]
    assert all(
        column[k]["effect_confirmed"] and column[k]["changed"]
        for k in (other, scene[3])
    )


@pytest.mark.parametrize("version", [True, None, 60.0, 81.0, "81", 61, 82])
def test_only_explicit_integer_policy(version):
    with pytest.raises(Invalid, match="^wk340w_version$"):
        wire.verify(None, None, None, None, None, version)


@pytest.mark.parametrize("fault", ["absent", "partial", "extra"])
def test_store_is_mandatory_and_closed(inputs, archive, fault):
    files = archive[0].copy()
    if fault == "absent":
        files = None
    elif fault == "partial":
        files.pop(prior.FILES[-1])
    else:
        files["spare"] = b""
    with pytest.raises(Invalid, match="^wk340w_files$"):
        wire.verify(*inputs, files, 81)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("frame", "ft63_frame"),
        ("missing", "ft63_count"),
        ("swap", "ft63_row"),
        ("digest", "ft63_row"),
        ("other_arm", "ft63_row"),
        ("duplicate", "ft63_record"),
        ("reads", "ft63j_evidence"),
        ("wire", "ft63j_turn"),
    ],
)
def test_last_row_cannot_hide_a_malformed_batch(inputs, archive, fault, code):
    files = archive[0].copy()
    name = prior.FILES[-1]
    lines = files[name].splitlines(keepends=True)
    last = json.loads(lines[-1])
    if fault == "frame":
        lines[-1] = lines[-1][:-1]
    elif fault == "missing":
        lines.pop()
    elif fault == "swap":
        lines[-2:] = lines[-2:][::-1]
    elif fault == "other_arm":
        lines[-1] = files["reverse-wla1.jsonl"].splitlines(keepends=True)[-1]
    elif fault == "duplicate":
        lines[-1] = b'{"reply":"",' + lines[-1][1:]
    else:
        if fault == "digest":
            last["input_sha256"] = "0" * 64
        elif fault == "reads":
            last["reads_used"] = 2
        else:
            last["admitted"] = 1
        lines[-1] = encode(last)
    files[name] = b"".join(lines)
    with pytest.raises(Invalid, match=f"^{code}$"):
        wire.verify(*inputs, files, 81)


@pytest.mark.parametrize("fault", ["pcm", "identity", "confidence"])
def test_wk334_input_binding_is_not_skipped(inputs, archive, fault):
    _, entries, pcm, reads = inputs
    pin = next(iter(pcm))
    if fault == "pcm":
        pcm[pin] = pcm[pin].copy()
        code = "wk314_clip"
    elif fault == "identity":
        entries[-1]["reference"] = "changed"
        code = "wk334w_identity"
    else:
        reads["forward"]["base"][pin]["avg_logprob"] = -1.75
        code = "ft63_row"
    with pytest.raises(Invalid, match=f"^{code}$"):
        wire.verify(*inputs, archive[0], 60)


@pytest.mark.parametrize(
    "field", ["accidental", "control_reply", "missing_read", "time_quiet"]
)
def test_rescoring_cannot_silently_change_other_ft63_evidence(matrix, field):
    case, payload, row = prior.rig._attempt(matrix, "f11")
    original = wire.echo.receipts.verify(case, payload, row)
    original[field] = not original[field]
    with pytest.raises(Invalid, match="^wk340w_credit$"):
        wire._score81(case, payload, row, original)
