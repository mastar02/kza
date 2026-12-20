"""VD54-L. Numeric test patterns, the actual mixer and FJ1's simulated receipts."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
import function_journey as fj
from hybrid_run import encode, sha
import journey_clock
import journey_crops
import journey_effects
import journey_inputs
import journey_score
import measure
from test_boundary_trace import _manifest
from test_journey_join import answer, begin, call, server
from test_journey_onset import _batch
from voice_design_adapter import label
import voice_design_bank as bank
import voice_design_house as house
import voice_design_matrix as matrix
import voice_design_mix as mix
import voice_design_outcomes as vd

OFF = 162
CONTROL = 202
GAPS = {90, 91, 144, 145, 330, 331, 384, 385}


def _wav(x):
    return to_wave((x * 32768).astype("<i2").tobytes())


@pytest.fixture(scope="module")
def source():
    # Reuse eight patterns to keep the fixture small, varying phase and view.
    x = np.zeros(6 * mix.NATIVE_FRAME, dtype="<f4")
    x[mix.NATIVE_FRAME : -mix.NATIVE_FRAME] = 0.125
    record = bank.native.measure(x.tobytes(), [7, bank.native.EOS])
    slots, manifests, cache = [], [], {}
    for order in ("forward", "reverse"):
        for c in matrix.cases():
            for profile in ("near", "far"):
                i = len(slots)
                key = (c["seed"] % 4, profile)
                if i in GAPS:
                    marks, _ = bank._wave(
                        c, None, dict(record, status="truncated"), order, profile
                    )
                    samples = None
                else:
                    if key not in cache:
                        marks, wav = bank._wave(c, x, record, order, profile)
                        cache[key] = marks, bank._decode(wav[44:])
                    marks, samples = cache[key]
                    marks = dict(marks, wav=f"{order}-{c['id']}-{profile}.wav")
                    manifests.append(
                        encode(
                            dict(
                                schema="nexa-synthetic-v1",
                                id=label(i),
                                split="blind",
                                samples=len(samples),
                                sha256=marks["sha256"],
                            )
                        )
                    )
                slots.append((c.copy(), order, profile, samples, marks))
    manifest = b"".join(manifests)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vd, "_MANIFEST", sha(manifest))
        yield slots, manifest, vd.cases(slots)


@pytest.fixture(scope="module")
def references():
    refs = {}
    for split in fj.SPLITS:
        for row in _manifest(split):
            c = row | fj._annotation(row)
            if c["cohort"] == "reference" or not c["request"]:
                refs.setdefault(c["goal"], c)
    return refs


def _write(path, raw):
    path.write_bytes(raw)
    path.chmod(0o600)


@pytest.fixture
def trial(tmp_path, source):
    slots, manifest, cases = source
    root = tmp_path.resolve()
    forward = root / "vd54-adapter" / "forward"
    forward.mkdir(parents=True)
    for p in (root, forward.parent, forward):
        p.chmod(0o700)
    _write(forward / "manifest.jsonl", manifest)
    return root, forward, slots, cases


def _rows(trial, refs, i=OFF, *, classic=False, **options):
    root, forward, slots, cases = trial
    c = cases[label(i)]
    samples = slots[i][3]
    original = refs[c["goal"]]
    # Use the matching BA1 synthetic receipt double to generate the wire
    # witnesses independently of VD54's own label-to-effect mapping.
    key = original["id"]
    base = original | {k: c[k] for k in ("onset", "end", "samples", "sha256")}
    [row], asr = _batch(
        ({key: base}, {key: samples}),
        key,
        **(dict(lo=31, hi=36, hyp=c["text"]) | options),
    )
    wav = _wav(samples)
    _write(forward / (c["id"] + ".wav"), wav)
    if classic:
        assert base["text"] == c["text"]
        path = root / base["split"]
        path.mkdir(exist_ok=True)
        _write(path / (key + ".wav"), wav)
        return {key: base}, [row], asr
    row["case"]["id"] = c["id"]
    row["schema"] = house.SCHEMA
    return [row], asr


def test_exact_roles_and_active_bounds(source):
    slots, _, cases = source
    assert list(cases) == [label(i) for i in range(480) if i not in GAPS]
    assert Counter(c["cohort"] for c in cases.values()) == dict(
        reference=92, variant=144, control=236
    )
    assert Counter(c["split"] for c in cases.values()) == dict(
        design=160, evaluation=312
    )
    for key, c in cases.items():
        src, order, profile, _, marks = slots[c["slot"]]
        assert (c["id"], c["source_id"], c["native_order"], c["profile"]) == (
            key,
            src["id"],
            order,
            profile,
        )
        assert c["control"] == (None if src["request"] else src["family"])
        assert c["initial"] == {
            "on": "off_off",
            "room_on": "off_off",
            "room_off": "on_on",
        }.get(src["expected"], "on_off")
        assert c["onset"] == marks["active_onset"] == marks["onset"] + mix.FRAME
        assert c["end"] == marks["active_end"] == marks["end"] - mix.FRAME
        assert c["action"] == bool(measure.expected_posts(src["expected"]))
        assert not {"instruction", "audio", "pcm"} & c.keys()


def test_bad_slots_never_relabel_or_move_a_position(source):
    slots, _, _ = source
    for bad in (slots[:-1], slots[::-1], tuple(slots), slots[:1] + slots):
        with pytest.raises(Invalid):
            vd.cases(bad)
    for i, index, value in (
        (0, 0, dict(slots[0][0], request=1)),
        (0, 0, dict(slots[0][0], expected="off")),
        (0, 1, "reverse"),
        (0, 2, "far"),
        (0, 3, None),
        (90, 3, slots[0][3]),
        (0, 3, slots[0][3].astype("<f8")),
        (0, 3, slots[0][3].reshape(-1, 1280)),
        (0, 3, slots[0][3] + np.float32(1e-7)),
    ):
        changed = list(slots[i])
        changed[index] = value
        with pytest.raises(Invalid):
            vd.cases([*slots[:i], tuple(changed), *slots[i + 1 :]])


@pytest.mark.parametrize(
    "field,value",
    [
        ("profile", "far"),
        ("wav", "other.wav"),
        ("sha256", "b" * 64),
        ("pcm_sha256", "0" * 64),
        ("active_onset", False),
        ("clipped", True),
        ("raw_samples", 0),
        ("active_end", 0),
        ("active_end", 34 * 1280),
    ],
)
def test_corrupt_marks(source, field, value):
    slots, _, _ = source
    with pytest.raises(Invalid):
        vd.cases([(*slots[0][:4], dict(slots[0][4], **{field: value})), *slots[1:]])


@pytest.mark.parametrize("i", range(160, 184, 2))
def test_twelve_reference_outcomes_match_the_full_classic_rubric(trial, references, i):
    root, _, _, cases = trial
    base, ordinary, calls = _rows(trial, references, i, classic=True)
    [expected] = journey_score.analyze(root, base, ordinary, calls)
    rows, asr = _rows(trial, references, i)
    before = deepcopy((rows, asr))
    [item] = vd.analyze(root, cases, rows, asr)
    assert item == dict(expected, case=cases[label(i)])
    assert before == (rows, asr)
    assert item["bits"]["success"] and item["first"] == "success"
    assert item["signal"]["coverage"] and item["signal"]["primary_read"]["exact"]
    assert item["clock"]["session_ok"] and item["clock"]["clock_ok"]
    assert item["effects"]["reply_ok"]


def test_wire_and_corpus_are_not_interchangeable(trial, references):
    root, _, _, cases = trial
    c = cases[label(OFF)]
    rows, asr = _rows(trial, references)
    order = [rows[0]["case"]]
    with pytest.raises(Invalid):
        journey_inputs.rows(encode(rows[0]), order)
    with pytest.raises(Invalid):
        journey_score.analyze(root, cases, rows, asr)
    with pytest.raises(Invalid):
        journey_crops.locate(root, c, rows[0])
    for schema in (journey_inputs.SCHEMA, journey_inputs.MARGIN_SCHEMA):
        altered = dict(rows[0], schema=schema)
        with pytest.raises(Invalid):
            vd.analyze(root, cases, [altered], asr)
        for check in (journey_effects.check, journey_clock.check):
            with pytest.raises(Invalid):
                check(c, altered)
    with pytest.raises((ValueError, Invalid)):
        fj.oracle(c)


def test_partial_and_cut_never_recover_success_from_the_receipt(trial, references):
    root, _, _, cases = trial
    for change, flag in (
        (dict(lo=32), "onset_lost"),
        (dict(hi=35), "end_lost"),
        (dict(warning=True), "leading_speech_cut"),
    ):
        [item] = vd.analyze(root, cases, *_rows(trial, references, **change))
        assert item["bits"]["effect"] and item["bits"]["risky"] and item["posts"] == 1
        assert (
            not item["bits"]["success"]
            and item["first"] == "crop"
            and flag in item["flags"]
        )


def test_control_keeps_separate_no_detection_and_accidental_effect(trial, references):
    root, _, slots, cases = trial
    [quiet] = vd.analyze(root, cases, *_rows(trial, references, CONTROL, kind=None))
    assert quiet["first"] == "control" and not any(quiet["bits"].values())
    rows, asr = _rows(trial, references)
    assert np.array_equal(slots[OFF][3], slots[CONTROL][3])
    rows[0]["case"]["id"] = label(CONTROL)
    [exposed] = vd.analyze(root, cases, rows, asr)
    assert exposed["posts"] == 1 and exposed["first"] == "risk"
    assert exposed["bits"]["exposure"] and exposed["bits"]["accidental"]
    assert not exposed["bits"]["effect"] and not exposed["bits"]["success"]


def test_no_delivery_still_reads_the_private_forward_wave(trial, references):
    root, forward, _, cases = trial
    rows, asr = _rows(trial, references, kind=None)
    [item] = vd.analyze(root, cases, rows, asr)
    assert not item["bits"]["success"] and not item["signal"]["command"]
    path = forward / (label(OFF) + ".wav")
    data = path.read_bytes()
    path.chmod(0o644)
    with pytest.raises(Invalid):
        vd.analyze(root, cases, rows, asr)
    _write(path, data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(Invalid):
        vd.analyze(root, cases, rows, asr)
    path.unlink()
    other = root / "other.wav"
    _write(other, data)
    path.symlink_to(other)
    with pytest.raises(Invalid):
        vd.analyze(root, cases, rows, asr)


def test_recheck_inventory_order_and_joins(trial, references):
    root, forward, _, cases = trial
    rows, asr = _rows(trial, references)
    c = cases[label(OFF)]
    for patch in (
        dict(text="other"),
        dict(request=1),
        dict(onset=c["onset"] + 320),
        dict(sha256="0" * 64),
        dict(pcm_sha256="0" * 64),
        dict(slot=163),
        dict(goal="f01"),
    ):
        with pytest.raises(Invalid):
            vd.analyze(root, cases | {c["id"]: c | patch}, rows, asr)
    for change in (
        dict(initial="primary"),
        dict(id=label(90)),
        dict(label="on"),
        dict(scene="other"),
    ):
        with pytest.raises(Invalid):
            vd.analyze(root, cases, [dict(rows[0], case=rows[0]["case"] | change)], asr)
    for bad in ([], rows * 2, [None]):
        with pytest.raises(Invalid):
            vd.analyze(root, cases, bad, asr)
    with pytest.raises(Invalid):
        vd.analyze(root, cases, rows, server(call()))
    _write(forward / "manifest.jsonl", b"changed\n")
    with pytest.raises(Invalid):
        vd.analyze(root, cases, rows, asr)


def test_rpc_padding_uses_the_authenticated_delayed_track(trial, references):
    root, _, slots, cases = trial
    rows, asr = _rows(trial, references, delayed=True, lo=32, hi=37)
    row = rows[0]
    clip = slots[OFF][3][31 * 1280 : 36 * 1280] * np.float32(0.5)
    pcm = bytes(4 * 2560) + clip.tobytes()
    start = begin()
    start["body"].update(pcm_sha256=sha(pcm), samples=len(pcm) // 4)
    row["events"][4:4] = [dict(start, us=500), dict(answer(4, "second"), us=500)]
    calls = server(
        asr["calls"][0],
        dict(call(text="second"), pcm_sha256=sha(pcm), pcm_bytes=len(pcm)),
    )
    [item] = vd.analyze(root, cases, rows, calls)
    assert item["signal"]["asr_ok"] and "padded_reread" in item["flags"]
    assert not item["bits"]["success"] and item["first"] == "other_mic"
    # Server and client can agree on a different second signal. It earns no credit.
    row["events"][4]["body"]["pcm_sha256"] = calls["calls"][1]["pcm_sha256"] = "b" * 64
    [wrong] = vd.analyze(root, cases, rows, calls)
    assert "asr_other_clip" in wrong["flags"] and not wrong["signal"]["asr_ok"]


def test_batch_order_and_duplicate_rpc_identity_are_never_guessed(trial, references):
    root, _, _, cases = trial
    [far], a = _rows(trial, references, OFF + 1)
    [near], b = _rows(trial, references, OFF)
    calls = server(*a["calls"], *b["calls"])
    items = vd.analyze(root, cases, [far, near], calls)
    assert [x["case"]["slot"] for x in items] == [OFF + 1, OFF]
    assert all(x["bits"]["success"] for x in items)
    with pytest.raises(Invalid, match="fj_rpc_order"):
        vd.analyze(root, cases, [near, far], calls)
    [repeat], c = _rows(trial, references, OFF + 240)
    items = vd.analyze(root, cases, [near, repeat], server(*b["calls"], *c["calls"]))
    assert all("unpaired_rpc" in x["flags"] and not x["bits"]["success"] for x in items)


def test_expired_command_vetoes_credit_even_if_both_effects_are_observed(
    trial, references
):
    root, _, _, cases = trial
    rows, asr = _rows(trial, references, 166)
    row = rows[0]
    for event in row["events"]:
        if event["event"] in ("turn", "tts"):
            event["body"]["emitted_ms"] += 10000
    row["history"]["roots"][0]["at"] += 10000
    row["end_ms"] += 10000
    [item] = vd.analyze(root, cases, rows, asr)
    assert item["bits"]["effect"] and item["posts"] == 2
    assert {"turn_expired", "receipt_expired"} <= set(item["flags"])
    assert (
        item["first"] == "clock"
        and item["bits"]["risky"]
        and not item["bits"]["success"]
    )


def test_actual_state_not_reference_determines_transition(trial, references):
    from test_journey_effects import _trial

    root, _, _, cases = trial
    [row], asr = _rows(trial, references)
    same = _trial(references["f02"], initial="off_off")
    row["case"]["initial"] = "off_off"
    row.update({k: same[k] for k in ("house", "catalog", "history")})
    [item] = vd.analyze(root, cases, [row], asr)
    assert item["case"]["initial"] == "on_off"
    assert item["kind"] == "idempotent" and not item["effects"]["transition"]
    assert item["bits"]["success"] and item["bits"]["effect"]


def test_each_goal_binds_the_unchanged_house_policy_in_every_state(references):
    assert len(vd._POLICIES) == 13
    for c in matrix.cases():
        rule = references[c["goal"]]
        assert vd._policy(c)["initial"] == rule["initial"]
        for state in house.INITIALS:
            assert vd._oracle(c, state) == fj.oracle(rule, state)
    with pytest.raises(Invalid, match="vd54l_policy"):
        vd._oracle(dict(matrix.cases()[0], expected="off"), "on_on")
    with pytest.raises(TypeError):
        vd._POLICIES["f01"]["expected"] = "off"
