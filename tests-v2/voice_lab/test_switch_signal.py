"""IN614 signals on invented S16 waves and real FJ1 join logic, without models."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from corpus import FRAME as F
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
import journey_inputs
import journey_join
import measure
import switch_effects
import switch_journey as runner
from switch_signal import assess
import test_journey_join as rpc
import test_switch_effects as doubles

grid, trial = doubles.grid, doubles.trial
COMMON = ("command", "desk", "cut", "ambiguous", "asr_request", "asr_returned")
INTS = "command_n begin end leading_lost trailing_lost calls reference_words word_errors".split()


def _publish(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return sha(data)


@pytest.fixture
def sample(tmp_path, grid, trial, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / runner.FOLDER
    folder.mkdir(mode=0o700)

    def make(index=12, kind=5, lo=20 * F, hi=46 * F, *, text=None, repeat=False):
        c = dict(grid[index])
        # Distinct aligned starts even where the signed ramp has wrapped.
        x = ((np.arange(c["samples"], dtype=np.int32) * 37) % 65536 - 32768).astype(
            "<i2"
        )
        x[1] = 32767
        if repeat:
            x[hi : 2 * hi - lo] = x[lo:hi]
        wav = folder / (c["id"] + ".wav")
        c["sha256"] = _publish(wav, to_wave(x.tobytes()))
        manifest = folder / "manifest.jsonl"
        data = b"".join(encode(c if i == index else v) for i, v in enumerate(grid))
        monkeypatch.setattr(runner, "BANK", _publish(manifest, data))
        row = trial(c, kind=kind, outcome="none" if kind in (None, 2, 3) else None)
        clip = x[lo:hi].astype("<f4") / np.float32(32768)
        key = sha(clip.tobytes())
        if kind is not None:
            row["events"][1]["body"].update(samples=len(clip), pcm_sha256=key)
        calls = []
        if kind in (1, 4, 5):
            text = c["text"] if text is None else text
            row["events"][2]["body"].update(samples=len(clip), pcm_sha256=key)
            row["events"][3]["body"]["text"] = text
            calls.append(
                dict(rpc.call(text=text), pcm_bytes=clip.nbytes, pcm_sha256=key)
            )
        return SimpleNamespace(
            root=root,
            manifest=manifest,
            wav=wav,
            case=c,
            row=row,
            calls=calls,
            clip=clip,
        )

    return make


def _links(s):
    row = dict(s.row, schema=journey_inputs.SCHEMA)
    return journey_join.join([row], rpc.server(*s.calls))[0]


def _score(s):
    args = (s.case, s.row, _links(s))
    before = deepcopy(args)
    result = assess(s.root, *args)
    assert args == before
    effect = switch_effects.evaluate(s.case, s.row)
    assert all(result[k] is effect[k] for k in COMMON)
    assert all(type(v) is (int if k in INTS else bool) for k, v in result.items())
    assert all(result[k] >= 0 for k in INTS)
    return result


@pytest.mark.parametrize("kind", [1, 4, 5])
def test_complete_first_call_for_each_kind_and_exact_s16_extremes(sample, kind):
    s = sample(kind=kind, lo=0)
    r = _score(s)
    assert r["stable"] and r["unique"] and r["coverage"] and r["complete"]
    assert (r["begin"], r["end"]) == (0, 46 * F)
    assert r["command_n"] == r["calls"] == 1
    assert r["rpc_paired"] and r["read"] and r["asr_ok"] and not r["empty"]
    assert r["initial_name"] and r["name_present"] and r["exact"]
    assert r["word_errors"] == 0 and r["reference_words"] == len(
        measure.words(s.case["text"])
    )
    assert r["shadow"] is r["shadow_agree"] is r["shadow_exact"] is (kind == 5)


@pytest.mark.parametrize("kind", [None, 2, 3])
def test_absence_is_neither_a_zero_error_read_nor_an_absent_crop(sample, kind):
    r = _score(sample(kind=kind))
    flags = "command read empty exact complete rpc_paired coverage unique absent unaligned ambiguous_crop"
    assert not any(r[k] for k in (*flags.split(), *INTS))


@pytest.mark.parametrize("lo,hi", [(31, 46), (20, 39), (31, 39)])
def test_exact_one_or_two_sided_losses_and_no_credit_from_later_audio(sample, lo, hi):
    s = sample(lo=lo * F, hi=hi * F)
    c = s.case
    r = _score(s)
    assert r["read"] and r["exact"] and r["unique"]
    assert not r["complete"] and not r["coverage"]
    assert (r["begin"], r["end"]) == (lo * F, hi * F)
    assert r["leading_lost"] == max(0, lo * F - c["onset"])
    assert r["trailing_lost"] == max(0, c["end"] - hi * F)
    assert r["onset_lost"] is (lo == 31)
    assert r["end_lost"] is (hi == 39)


@pytest.mark.parametrize(
    "fault", ["absent", "unaligned", "ambiguous_crop", "other_room"]
)
def test_unknown_geometry_is_not_inferred_from_paired_text(sample, fault):
    s = sample(
        lo=20 * F + (640 if fault == "absent" else 0),
        hi=46 * F + (640 if fault in ("absent", "unaligned") else 0),
        repeat=fault == "ambiguous_crop",
    )
    if fault == "other_room":
        s.row["events"][1]["body"]["room"] = "living"
    r = _score(s)
    assert r["absent" if fault == "other_room" else fault]
    assert r["rpc_paired"] and r["exact"] and not r["complete"] and not r["unique"]
    assert not (r["coverage"] or r["onset_lost"] or r["end_lost"])
    assert r["begin"] == r["end"] == r["leading_lost"] == r["trailing_lost"] == 0


def test_full_overlap_and_last_control_are_still_controls(sample):
    for index in (15, 383):
        s = sample(index)
        assert s.case["ambiguous"] and not s.case["request"]
        r = _score(s)
        assert r["complete"] and r["read"] and r["shadow_agree"]
        assert not switch_effects.evaluate(s.case, s.row)["success"]
        assert "success" not in r


@pytest.mark.parametrize("index,flag", [(28, "negation_lost"), (44, "cancel_lost")])
def test_both_rewrite_a_control_the_same_way(sample, index, flag):
    s = sample(index, text="Nexa, apagá las luces del escritorio.")
    s.row["events"][1]["body"]["shadow"] = "NEXA APAGA LAS LUCES DEL ESCRITORIO"
    r = _score(s)
    assert r[flag] and r["shadow_agree"] and r["shadow_comparable"]
    assert r["word_errors"] and not r["exact"] and not r["shadow_exact"]


def test_any_name_and_initial_name_differ_and_wer_counts_insertions(sample):
    s = sample(text="eh, Nexa, apagá las luces del escritorio, gracias")
    r = _score(s)
    assert r["name_present"] and not r["initial_name"] and r["word_errors"] == 2
    assert not r["shadow_agree"] and r["shadow_exact"] and r["shadow_comparable"]


def test_empty_read_and_uncertain_transport_have_different_denominators(sample):
    s = sample(text="")
    r = _score(s)
    assert r["read"] and r["empty"] and not r["complete"] and not r["shadow_comparable"]
    assert r["word_errors"] == r["reference_words"] > 0
    s.row["events"][3] = dict(rpc.error(2), us=500)
    for _ in range(2):
        r = _score(s)
        assert r["asr_request"] and not (
            r["asr_returned"] or r["rpc_paired"] or r["read"] or r["empty"]
        )
        assert r["reference_words"] == r["word_errors"] == 0
        s.calls.clear()


def _retry(s, text, padding=0):
    first = deepcopy(s.row["events"][2])
    if padding:
        pcm = bytes(4 * padding) + s.clip.tobytes()
        first["body"].update(samples=len(pcm) // 4, pcm_sha256=sha(pcm))
    second = first["body"]
    s.row["events"][4:4] = [first, dict(rpc.answer(4, text), us=500)]
    s.calls.append(
        dict(
            rpc.call(text=text),
            pcm_bytes=4 * second["samples"],
            pcm_sha256=second["pcm_sha256"],
        )
    )


def test_a_correct_padded_retry_never_substitutes_for_the_first_read(sample):
    s = sample(0, text="Otra cosa.")
    _retry(s, s.case["text"], padding=2560)
    r = _score(s)
    assert r["read"] and r["complete"] and r["calls"] == 2
    assert not r["exact"] and r["word_errors"] > 0 and not r["shadow_agree"]
    # A different length of leading silence defeats FJ1's all-attempt stability.
    s = sample(0)
    _retry(s, "otra", padding=640)
    r = _score(s)
    assert r["read"] and r["exact"] and not r["asr_ok"] and not r["complete"]


def test_duplicate_server_answers_leave_no_unique_pair(sample):
    s = sample(0)
    _retry(s, s.case["text"])
    r = _score(s)
    assert r["calls"] == 2 and r["asr_returned"]
    assert not (r["rpc_paired"] or r["read"] or r["reference_words"] or r["complete"])


@pytest.mark.parametrize(
    "mutation", ["late", "other_capture", "not_returned", "no_call"]
)
def test_transport_alone_cannot_bind_an_answer_to_a_command(sample, mutation):
    s = sample(0)
    events = s.row["events"]
    match mutation:
        case "late":
            events.insert(4, events.pop(3))
        case "other_capture":
            s.calls[0]["pcm_sha256"] = events[2]["body"]["pcm_sha256"] = rpc.digest(
                "another"
            )
        case "not_returned":
            events.pop(3)
        case "no_call":
            del events[2:4]
            s.calls.clear()
    r = _score(s)
    assert r["coverage"] and not (r["asr_returned"] or r["read"] or r["complete"])
    assert r["rpc_paired"] is (mutation in ("late", "other_capture"))
    assert r["shadow_exact"] and not (r["shadow_comparable"] or r["shadow_agree"])


def test_telemetry_cut_and_multiple_commands_do_not_change_the_first_interval(sample):
    s = sample(0)
    pub = s.row["events"][1]
    pub["body"]["leading_speech_cut"] = True
    r = _score(s)
    assert r["cut"] and r["coverage"] and not r["complete"]
    pub["body"]["leading_speech_cut"] = False
    s.row["audio"]["rooms"][0]["published"] = 2
    assert not _score(s)["stable"]
    later = deepcopy(pub)
    later["body"]["pcm_sha256"] = rpc.digest("not the first")
    s.row["events"].append(later)
    r = _score(s)
    assert (
        r["command_n"] == 2 and r["coverage"] and not r["stable"] and not r["complete"]
    )


@pytest.mark.parametrize(
    "fault",
    "missing reverse finish type flag missing_server duplicate_server order_server".split(),
)
def test_join_contract_including_both_orders_of_nonoverlapping_clients(sample, fault):
    s = sample(0)
    _retry(s, "segundo")
    j = _links(s)
    assert [link["call"] for link in j] == [0, 1]
    match fault:
        case "missing":
            j.pop()
        case "reverse":
            j.reverse()
        case "finish":
            j[0]["finish"] = j[1]["finish"]
        case "type":
            j[0]["call"] = False
        case "flag":
            j[1]["paired"] = 1
        case "missing_server":
            j[1]["call"] = None
        case "duplicate_server":
            j[1]["call"] = 0
        case "order_server":
            j[0]["call"], j[1]["call"] = 1, 0
    with pytest.raises(Invalid, match="^fj628_(calls|order|pair)$"):
        assess(s.root, s.case, s.row, j)


@pytest.mark.parametrize(
    "fault",
    "manifest reordered marks wav folder_link wav_link id schema wrong_scene".split(),
)
def test_bind_bank_a_even_if_nothing_was_published(sample, monkeypatch, fault):
    s = sample(383, kind=None)
    match fault:
        case "manifest":
            _publish(s.manifest, s.manifest.read_bytes() + b" ")
        case "reordered":
            rows = s.manifest.read_bytes().splitlines(keepends=True)
            rows[-2], rows[-1] = rows[-1], rows[-2]
            monkeypatch.setattr(runner, "BANK", _publish(s.manifest, b"".join(rows)))
        case "marks":
            s.case["end"] -= 1
        case "wav":
            _publish(s.wav, s.wav.read_bytes()[:-1])
        case "folder_link" | "wav_link":
            path = s.wav if fault == "wav_link" else s.wav.parent
            copy = path.with_name("other")
            path.rename(copy)
            path.symlink_to(copy)
        case "id":
            s.case["id"] = s.row["case"]["id"] = "../synthetic-canary"
        case "schema":
            s.row["schema"] = journey_inputs.SCHEMA
        case "wrong_scene":
            s.row["case"]["scene"] = "delayed"
    with pytest.raises(Invalid) as exc:
        assess(s.root, s.case, s.row, [])
    assert "synthetic-canary" not in str(exc.value)


def test_overlapping_client_calls_can_arrive_at_the_server_in_reverse(sample):
    s = sample(0)
    _retry(s, "segundo")
    events = s.row["events"]
    events[3], events[4] = events[4], events[3]
    events[5]["body"]["start"] = 3
    s.calls.reverse()
    assert [link["call"] for link in _links(s)] == [1, 0]
    r = _score(s)
    assert r["read"] and r["exact"] and r["calls"] == 2


@pytest.mark.parametrize("shadow", ["", "…", "¿?!"])
def test_empty_tokens_do_not_agree_even_when_both_surfaces_are_present(sample, shadow):
    s = sample(text=".")
    s.row["events"][1]["body"]["shadow"] = shadow
    r = _score(s)
    assert r["read"] and r["empty"] and r["shadow"] is bool(shadow)
    assert not (r["shadow_agree"] or r["shadow_comparable"] or r["shadow_exact"])


@pytest.mark.parametrize(
    "field,bad,effect_error,signal_error",
    [
        ("admitted", "false", "fj1_turn", "fj622_decision"),
        ("turn_kind", True, "fj1_turn", "fj622_decision"),
        ("path", False, "fj1_turn", "fj622_decision"),
        ("reason", False, "fj622_decision", "fj622_decision"),
        ("wake_gate", False, "fj622_decision", "fj622_decision"),
        ("multi_rate_gate", True, "fj622_decision", "fj622_decision"),
        ("kind", True, "fj1_publication", "fj628_kind"),
        ("shadow", None, "fj622_publication", "fj_delivery"),
        ("shadow_ms", False, "fj622_publication", "fj_delivery"),
        ("published", True, "fj_counts", "fj_counts"),
    ],
)
def test_malformed_nested_wire_values_are_not_outcomes(
    sample, field, bad, effect_error, signal_error
):
    s = sample()
    events = s.row["events"]
    if field == "published":
        s.row["audio"]["rooms"][0][field] = bad
    elif field in ("kind", "shadow", "shadow_ms"):
        events[1]["body"][field] = bad
    else:
        events[6]["body"]["value"][field.removeprefix("turn_")] = bad
    # Real wire framing validates the envelope. Evidence types are checked later.
    (row,) = runner._rows(encode(s.row), [s.row["case"]])
    with pytest.raises(Invalid, match=f"^{effect_error}$"):
        switch_effects.evaluate(s.case, row)
    with pytest.raises(Invalid, match=f"^{signal_error}$"):
        assess(s.root, s.case, row, _links(s))


def test_denied_command_can_still_have_a_complete_signal(sample):
    s = sample(0)
    s.row["events"][1]["body"]["shadow_ms"] = 0
    del s.row["events"][5:]
    s.row.update(chunks=[], speech=[])
    value = s.row["events"][4]["body"]["value"]
    value.update(admitted=False, reason="unrecognized_code", path=None)
    assert _score(s)["complete"]
    effect = switch_effects.evaluate(s.case, s.row)
    assert effect["denied"] and not (effect["admitted"] or effect["success"])
