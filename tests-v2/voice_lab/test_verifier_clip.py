"""WT453. Generated S16 ramps and synthetic WT307 client/server receipts."""

from copy import deepcopy

import numpy as np
import pytest

import adapted_bracket
import adapted_pair as adapted
from experiment import Invalid
from hybrid_run import sha
import journey_join as rpc
import test_journey_onset as synthetic
from verifier_clip import extract

inventory = synthetic.inventory
F = synthetic.F


@pytest.fixture
def sample(inventory, tmp_path):
    cases, _, wavs, signals = inventory
    root = tmp_path.resolve()
    (root / "tune").mkdir()

    def make(key=synthetic.OFF, *, kind=5, reread=False, **options):
        case = deepcopy(cases[key])
        (root / "tune" / f"{key}.wav").write_bytes(wavs[key])
        (row,), calls = synthetic._batch((cases, signals), key, kind=kind, **options)
        for e in row["events"]:
            if e["event"] == "publication":
                e["body"].update(continues=False, parent="")
                if e["body"]["kind"] == 5:
                    e["body"].update(shadow="Otra lectura", shadow_ms=181)
            if e["us"] is not None:
                e["us"] += 1500
        if reread:
            # A genuine second client/server match before the turn. TIME
            # has no tail RPC whose reference could move on insertion.
            events = row["events"]
            assert key == synthetic.TIME
            begin, reply = deepcopy(events[2:4])
            reply["body"].update(start=4, text="Segunda hipótesis")
            events[4:4] = [begin, reply]
            calls = synthetic.server(
                calls["calls"][0],
                dict(calls["calls"][0], text_sha256=sha("Segunda hipótesis".encode())),
            )
        row["events"].append(
            dict(
                event="feed_end",
                us=11999,
                body=dict(end_before_us=12000, end_after_us=12000),
            )
        )
        (joined,) = rpc.join([row], calls)
        (item,) = adapted.prompt.analyze(root, cases, [row], calls)
        reading = adapted.pj._reading(case, row, item, {})
        _, baseline = adapted._bounded(row, item, reading, adapted_bracket.check(row))
        return root, case, row, joined, baseline

    return make


@pytest.mark.parametrize(
    "key,kind,lo,first",
    [(synthetic.OFF, 1, 30, ""), (synthetic.VARIANT, 5, 31, "  Primera literal  ")],
)
def test_bound_rpc_and_immutable_exact_samples(sample, inventory, key, kind, lo, first):
    args = sample(
        key, kind=kind, earlier=True, warning=True, ambiguity=True, lo=lo, hyp=first
    )
    before = deepcopy(args)
    record = extract(*args)
    assert args == before
    assert record.keys() == {"entry", "item", "pcm", "shadow_ms"}
    raw = inventory[3][key][lo * F : 56 * F].tobytes()
    assert record["entry"] == dict(
        key=sha(raw),
        kind=kind,
        begin=lo * F,
        end=56 * F,
        complete=lo == 30,
        leading_cut=True,
        ambiguous=True,
    )
    pcm = record["pcm"]
    assert pcm.ndim == 1 and pcm.dtype.str == "<f4" and pcm.flags.c_contiguous
    assert pcm.tobytes() == raw == pcm.base and not pcm.flags.writeable
    with pytest.raises(ValueError):
        pcm.setflags(write=True)
    item = record["item"]
    assert item["trace"]["prior_publications"] == 1
    assert item["trace"]["unrepresentable"] == []
    assert item["kind"] == kind and item["leading_speech_cut"] and item["ambiguous"]
    assert item["samples"] == len(pcm)
    assert item["reads"] == [
        dict(
            text=first,
            avg_logprob=-0.5,
            compression_ratio=1.0,
            no_speech_prob=float(np.float32(0.2)),
        )
    ]
    assert item["shadow"] == ("Otra lectura" if kind == 5 else "")
    assert record["shadow_ms"] == (181 if kind == 5 else 0)
    assert item["command_tail"] == "quiet"
    assert (item["age_ms"], item["bound_age_ms"]) == (1, 2)


@pytest.mark.parametrize("kind", [None, 2, 3])
def test_an_ambient_or_missing_publication_is_not_a_command(sample, kind):
    args = sample(kind=kind)
    assert extract(*args) is None
    args[4]["bits"]["command"] = True
    with pytest.raises(Invalid, match="ft59a_count"):
        extract(*args)


def test_no_command_cannot_hide_an_attempt_or_a_turn(sample):
    root, case, row, joined, baseline = sample(kind=None)
    _, _, published, _, _ = sample()
    start = next(e for e in published["events"] if e["event"] == "asr")
    turn = next(e for e in published["events"] if e["event"] == "turn")
    row["events"].insert(1, start)
    with pytest.raises(Invalid, match="wt453_attempts"):
        extract(root, case, row, joined, baseline)
    row["events"][1] = turn
    with pytest.raises(Invalid, match="wt453_admission"):
        extract(root, case, row, joined, baseline)


def test_not_required_is_unknown_and_lost_consent_keeps_all_reasons(sample):
    args = sample(synthetic.TIME)
    result = extract(*args)
    assert result["item"]["trace"]["tail"] == "not_required"
    assert result["item"]["command_tail"] == "unknown"
    row = args[2]
    row["consent_continuous"] = False
    row["events"][1]["body"].update(continues=True, parent="synthetic-parent")
    blocked = extract(*args)
    trace = result["item"]["trace"]
    assert blocked["item"] == dict(
        trace=dict(trace, unrepresentable=["continuation", "parent", "session"])
    )
    assert blocked["entry"] == result["entry"] and blocked["shadow_ms"] == 181
    assert blocked["pcm"].tobytes() == result["pcm"].tobytes()


@pytest.mark.parametrize(
    "state, observed", [(0, "unknown"), (2, "continued"), (None, "expired")]
)
def test_preserve_observed_tail_and_expired_trace(sample, state, observed):
    args = sample()
    end = next(e for e in args[2]["events"] if e["event"] == "tail_end")
    end["body"].update(state=state, error=4 if state is None else None)
    args[4]["labels"]["tail"] = observed
    item = extract(*args)["item"]
    assert item["trace"]["tail"] == observed
    if state is None:
        assert item.keys() == {"trace"}
        assert item["trace"]["unrepresentable"] == ["tail_expired"]
    else:
        assert item["command_tail"] == observed


def test_two_serial_calls_do_not_let_the_second_repair_the_first(sample):
    args = sample(synthetic.TIME, hyp="", reread=True)
    links = args[3]
    output = extract(*args)["item"]
    assert output["trace"]["live_reread"] == "same"
    assert [r["text"] for r in output["reads"]] == ["", "Segunda hipótesis"]
    links.reverse()
    with pytest.raises(Invalid, match="wt453_link"):
        extract(*args)
    links.reverse()
    links[0]["call"], links[1]["call"] = links[1]["call"], links[0]["call"]
    with pytest.raises(Invalid, match="wt453_link"):
        extract(*args)


@pytest.mark.parametrize(
    "fields",
    [
        dict(paired=1),
        dict(paired=False),
        dict(call=False),
        dict(call=None),
        dict(finish=3.0),
        dict(start=0),
        dict(finish=8),
        dict(reasons=["ambiguous"]),
    ],
)
def test_reject_link_drift_before_dereferencing_it(sample, fields):
    args = sample()
    args[3][0].update(fields)
    with pytest.raises(Invalid, match="wt453_link"):
        extract(*args)


@pytest.mark.parametrize(
    "change,why",
    [
        (lambda c, r, b: c.update(text="Nexa, otra referencia."), "fj_invalid"),
        (lambda c, r, b: c.update(room="living"), "wt453_case"),
        (lambda c, r, b: c.update(sha256="a" * 64), "sm1_changed"),
        (lambda c, r, b: r["case"].update(scene="tie"), "wt453_case"),
        (lambda c, r, b: b["condition"].update(initial="invalid"), "ft59a_binding"),
        (lambda c, r, b: b["bits"].update(coverage=1), "ft59a_location"),
        (lambda c, r, b: b["bits"].update(ambiguous=True), "ft59a_location"),
        (lambda c, r, b: b["bits"].update(admitted=False), "wt453_admission"),
        (lambda c, r, b: b["decisions"][0].update(admitted=False), "ft63i_turn"),
        (lambda c, r, b: b["labels"].update(tail="unknown"), "ft63i_tail"),
        (lambda c, r, b: r["audio"]["rooms"][0].update(published=0), "wt453_count"),
        (
            lambda c, r, b: r["events"][2]["body"].update(pcm_sha256="0" * 64),
            "ft59t_read",
        ),
        (lambda c, r, b: r["events"][3]["body"].update(start=True), "fj_rpc_reference"),
        (lambda c, r, b: r["events"][3].update(us=1), "ft59t_rpc"),
    ],
)
def test_reject_mixed_authority_and_receipts(sample, change, why):
    root, case, row, links, baseline = sample()
    change(case, row, baseline)
    with pytest.raises(Invalid, match=why):
        extract(root, case, row, links, baseline)


@pytest.mark.parametrize(
    "fields,why",
    [
        (dict(kind=True), "ft59a_kind"),
        (dict(kind=4), "ft59a_kind"),
        (dict(shadow_ms=0.0), "ft63i_publication"),
        (dict(leading_speech_cut=1), "ft59a_location"),
        (dict(room="living"), "ft59a_location"),
        (dict(samples=26 * F - 1), "ft59a_location"),
        (dict(pcm_sha256="b" * 64), "ft59a_location"),
    ],
)
def test_reject_inexact_publication(sample, fields, why):
    args = sample()
    args[2]["events"][1]["body"].update(fields)
    with pytest.raises(Invalid, match=why):
        extract(*args)


def test_reject_multiple_deliveries_and_multiple_alignments(sample):
    root, case, row, links, baseline = sample()
    events = row["events"]
    events.append(deepcopy(events[1]))
    with pytest.raises(Invalid, match="ft59a_count"):
        extract(root, case, row, links, baseline)
    events.pop()
    path = root / case["split"] / f'{case["id"]}.wav'
    raw = bytearray(path.read_bytes())
    raw[44 + 70 * F * 2 : 44 + 96 * F * 2] = raw[44 + 30 * F * 2 : 44 + 56 * F * 2]
    path.write_bytes(raw)
    case["sha256"] = sha(raw)
    with pytest.raises(Invalid, match="ft59a_location"):
        extract(root, case, row, links, baseline)


@pytest.mark.parametrize("latency", [0, 1799, 1800, 1801])
def test_empty_shadow_and_latency_are_observations_not_a_gate(sample, latency):
    args = sample()
    args[2]["events"][1]["body"].update(shadow="", shadow_ms=latency)
    result = extract(*args)
    assert result["entry"]["kind"] == result["item"]["kind"] == 5
    assert result["item"]["shadow"] == ""
    assert result["shadow_ms"] == latency
