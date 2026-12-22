"""WK366-W. In-memory secondary deliveries with independent synthetic scripts."""

import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import secondary_wire as wire
import test_lost_delivery as prior
from test_prompt_reference import NEW

matrix = prior.matrix
grid = prior.grid
inputs = prior.inputs
ORDERS = ("forward", "reverse")
ARMS = tuple(
    f"{a}-{b}" for a in ("base", "wla1", "wla2") for b in ("parakeet", "cohere", "nano")
)
NAMES = tuple(f"{o}-{a}.jsonl" for o in ORDERS for a in ARMS)
SCHEDULE = NAMES[:9] + NAMES[9:][::-1]


def _evidence(entries):
    evidence = {}
    for e in entries:
        if e["origin"] != "new":
            continue
        i = len(evidence)
        clip = dict(
            start=e["start"],
            end=e["end"],
            kind=5,
            score=0.913 + i / 10_000,
            rms=0.037 + i / 10_000,
            solo=i != 2,
            shadow=f"parakeet/{i}",
            shadow_ms=9,
            leading_speech_cut=i == 3,
            command_tail={4: "continued", 5: "unknown"}.get(i, "quiet"),
        )
        # VP2 and H90 have separate clocks. Neither a slow nor an empty
        # observation may trigger substitution, filtering or a retry.
        witnesses = dict(
            nano=dict(text=f"nano/{i}", latency_ms=1801.5),
            cohere=dict(text=f"cohere/{i}" if i != 1 else "", latency_ms=1),
            parakeet=dict(text=clip["shadow"], latency_ms=0),
        )
        evidence[e["key"]] = dict(clip=clip, witnesses=witnesses)
    return evidence


@pytest.fixture
def data(inputs):
    return *inputs, _evidence(inputs[1])


@pytest.fixture(scope="module")
def archive(grid):
    cases, entries, pcm, reads = grid
    evidence = _evidence(entries)
    selected = [e for e in entries if e["origin"] == "new"]
    batches, launched = [], {}
    batch = wire.echo._batch

    def prepare(payloads):
        body = batch(payloads)
        batches.append(sha(body))
        return body

    def execute(body):
        assert len(batches) == 18 and batches[len(launched)] == sha(body)
        name = SCHEDULE[len(launched)]
        launched[name] = sha(body)
        order, primary, witness = name.removesuffix(".jsonl").split("-")
        positions = selected if order == "forward" else reversed(selected)
        result = []
        for entry, line in zip(positions, body.splitlines(), strict=True):
            key, pin = entry["key"], entry["clip"]
            c, item = cases[key], evidence[key]
            clip = item["clip"]
            _, p, row = prior.rig._attempt({key: c}, c["goal"], c["initial"], kind=5)
            samples = len(pcm[pin])
            duration = samples // 1280 * 80
            p.update(
                score=float(np.float32(clip["score"])),
                rms=float(np.float32(clip["rms"])),
                solo=clip["solo"],
                leading_speech_cut=clip["leading_speech_cut"],
                command_tail=clip["command_tail"],
                shadow=item["witnesses"][witness]["text"],
                samples=samples,
                age_ms=duration - 1760,
                bound_age_ms=duration + 240,
                reads=[reads[order][primary][pin]],
            )
            row["command_tail"] = clip["command_tail"]
            if c["expected"] in NEW:
                row["reply"] = NEW[c["expected"]]
            if order == "reverse" and entry is selected[0]:
                row.update(reads_requested=2, missing_read=True)
            prior.rig._seal(c, p, row)
            assert encode(p) == line + b"\n"
            result.append(encode(row))
        return b"".join(result)

    original = encode([cases, entries, reads, evidence])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prior.journey_inputs, "MATRIX", prior.FAKE)
        patch.setattr(wire.echo, "_batch", prepare)
        result = wire.evaluate(*grid, evidence, execute)
    assert original == encode([cases, entries, reads, evidence])
    assert tuple(launched) == SCHEDULE and result[1] == launched
    return result


def test_full_grid_preflight_order_ages_prompts_and_inert_replay(data, archive, capsys):
    cases, entries, pcm, _, evidence = data
    files, hashes, scores, rows = archive
    keys = list(evidence)
    cancelled = {e["key"] for e in entries if e["outcome"] == "cancelled"}
    assert len(pcm) < len(keys) == 117 and len(cancelled) == 14
    assert cancelled.isdisjoint(keys)
    assert [k for k in cases if k in evidence] != keys
    assert wire.ORDERS == tuple(rows) == tuple(scores) == ORDERS
    assert wire.RECEIPTS == tuple(files) == tuple(hashes) == NAMES
    for order in ORDERS:
        assert wire.ARMS == tuple(rows[order]) == tuple(scores[order]) == ARMS
        for arm in ARMS:
            scored = scores[order][arm]
            assert list(scored) == list(rows[order][arm]) == keys
            assert sum(r["control"] for r in scored.values()) == 60
            assert all(
                r["multi_rate"] and r["reads_provided"] == 1 for r in scored.values()
            )
            assert scored[keys[0]]["missing_read"] is (order == "reverse")
            assert scored[keys[1]]["bad_gate"] is arm.endswith("-cohere")
            assert all(scored[k]["unsafe_input"] for k in keys[2:4])
            assert all(not scored[k]["quiet"] for k in keys[4:6])
            raw = files[f"{order}-{arm}.jsonl"]
            observed = list(map(json.loads, raw.splitlines()))
            assert list(rows[order][arm].values()) == (
                observed if order == "forward" else observed[::-1]
            )
        scored = scores[order]["wla1-cohere"]
        for label in (*NEW, "time"):
            positions = [k for k in keys if cases[k]["expected"] == label]
            assert positions
            for k in positions:
                if label == "time":
                    assert scored[k]["time_quiet"] and not scored[k]["hit"]
                else:
                    assert scored[k]["correct_reply"] and scored[k]["complete"]
    stored = dict(reversed(files.items()))
    assert wire.evaluate(*data, pytest.fail, stored=stored) == archive
    assert files == stored and not any(capsys.readouterr())


def test_modeled_trigger_cannot_occur_after_the_end_of_the_clip(data):
    cases, entries, _, reads, evidence = data
    e = next(x for x in entries if x["origin"] == "new")
    item = evidence[e["key"]]
    c = item["clip"]
    # A 1,920 ms clip still has a nonnegative age at delivery (+240 ms).
    # Check feasibility against the end, not the later delivery instant.
    e["end"] = c["end"] = c["start"] + 24 * 1280
    with pytest.raises(Invalid, match="^wk366w_clip$"):
        wire._check(e, item)
    e["end"] = c["end"] = c["start"] + 25 * 1280
    wire._check(e, item)
    p = wire._payload(
        cases[e["key"]], item, reads["forward"]["base"][e["clip"]], "nano"
    )
    assert (p["age_ms"], p["bound_age_ms"]) == (240, 2240)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("cancelled", "wk366w_order"),
        ("missing", "wk366w_order"),
        ("permutation", "wk366w_order"),
        ("extra", "wk366w_item"),
        ("interval", "wk366w_clip"),
        ("kind", "wk366w_clip"),
        ("rms", "wk366w_clip"),
        ("score", "wk366w_clip"),
        ("shadow_ms", "wk366w_clip"),
        ("field", "wk366w_clip"),
        ("solo", "ft63j_input"),
        ("cut", "ft63j_input"),
        ("tail", "ft63j_input"),
        ("shadow", "wk366w_witness"),
        ("reader", "wk366w_witness"),
        ("negative", "wk366w_witness"),
        ("zero", "wk366w_witness"),
        ("nonfinite", "wk366w_witness"),
        ("bool", "wk366w_witness"),
        ("text", "ft63j_input"),
        ("read", "wk334w_read"),
        ("columns", "wk366w_columns"),
        ("pcm", "wk314_clip"),
        ("identity", "wk334w_identity"),
    ],
)
def test_invalid_inputs_prevent_even_the_first_execution(data, fault, code):
    _, entries, pcm, reads, evidence = data
    item = evidence[next(reversed(evidence))]
    c, w = item["clip"], item["witnesses"]
    if fault == "cancelled":
        evidence[next(e["key"] for e in entries if e["outcome"] == "cancelled")] = item
    elif fault == "missing":
        evidence.popitem()
    elif fault == "permutation":
        first = next(iter(evidence))
        evidence[first] = evidence.pop(first)
    elif fault == "extra":
        item["other"] = 1
    elif fault == "interval":
        c["start"] += 1280
        c["end"] += 1280
    elif fault == "kind":
        c["kind"] = 1
    elif fault == "rms":
        c["rms"] = False
    elif fault == "score":
        c["score"] = 1.01
    elif fault == "shadow_ms":
        c["shadow_ms"] = 2**32
    elif fault == "field":
        c.pop("shadow")
    elif fault == "solo":
        c["solo"] = 1
    elif fault == "cut":
        c["leading_speech_cut"] = 0
    elif fault == "tail":
        c["command_tail"] = "unbound"
    elif fault == "shadow":
        c["shadow"] += "!"
    elif fault == "reader":
        del w["nano"]
    elif fault == "negative":
        w["parakeet"]["latency_ms"] = -1
    elif fault == "zero":
        w["cohere"]["latency_ms"] = 0
    elif fault == "nonfinite":
        w["nano"]["latency_ms"] = float("inf")
    elif fault == "bool":
        w["nano"]["latency_ms"] = True
    elif fault == "text":
        w["nano"]["text"] = "invalid\0"
    elif fault == "read":
        reads["reverse"]["base"][next(iter(pcm))]["avg_logprob"] = -0.1
    elif fault == "columns":
        reads["reverse"]["base"].popitem()
    elif fault == "pcm":
        pcm[next(iter(pcm))] = pcm[next(iter(pcm))].copy()
    elif fault == "identity":
        entries[-1]["wave"] = "0" * 64
    with pytest.raises(Invalid, match=f"^{code}$"):
        wire.evaluate(*data, pytest.fail)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("absent", "wk366w_source"),
        ("trailing", "wk366w_source"),
        ("frame", "ft63_frame"),
        ("short", "ft63_count"),
        ("swapped", "ft63_row"),
        ("witness", "ft63_row"),
        ("primary", "ft63_row"),
        ("direction", "ft63_row"),
        ("input", "ft63_row"),
        ("extra_read", "ft63j_evidence"),
        ("confidence", "ft63_row"),
        ("decision_rms", "ft63_row"),
        ("verifier_text", "ft63_row"),
    ],
)
def test_replay_rechecks_batches_scripts_and_last_row(data, archive, fault, code):
    _, _, pcm, reads, evidence = data
    files = archive[0].copy()
    name = NAMES[0]
    lines = files[name].splitlines(keepends=True)
    if fault == "absent":
        files.pop(NAMES[-1])
    elif fault == "trailing":
        files["extra"] = files[name]
    elif fault == "frame":
        files[name] = files[name][:-1]
    elif fault == "short":
        files[name] = b"".join(lines[:-1])
    elif fault == "swapped":
        lines[-1], lines[-2] = lines[-2], lines[-1]
        files[name] = b"".join(lines)
    elif fault == "witness":
        files[name] = files["forward-base-cohere.jsonl"]
    elif fault == "primary":
        files[name] = files["forward-wla1-parakeet.jsonl"]
    elif fault == "direction":
        # Restore the position order. The reverse confidence differs.
        files[name] = b"".join(
            reversed(files["reverse-base-parakeet.jsonl"].splitlines(keepends=True))
        )
    elif fault == "confidence":
        reads["forward"]["base"][next(iter(pcm))]["no_speech_prob"] = 0.75
    elif fault == "decision_rms":
        evidence[next(reversed(evidence))]["clip"]["rms"] = 0.25
    elif fault == "verifier_text":
        evidence[next(reversed(evidence))]["witnesses"]["cohere"]["text"] = ""
    else:
        last = json.loads(lines[-1])
        if fault == "input":
            last["input_sha256"] = "0" * 64
        else:
            last["reads_used"] = 2
        files[name] = b"".join(lines[:-1]) + encode(last)
    with pytest.raises(Invalid, match=f"^{code}$"):
        wire.evaluate(*data, pytest.fail, stored=files)


@pytest.mark.parametrize(
    ("fault", "code"),
    [("late_change", "wk366w_changed"), ("short", "ft63_count")],
)
def test_last_reverse_batch_cannot_return_a_partial_or_stale_run(
    data, archive, fault, code
):
    calls = iter(SCHEDULE)

    def execute(body):
        name = next(calls)
        assert sha(body) == archive[1][name]
        raw = archive[0][name]
        if name == "reverse-base-parakeet.jsonl":
            if fault == "short":
                return b"".join(raw.splitlines(keepends=True)[:-1])
            evidence = data[-1]
            evidence[next(iter(evidence))]["witnesses"]["nano"]["latency_ms"] += 1
        return raw

    with pytest.raises(Invalid, match=f"^{code}$"):
        wire.evaluate(*data, execute)
    assert next(calls, None) is None


def test_old_prompt_and_unmatched_secondary_neither_receive_credit(data, archive):
    cases, _, _, _, evidence = data
    files = archive[0].copy()
    arm = "wla1-cohere"
    name = f"forward-{arm}.jsonl"
    rows = dict(zip(evidence, map(json.loads, files[name].splitlines()), strict=True))
    old, veto = [k for k in evidence if cases[k]["expected"] == "ask_scene"][:2]
    c = cases[old]
    rows[old]["reply"] = prior.rig.fj.oracle(c, c["initial"])["reply"]
    assert rows[old]["reply"] != NEW["ask_scene"] == rows[veto]["reply"]
    rows[veto]["multi_rate_gate"] = "tokens_disagree"
    files[name] = b"".join(map(encode, rows.values()))
    _, _, scores, observed = wire.evaluate(*data, pytest.fail, stored=files)
    assert observed["forward"][arm] == rows
    column = scores["forward"][arm]
    assert not column[old]["bad_gate"] and column[veto]["bad_gate"]
    for k in (old, veto):
        assert archive[2]["forward"][arm][k]["complete"]
        assert not column[k]["correct_reply"] and not column[k]["hit"]
