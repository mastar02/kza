"""HX923. In-memory BA1 manifests and FT63 receipts without a binary."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
from temporal_reads_frame import frame
import temporal_reads_simulator as sim
from test_boundary_trace import _manifest
import test_delivery_echo_receipts as rig
from test_prompt_reference import NEW
from test_temporal_reads_frame import _clip, _row


def _entry(case, kind=5):
    c = case | fj._annotation(case)
    clip = _clip(kind=kind) | dict(
        solo=True, leading_speech_cut=False, command_tail="quiet"
    )
    p = frame(case, clip, _row(clip, c["text"]), c["text"])["nano"]
    _, _, r = rig._attempt({c["id"]: c}, c["goal"], c["initial"], kind=kind)
    if c["expected"] in NEW:
        r["reply"] = NEW[c["expected"]]
    r.update(key=p["key"], input_sha256=sha(encode(p)[:-1]))
    return p, r


def _occ(i):
    return sha(encode(["synthetic occurrence", i]))


@pytest.fixture(scope="module")
def bank():
    return {c["id"]: c for split in fj.SPLITS for c in _manifest(split)}


def _trial(cases):
    scripts, replies = {}, {}
    for i, (k, c) in enumerate(cases.items()):
        p, r = _entry(c, kind=5 if i % 2 else 1)
        scripts[_occ(i)] = k, p
        replies[p["key"]] = r

    def execute(body):
        return b"".join(
            encode(replies[json.loads(line)["key"]]) for line in body.splitlines()
        )

    return scripts, execute


def test_complete_population_first_partial_and_reopen_in_run_order(bank, monkeypatch):
    scripts, execute = _trial(dict(reversed(bank.items())))
    before = encode([list(bank.items()), list(scripts.items())])
    prepare = sim.echo._batch
    built, sent = [], []

    def batch(payloads):
        body = prepare(payloads)
        built.append(body)
        return body

    def run(body):
        assert len(built) == 3 and body == built[len(sent)]
        sent.append(body)
        return execute(body)

    with monkeypatch.context() as m:
        m.setattr(sim.echo, "_batch", batch)
        result = sim.evaluate(bank, scripts, run)
    files, inputs, scores, rows = result
    assert len(sent) == 3 and [len(body.splitlines()) for body in sent] == [
        512,
        512,
        180,
    ]
    assert b"".join(sent) == b"".join(encode(p) for _, p in scripts.values())
    assert list(files) == list(inputs) == [f"batch-{i:04d}.jsonl" for i in range(3)]
    assert list(inputs.values()) == [sha(body) for body in sent]
    assert list(rows) == list(scores) == list(scripts)
    assert len(rows) == 1204 and sum(s["control"] for s in scores.values()) == 982
    assert sum(s["multi_rate"] for s in scores.values()) == 602
    clarifications = set()
    for occurrence, (k, p) in scripts.items():
        score, row = scores[occurrence], rows[occurrence]
        expected = bank[k]["expected"]
        assert row["key"] == p["key"]
        assert score["hit"] == score["complete"] == (expected not in ("none", "time"))
        assert score["time_quiet"] == (expected == "time")
        if expected in NEW:
            assert row["reply"] == NEW[expected] and score["correct_reply"]
            clarifications.add(expected)
    assert clarifications == NEW.keys()
    saved = dict(reversed(files.items()))
    assert sim.evaluate(bank, scripts, pytest.fail, saved) == result
    assert before == encode([list(bank.items()), list(scripts.items())])


def test_repeated_wave_and_identical_bodies_still_get_fresh_attempts(bank):
    k = "tune-0-001-0"
    case = bank[k]
    p, r = _entry(case)
    other, reply = _entry(case, kind=1)
    scripts = {_occ(i): (k, script) for i, script in enumerate([p, p, other])}
    retry = r | dict(reads_requested=2, missing_read=True)
    results = iter([r, retry, reply])
    files, inputs, scores, rows = sim.evaluate(
        {k: case}, scripts, lambda _: encode(next(results))
    )
    assert list(inputs.values()) == [sha(encode(q)) for q in (p, p, other)]
    assert list(files.values()) == [encode(row) for row in (r, retry, reply)]
    assert list(rows.values()) == [r, retry, reply]
    assert [score["complete"] for score in scores.values()] == [True, False, True]
    assert scores[_occ(1)]["missing_read"] and not scores[_occ(1)]["hit"]
    assert sim.evaluate({k: case}, scripts, None, files)[2:] == (scores, rows)


def test_byte_limit_closes_a_batch_before_the_next_line(bank, monkeypatch):
    cases = dict(list(bank.items())[:3])
    scripts, _ = _trial(cases)
    first, second, last = [encode(p) for _, p in scripts.values()]
    # Exercise the actual FT63 input limit without constraining output frames.
    monkeypatch.setattr(sim.echo.stage, "LIMIT", len(first + second))
    plan = list(sim._blocks(_cases_with_labels(cases), scripts))
    assert [body for _, _, body in plan] == [first + second, last]


def _cases_with_labels(cases):
    return {k: c | fj._annotation(c) for k, c in cases.items()}


def test_no_occurrences_no_process_or_files(bank):
    assert sim.evaluate(bank, {}, pytest.fail) == ({}, {}, {}, {})
    assert sim.evaluate({}, {}, pytest.fail, {}) == ({}, {}, {}, {})
    with pytest.raises(Invalid, match="^hx923_source$"):
        sim.evaluate(bank, {}, pytest.fail, {"batch-0000.jsonl": b""})


@pytest.fixture
def small(bank):
    cases = deepcopy(dict(list(bank.items())[:3]))
    scripts, execute = _trial(cases)
    files = sim.evaluate(cases, scripts, execute)[0]
    return cases, scripts, execute, files


@pytest.mark.parametrize(
    "error", ["pair", "digest", "wave", "null", "seal", "other", "case"]
)
def test_last_invalid_occurrence_blocks_every_execution(small, error):
    cases, scripts, _, _ = small
    k, p = next(iter(scripts.values()))
    tail = _occ(3)
    scripts[tail] = k, deepcopy(p)
    if error == "pair":
        scripts[tail] = [k, p]
    elif error == "digest":
        scripts[tail.upper()] = scripts.pop(tail)
    elif error == "wave":
        scripts[tail] = "unknown", p
    elif error == "null":
        scripts[tail] = k, None
    elif error == "seal":
        scripts[tail][1]["score"] = 0.5
    elif error == "other":
        scripts[tail] = next(reversed(cases)), p
    else:
        cases[k]["id"] = next(reversed(cases))
    with pytest.raises(Invalid):
        sim.evaluate(cases, scripts, pytest.fail)


@pytest.mark.parametrize(
    "change",
    [
        dict(model="turn_on"),
        dict(initial="off_on"),
        dict(age_ms=12),
        dict(bound_age_ms=3601),
        dict(ambiguous=True),
        dict(shadow="unavailable"),
        dict(score=0.9),
        dict(retry=True),
    ],
)
def test_valid_generic_ft63_script_is_not_necessarily_hx919(small, change):
    cases, scripts, _, _ = small
    k, p = next(iter(scripts.values()))
    if change.get("retry"):
        p["reads"] *= 2
    else:
        p.update(change)
    rig._seal(cases[k], p, {})
    sim.echo.receipts._payload(_cases_with_labels(cases)[k], p)
    with pytest.raises(Invalid, match="^hx923_script$"):
        sim.evaluate(cases, scripts, pytest.fail)


@pytest.mark.parametrize(
    "error,code",
    [
        ("missing", "hx923_source"),
        ("extra", "hx923_source"),
        ("type", "hx923_source"),
        ("framing", "ft63_frame"),
        ("drop", "ft63_count"),
        ("order", "ft63_row"),
        ("rebind", "ft63_row"),
        ("evidence", "ft63j_evidence"),
        ("malformed", "ft63_record"),
    ],
)
def test_reopen_rejects_missing_corrupt_or_reordered_output(small, error, code):
    cases, scripts, _, files = small
    name, raw = next(iter(files.items()))
    a, b, c = raw.splitlines(keepends=True)
    if error == "missing":
        files.clear()
    elif error == "extra":
        files["batch-0001.jsonl"] = raw
    elif error == "type":
        files[name] = bytearray(raw)
    elif error == "framing":
        files[name] = raw[:-1]
    elif error == "drop":
        files[name] = a + b
    elif error == "order":
        files[name] = a + c + b
    elif error == "malformed":
        files[name] = a + b + b"{\n"
    else:
        change = (
            dict(input_sha256="0" * 64) if error == "rebind" else dict(reads_used=0)
        )
        files[name] = a + b + encode(json.loads(c) | change)
    with pytest.raises(Invalid, match=f"^{code}$"):
        sim.evaluate(cases, scripts, pytest.fail, files)


@pytest.mark.parametrize(
    "error", ["case", "order", "pair", "script", "file", "type", "reads"]
)
def test_reopen_rechecks_all_inputs_after_scoring(small, monkeypatch, error):
    cases, scripts, _, files = small
    original = sim.echo.evaluate

    def changed(*args):
        results = original(*args)
        k = next(iter(scripts))
        if error == "case":
            cases[next(iter(cases))]["seed"] += 1
        elif error == "order":
            scripts[k] = scripts.pop(k)
        elif error == "pair":
            scripts[k] = list(scripts[k])
        elif error == "script":
            scripts[k] = (*scripts[k][:1], {})
        elif error == "reads":
            p = scripts[k][1]
            scripts[k] = (scripts[k][0], dict(p, reads=tuple(p["reads"])))
        elif error == "file":
            files.clear()
        else:
            name = next(iter(files))
            files[name] = bytearray(files[name])
        return results

    monkeypatch.setattr(sim.echo, "evaluate", changed)
    with pytest.raises(Invalid, match="^hx923_changed$"):
        sim.evaluate(cases, scripts, pytest.fail, files)


def test_513_indistinguishable_occurrences_are_never_deduplicated(bank):
    k = "tune-0-001-0"
    p, row = _entry(bank[k])
    scripts = {_occ(i): (k, p) for i in range(513)}
    body, response = encode(p), encode(row)
    calls = 0

    def execute(actual):
        nonlocal calls
        calls += 1
        assert actual == body
        return response

    files, inputs, scores, rows = sim.evaluate({k: bank[k]}, scripts, execute)
    assert calls == len(files) == len(inputs) == 513
    assert list(scores) == list(rows) == list(scripts)
    assert all(s["complete"] for s in scores.values())
    assert len({id(r) for r in rows.values()}) == 513
    assert set(inputs.values()) == {sha(body)}


def test_empty_witness_keeps_an_accidental_action_visible(bank):
    k = "tune-0-001-0"
    p, row = _entry(bank[k])
    p["shadow"] = ""
    rig._seal(bank[k], p, row)
    _, _, scores, rows = sim.evaluate(
        {k: bank[k]}, {_occ(0): (k, p)}, lambda _: encode(row)
    )
    s = scores[_occ(0)]
    assert rows[_occ(0)] == row and s["posts"] == 1
    assert s["accidental"] and s["bad_gate"] and not s["hit"]


def test_execution_with_changed_agenda_cannot_return_results(small):
    cases, scripts, execute, _ = small

    def changed(body):
        first = next(iter(scripts))
        scripts[_occ(900)] = scripts.pop(first)
        return execute(body)

    with pytest.raises(Invalid, match="^hx923_changed$"):
        sim.evaluate(cases, scripts, changed)


def test_resealed_substitution_between_identical_attempts_is_not_the_sent_input(bank):
    k = "tune-0-001-0"
    case = bank[k]
    p, row = _entry(case)
    scripts = {_occ(i): (k, p) for i in range(2)}
    original, body = deepcopy(p), encode(p)
    sent = []

    def substitute(actual):
        assert actual == body
        sent.append(actual)
        if len(sent) == 1:
            p["reads"][0]["text"] = ""
            replacement = row.copy()
            rig._seal(case, p, replacement)
            assert replacement["input_sha256"] != sha(body[:-1])
            return encode(replacement)
        # A final stamp alone allowed a substituted score and failed on replay.
        p.update(original)
        return encode(row)

    with pytest.raises(Invalid, match="^ft63_row$"):
        sim.evaluate({k: case}, scripts, substitute)
    assert sent == [body]


@pytest.mark.parametrize("change", ["case", "read"])
@pytest.mark.parametrize("restore", [True, False])
def test_scoring_uses_preflight_snapshot_and_rechecks_the_caller(bank, change, restore):
    k = "tune-0-001-0"
    cases = _cases_with_labels({k: bank[k]})
    p, row = _entry(cases[k])
    scripts = {_occ(i): (k, p) for i in range(2)}
    body, reply = encode(p), encode(row)
    expected = sim.evaluate(cases, scripts, lambda _: reply)
    target, field = (cases[k], "id") if change == "case" else (p["reads"][0], "text")
    value = target[field]
    sent = []

    def execute(actual):
        sent.append(actual)
        if len(sent) == 1:
            target[field] = ""
        elif restore:
            target[field] = value
        return reply

    if restore:
        result = sim.evaluate(cases, scripts, execute)
        assert (
            result == expected == sim.evaluate(cases, scripts, pytest.fail, result[0])
        )
    else:
        with pytest.raises(Invalid, match="^hx923_changed$"):
            sim.evaluate(cases, scripts, execute)
    assert sent == [body, body]


@pytest.mark.parametrize("convert", [bytearray, memoryview])
def test_execution_requires_immutable_receipt_bytes(small, convert):
    cases, scripts, execute, _ = small
    with pytest.raises(Invalid, match="^ft63_frame$"):
        sim.evaluate(cases, scripts, lambda body: convert(execute(body)))


def test_private_copy_must_match_the_first_stamp_before_execution(small, monkeypatch):
    cases, scripts, _, _ = small

    def during_snapshot(inputs):
        manifest, schedule = deepcopy(inputs)
        # A valid schedule on its own, but different from both outer stamps.
        return manifest, dict(reversed(schedule.items()))

    monkeypatch.setattr(sim, "deepcopy", during_snapshot)
    with pytest.raises(Invalid, match="^hx923_snapshot$"):
        sim.evaluate(cases, scripts, pytest.fail)
