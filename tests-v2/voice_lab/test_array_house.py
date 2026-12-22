"""AR369. Synthetic simultaneous tapes, scripted reads and inert receipts."""

from itertools import product
import json

import pytest

import array_decisions_receipts as receipts
import array_house as house
from experiment import Invalid
from hybrid_run import encode, sha
from test_array_alternate_score import _Fixture
from test_array_decisions import _answer

ARMS = ("base", "wla1", "wla2")
ORDERS = ("forward", "reverse")
ROLES = ("winner", "witness")
CELLS = tuple(product(ORDERS, ARMS, ROLES))
NAMES = tuple("-".join(c) + ".jsonl" for c in CELLS)
SCHEDULE = CELLS[:6] + CELLS[6:][::-1]
ROOMS = ("escritorio", "living", "cocina", "hall")


def _grid():
    grid = _Fixture()
    meta = [[] for _ in grid.slots]

    def add(i, winner, witness, *, start=0, size=38400, tail="quiet", **flags):
        event = grid.add(
            i,
            ["Nexa, apagá la luz", "", "Nexa, prendé la luz", "otro\ntexto"],
            start=start,
            size=size,
            winner=winner,
            witness=witness,
            detected=(winner,),
        )
        event.update(flags)
        meta[i].append(
            dict(
                kind=4 if event["recovered"] else 1,
                command_tail=tail,
                score=1.0 if i == 0 else 0.913,
                rms=0.0 if i == 0 else 0.0321,
            )
        )

    # The second publication starts earlier. The last two are indistinguishable
    # except for their publication indices. Neither sorting nor dedup is valid.
    add(0, 3, 0, start=2560, solo=True)
    for _ in range(2):
        add(0, 1, 2, recovered=True, ambiguous=True, clipped=True, tail="continued")
    add(1, 0, None, size=640)
    add(8, 2, 1, size=112000)
    add(40, 2, None, size=39040, tail="unknown")
    add(73, 0, 2, ambiguous=True)
    add(1391, 1, 3)
    cases, slots, pcm, tapes = grid.inputs()
    for i, cell in enumerate(product(ARMS, ORDERS)):
        for j, r in enumerate(tapes[cell]):
            r.update(
                avg_logprob=-(j + 1) / 32,
                no_speech_prob=i / 16,
                compression_ratio=1.0 + (i + j) / 64,
            )
    return cases, slots, pcm, tapes, meta


@pytest.fixture
def data():
    return _grid()


def _reply(body):
    digest = sha(body)
    return b"".join(
        encode(_answer(json.loads(line), digest)) for line in body.splitlines()
    )


@pytest.fixture(scope="module")
def archive():
    return house.evaluate(*_grid(), _reply)


def test_preflight_all_traversals_and_validate_original_publication_order(
    data, monkeypatch, capsys
):
    _, slots, _, tapes, meta = data
    before = encode([slots, sorted(tapes.items()), meta])
    prepared, received = [], {}
    batch = house._batch

    def prepare(requests):
        body = batch(requests)
        prepared.append(body)
        return body

    def execute(body):
        assert len(prepared) == 12 and prepared[len(received)] == body
        cell = SCHEDULE[len(received)]
        order, arm, role = cell
        # Both arbitration directions appear in each CT2 order.
        indices = [0, 1, 8, 40, 73, 1391]
        if order == "reverse":
            indices.reverse()
        positions = [(i, j) for i in indices for j in range(len(meta[i]))]
        rows = list(map(json.loads, body.splitlines()))
        assert len(rows) == len({r["id"] for r in rows}) == 8
        assert "apagá".encode() in body
        expected = []
        by_key = {r["key"]: r for r in tapes[arm, order]}
        for (i, j), row in zip(positions, rows, strict=True):
            event = slots[i]["events"][j]
            pick = event[role]
            if pick is None:
                pick = event["winner"]
            read = by_key[event["peers"][pick]]
            packet = dict(
                schema="nexa-array-brain-v1",
                id=f"array-ar369-{i:04d}-{j:03d}",
                room=ROOMS[event["winner"]],
                shadow="",
                ambiguous=event["ambiguous"],
                leading_speech_cut=event["clipped"],
                solo=event["solo"],
                samples=event["samples"],
                initial_on=i in (8, 1391),
                reads=[
                    {
                        k: read[k]
                        for k in (
                            "text",
                            "compression_ratio",
                            "no_speech_prob",
                            "avg_logprob",
                        )
                    }
                ],
                **meta[i][j],
            )
            assert row == packet
            expected.append(
                json.dumps(
                    packet, ensure_ascii=False, separators=(",", ":"), sort_keys=True
                )
                + "\n"
            )
        assert body == "".join(expected).encode()
        received[cell] = body, dict(zip(positions, rows, strict=True))
        return _reply(body)

    monkeypatch.setattr(house, "_batch", prepare)
    files, inputs, results = house.evaluate(*data, execute)
    assert before == encode([slots, sorted(tapes.items()), meta])
    assert not any(capsys.readouterr())
    assert (house.ORDERS, house.ARMS, house.ROLES) == (ORDERS, ARMS, ROLES)
    assert tuple(received) == SCHEDULE
    assert tuple(inputs) == tuple(files) == house.RECEIPTS == NAMES
    assert tuple(results) == CELLS
    for cell, name in zip(CELLS, NAMES, strict=True):
        body, expected = received[cell]
        assert inputs[name] == sha(body)
        assert files[name] == _reply(body)
        assert list(map(len, results[cell])) == list(map(len, meta))
        for (i, j), packet in expected.items():
            assert results[cell][i][j] == receipts.validate(
                _answer(packet, sha(body)), packet, sha(body)
            )
    for order, arm in product(ORDERS, ARMS):
        winners, witnesses = [received[order, arm, r][1] for r in ROLES]
        assert winners[1, 0] == witnesses[1, 0]
        assert winners[40, 0] == witnesses[40, 0]
        assert witnesses[0, 0]["room"] == "hall"
        assert (
            winners[8, 0]["reads"][0]["text"]
            and not witnesses[8, 0]["reads"][0]["text"]
        )
        assert witnesses[0, 0]["reads"][0]["text"] == "Nexa, apagá la luz"
        for pos, original in winners.items():
            assert witnesses[pos] == dict(original, reads=witnesses[pos]["reads"])


def test_inert_replay_preserves_contradictions_and_missing_reads(data, archive):
    files, _, _ = archive
    stored = dict(reversed(files.items()))
    assert house.evaluate(*data, pytest.fail, stored=stored) == archive
    lines = files[NAMES[0]].splitlines(keepends=True)
    first = json.loads(lines[0])
    assert first["confirmed"]
    first.update(reads_requested=2, missing_read=True)
    stored[NAMES[0]] = encode(first) + b"".join(lines[1:])
    _, _, result = house.evaluate(*data, None, stored=stored)
    modified = result[CELLS[0]][0][0]
    assert modified["missing_read"] and modified["contradicted_confirmation"]
    assert not modified["verified"]


def test_no_witness_produces_identical_lots_without_skipping_either_role(data):
    for slot in data[1]:
        for event in slot["events"]:
            event["witness"] = None
    sent = []

    def execute(body):
        sent.append(body)
        return _reply(body)

    files, inputs, results = house.evaluate(*data, execute)
    assert len(sent) == 12
    for order, arm in product(ORDERS, ARMS):
        a, b = (f"{order}-{arm}-{r}.jsonl" for r in ROLES)
        assert inputs[a] == inputs[b] and files[a] == files[b]
        assert results[order, arm, "winner"] == results[order, arm, "witness"]


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("kind", 4),
        ("kind", True),
        ("kind", 1.0),
        ("score", -1e-8),
        ("score", 1.00000001),
        ("score", float("nan")),
        ("score", True),
        ("rms", float("inf")),
        ("rms", -1.0),
        ("rms", 1),
        ("rms", None),
        ("command_tail", "unavailable"),
        ("command_tail", False),
        ("shadow", ""),
    ],
)
def test_last_metadata_is_strict_before_any_execution(data, field, bad):
    data[-1][-1][0][field] = bad
    with pytest.raises(Invalid, match="^ar369_metadata$"):
        house.evaluate(*data, pytest.fail)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("slots", "ar369_slots"),
        ("hole", "ar369_events"),
        ("extra", "ar369_events"),
        ("missing", "ar369_metadata"),
        ("recovered", "ar369_metadata"),
        ("wrong_role", "ar226_role"),
        ("tape_key", "wt102_row"),
        ("late_read", "wt102_wire"),
        ("missing_tape", "ar226_tapes"),
        ("signal", "wt102_pcm"),
    ],
)
def test_preflight_binds_cases_slots_signals_and_all_clocks(data, fault, code):
    _, slots, pcm, tapes, meta = data
    if fault == "slots":
        meta.pop()
    elif fault == "hole":
        meta[-1] = []
    elif fault == "extra":
        meta[2].append(meta[-1][0])
    elif fault == "missing":
        del meta[0][0]["score"]
    elif fault == "recovered":
        meta[0][1]["kind"] = 1
    elif fault == "wrong_role":
        slots[-1]["events"][0]["witness"] = 1
    elif fault == "tape_key":
        tapes["base", "reverse"].reverse()
    elif fault == "late_read":
        tapes["base", "reverse"][-1]["avg_logprob"] = -0.1
    elif fault == "missing_tape":
        del tapes["base", "reverse"]
    else:
        pcm[next(iter(pcm))].flags.writeable = True
    with pytest.raises(Invalid, match=f"^{code}$"):
        house.evaluate(*data, pytest.fail)


def test_empty_and_oversized_batches_fail_before_launch(data, monkeypatch):
    empty = _Fixture().inputs()
    with pytest.raises(Invalid, match="^ar369_count$"):
        house.evaluate(*empty, [[] for _ in empty[1]], pytest.fail)
    row = next(
        r
        for r in data[3]["base", "reverse"]
        if r["samples"] == 112000 and "prendé" in r["text"]
    )
    row["text"] = "a" * 4096
    # The last batch (reverse,base,winner) alone exceeds this reduced cap.
    monkeypatch.setattr(house, "_LIMIT", 5000)
    with pytest.raises(Invalid, match="^ar369_size$"):
        house.evaluate(*data, pytest.fail)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("missing", "ar369_source"),
        ("extra", "ar369_source"),
        ("bytes", "ar369_frame"),
        ("nl", "ar369_frame"),
        ("crlf", "ar369_frame"),
        ("count", "ar369_frame"),
        ("duplicate_json", "ar369_json"),
        ("nan", "ar369_json"),
        ("cross_role", "invalid_decision_receipt"),
        ("cross_arm", "invalid_decision_receipt"),
        ("cross_order", "invalid_decision_receipt"),
        ("row_order", "invalid_decision_receipt"),
        ("hash", "invalid_decision_receipt"),
        ("wire", "ar369_wire"),
        ("binding", "invalid_decision_receipt"),
        ("reads", "invalid_decision_receipt"),
        ("clarification", "invalid_decision_receipt"),
        ("state", "incomplete_home"),
        ("post", "unknown_target"),
    ],
)
def test_replay_requires_complete_ordered_receipts_and_unique_wire_per_batch(
    data, archive, fault, code
):
    files = archive[0].copy()
    name = NAMES[0]
    lines = files[name].splitlines(keepends=True)
    if fault == "missing":
        files.pop(NAMES[-1])
    elif fault == "extra":
        files["other"] = files[name]
    elif fault == "bytes":
        files[name] = bytearray(files[name])
    elif fault == "nl":
        files[name] = files[name][:-1]
    elif fault == "crlf":
        files[name] = files[name].replace(b"\n", b"\r\n")
    elif fault == "count":
        files[name] = b"".join(lines[:-1])
    elif fault == "duplicate_json":
        files[name] = b'{"decision_ms":17,' + files[name][1:]
    elif fault == "nan":
        files[name] = files[name].replace(
            b'"decision_ms":17', b'"decision_ms":1e999', 1
        )
    elif fault.startswith("cross_"):
        files[name] = files[
            NAMES[{"cross_role": 1, "cross_arm": 2, "cross_order": 6}[fault]]
        ]
    elif fault == "row_order":
        lines[1], lines[2] = lines[2], lines[1]
        files[name] = b"".join(lines)
    else:
        last = json.loads(lines[-1])
        if fault == "hash":
            last["input_sha256"] = sha(lines[-1])
        elif fault == "wire":
            last["wire_sha256"] = json.loads(lines[0])["wire_sha256"]
        elif fault == "binding":
            last["id"] = json.loads(lines[0])["id"]
        elif fault == "reads":
            last["reads_requested"] = 2
        elif fault == "clarification":
            last["clarification"] = True
        elif fault == "state":
            last["final"]["living"] = 1
        else:
            last["posts"][0]["body"]["entity_id"] = "light.unknown"
        files[name] = b"".join(lines[:-1]) + encode(last)
    with pytest.raises(Invalid, match=f"^{code}$"):
        house.evaluate(*data, pytest.fail, stored=files)


@pytest.mark.parametrize("fault", ["metadata", "tape", "slots", "pcm"])
def test_mutation_during_last_execution_invalidates_the_complete_result(data, fault):
    _, slots, pcm, tapes, meta = data
    schedule = iter(SCHEDULE)

    def execute(body):
        if next(schedule) == SCHEDULE[-1]:
            if fault == "metadata":
                meta[-1][0]["rms"] = 0.45
            elif fault == "tape":
                tapes["wla1", "forward"][0]["text"] += "!"
            elif fault == "slots":
                slots[0]["events"][0]["witness"] = None
            else:
                x = pcm[next(iter(pcm))]
                x.flags.writeable = True
                x[0] += 0.125
                x.flags.writeable = False
        return _reply(body)

    with pytest.raises(
        Invalid, match="^wt102_pcm$" if fault == "pcm" else "^ar369_changed$"
    ):
        house.evaluate(*data, execute)
    assert next(schedule, None) is None
