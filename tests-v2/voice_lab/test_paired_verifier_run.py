"""HP1043. Join independent verifier receipts to both directions without choosing rows."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import paired_verifier_bank as bank
import paired_verifier_source as src
import paired_verifier_run as trial
import test_delivery_echo_receipts as fake

matrix = fake.matrix


@pytest.fixture
def small(matrix):
    rows = []
    answers = {o: {} for o in src.ORDERS}
    rust = {}
    for n, goal in enumerate(("f02", "f04", "f06")):
        initial = next(c["initial"] for c in matrix.values() if c["goal"] == goal)
        c, payload, response = fake._attempt(matrix, goal, initial, 5)
        k = c["id"]
        item = {
            k: v
            for k, v in payload.items()
            if k not in ("key", "model", "initial", "schema")
        }
        item["trace"] = {"unrepresentable": False}
        baseline = dict(
            condition={"model": "silent", "id": k, "initial": initial},
            bits={"coverage": True, "detected": True, "ambiguous": False},
        )
        primary = {
            o: {
                name: dict(item["reads"][0], avg_logprob=-0.25 * (i + 1))
                for i, name in enumerate(src.VIEWS)
            }
            for o in src.ORDERS
        }
        r = dict(
            position=7 + n * 15, case=c, item=item, baseline=baseline, primary=primary
        )
        rows.append(r)
        rust[k] = response
        for i in range(3):
            ident = bank._id(r, i)
            for z, o in enumerate(src.ORDERS):
                answers[o][ident] = (item["shadow"] + "!" * i, i * 200 + 20 + n + z)
    return rows, answers, rust


def test_directions_are_distinct_jobs_with_same_inputs_and_separate_times(
    small, monkeypatch
):
    rows, answers, _ = small
    jobs = tuple((k, b"wave") for k in answers["forward"])

    def prepare(root, raw, o):
        assert (root, raw) == ("root", b"source")
        return deepcopy(rows), jobs if o == "forward" else jobs[::-1]

    def verify(raw, pending):
        o = raw.decode()
        assert pending == (jobs if o == "forward" else jobs[::-1])
        return {k: answers[o][k] for k, _ in pending}

    monkeypatch.setattr(trial.bank, "prepare", prepare)
    monkeypatch.setattr(trial.cpu, "verify", verify)
    receipts = {o: o.encode() for o in src.ORDERS}
    assert trial.readings("root", b"source", receipts) == (rows, answers)
    with pytest.raises(Invalid, match="hp1043_receipts"):
        trial.readings("root", b"source", dict(receipts, extra=b"x"))
    for case in ("reordered", "changed", "unsealed"):

        def damage(root, raw, o, mode=case):
            result, j = prepare(root, raw, o)
            if o == "reverse":
                if mode == "reordered":
                    j = j[::-1]
                elif mode == "changed":
                    j = (*j[:-1], (j[-1][0], b"different"))
                else:
                    result[0]["position"] += 1
            return result, j

        monkeypatch.setattr(trial.bank, "prepare", damage)
        with pytest.raises(Invalid, match="hp1043_inputs"):
            trial.readings("root", b"source", receipts)


@pytest.mark.parametrize("cause", ["native", "shadow", "reads", "quality", "original"])
def test_never_erase_a_disagreement_between_passes(small, cause):
    rows, answers, _ = small
    row = rows[-1]
    assert not any(trial.drift(rows, answers).values())
    if cause == "native":
        row["item"]["shadow"] += "!"
    elif cause == "shadow":
        answers["forward"][bank._id(row, 2)] = ("", 1)
    elif cause == "reads":
        row["primary"]["reverse"]["review_peak"]["text"] += "!"
    elif cause == "quality":
        row["primary"]["reverse"]["review_peak"]["avg_logprob"] -= 0.01
    else:
        row["item"]["reads"][0]["avg_logprob"] -= 0.01
    assert any(trial.drift(rows, answers).values())
    with pytest.raises(Invalid, match="hp1043_drift"):
        trial._trials(None, None, None, rows, answers, None)


def test_echo_binds_every_order_window_score_and_reply(small, monkeypatch):
    rows, answers, rust = small
    digest = sha(encode([rows, answers]))
    incoming = []
    views = ("native", "review_peak", "review_hp100")
    planned = [(o, a, b) for o in ("forward", "reverse") for a in views for b in views]

    def execute(root, binary, stamp, body):
        assert (root, binary, stamp) == ("root", "bin", 21)
        o, a, b = planned[len(incoming)]
        incoming.append((o, a, b))
        resp = []
        sequence = rows if o == "forward" else rows[::-1]
        for r, line in zip(sequence, body.splitlines(), strict=True):
            key = r["case"]["id"]
            item = dict(
                r["item"],
                reads=[r["primary"][o][a]],
                shadow=r["item"]["shadow"] + "!" * views.index(b),
            )
            p = trial.echo.payload(r["case"], r["baseline"], item, "silent")
            assert encode(p) == line + b"\n"
            wire = rust[key].copy()
            fake._seal(r["case"], p, wire)
            resp.append(encode(wire))
        return b"".join(resp)

    monkeypatch.setattr(trial.echo, "execute", execute)
    args = "root", "bin", 21, rows, answers
    files, inputs, results = trial._trials(*args, None)
    assert incoming == planned
    assert len(files) == len(inputs) == len(results) == 18
    assert len(set(inputs.values())) == 18
    assert set(results) == set(planned)
    for column in results.values():
        assert list(column.rows) == [r["case"]["id"] for r in rows]
        assert all(b["success"] for b in column.bits.values())
    assert trial._trials(*args, files) == (files, inputs, results)
    assert incoming == planned and sha(encode([rows, answers])) == digest
    first, second, *_ = files
    with pytest.raises(Invalid, match="ft63_row"):
        trial._trials(*args, files | {first: files[second]})
    for archive in (dict(list(files.items())[1:]), files | {"foreign": b"x"}):
        with pytest.raises(Invalid, match="hp1043_files"):
            trial._trials(*args, archive)


def test_unknown_tail_and_real_empty_are_not_repaired(small):
    rows, answers, _ = small
    r = rows[0]
    r["item"]["command_tail"] = "unknown"
    k = bank._id(r, 2)
    answers["reverse"][k] = ("", 1990)
    item = trial._item(r, answers, "reverse", "native", "review_hp100")
    assert item == dict(r["item"], shadow="")
    assert item["command_tail"] == "unknown" and r["item"]["shadow"]


@pytest.mark.parametrize("drift", ["none", "receipt", "stamp", "target"])
def test_replay_rechecks_the_house_and_never_runs_on_changed_words(
    small, monkeypatch, drift
):
    rows, answers, _ = small
    args = "root", "binary", "pin", b"source", {}
    seen = []

    def verify(root, source, receipts):
        assert (root, source, receipts) == ("root", b"source", {})
        if drift == "receipt":
            rows[0]["item"]["shadow"] = "changed"
        return rows, answers

    def target(binary, pin):
        assert (binary, pin) == ("binary", "pin")
        seen.append("target")
        change = len(seen) > 1
        return dict(git="other" if change and drift == "target" else "head"), (
            1 if change and drift == "stamp" else 0
        )

    def replay(root, binary, stamp, data, reads, stored):
        seen.append("run")
        assert (root, binary, stamp) == ("root", "binary", 0)
        assert data is rows and reads is answers and stored == {"x": b"x"}
        return "a", "b", "c"

    monkeypatch.setattr(trial, "readings", verify)
    monkeypatch.setattr(trial.echo, "_target", target)
    monkeypatch.setattr(trial, "_trials", replay)
    if drift == "none":
        assert trial.replay(*args, stored={"x": b"x"}) == (rows, answers, "a", "b", "c")
    else:
        with pytest.raises(
            Invalid, match="hp1043_drift" if drift == "receipt" else "hp1043_target"
        ):
            trial.replay(*args, stored={"x": b"x"})
    assert seen == ([] if drift == "receipt" else ["target", "run", "target"])
