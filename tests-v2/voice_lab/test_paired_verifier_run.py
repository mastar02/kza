"""HP1043. Join independent verifier receipts to both directions without choosing rows."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import paired_verifier_bank as bank
import paired_verifier_source as src
import paired_verifier_run as trial
import test_delivery_echo_receipts as fake
import test_paired_verifier_cpu as we4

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
        item["trace"] = {"unrepresentable": []}
        # Unlike the FT63 wire double, FT64 stores exact f32 values.
        item["reads"][0].update(compression_ratio=1.25, no_speech_prob=0.015625)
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


def _jobs(rows):
    jobs = []
    for n, row in enumerate(rows):
        for step in range(3):
            x = np.zeros(row["item"]["samples"], dtype="<f4")
            x[0] = (len(jobs) + 1) / 32768
            jobs.append((bank._id(row, (n + step) % 3), we4.frozen(x)))
    return tuple(jobs)


def _receipts(rows, answers, monkeypatch, jobs=None):
    # Replace only the already authenticated inventory. Read the two
    # independent synthetic Parakeet receipts through the real WE4 decoder.
    if jobs is None:
        jobs = _jobs(rows)
    agenda = {"forward": jobs, "reverse": jobs[::-1]}

    def prepare(root, raw, order):
        assert (root, raw) == ("root", b"source")
        return deepcopy(rows), agenda[order]

    monkeypatch.setattr(trial.bank, "prepare", prepare)
    receipts = {}
    for order, seq in agenda.items():
        lines = []
        for job in seq:
            text, delay = answers[order][job[0]]
            _, body = we4.native(job, delay, text)
            lines.append(we4.line(body))
        receipts[order] = b"".join(lines)
    return receipts


def test_directions_are_distinct_jobs_with_same_inputs_and_separate_times(
    small, monkeypatch
):
    rows, answers, _ = small
    receipts = _receipts(rows, answers, monkeypatch)
    # Bind jobs by name even when iterating the direction constants differently.
    monkeypatch.setattr(trial, "ORDERS", ("reverse", "forward"))
    got, values = trial.readings("root", b"source", receipts)
    assert got == rows and values == answers
    forward = [key for key, _ in _jobs(rows)]
    assert (
        list(values["forward"]) == forward and list(values["reverse"]) == forward[::-1]
    )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        ["forward", "reverse"],
        {"forward": b"f"},
        {"forward": b"f", "reverse": b"r", "extra": b"x"},
    ],
)
def test_require_exactly_two_receipts(bad):
    with pytest.raises(Invalid, match="^hp1043_receipts$"):
        trial.readings("root", b"source", bad)


def test_cannot_reuse_one_physical_pass_for_both(small, monkeypatch):
    rows, answers, _ = small
    receipts = _receipts(rows, answers, monkeypatch)
    receipts["reverse"] = receipts["forward"]
    with pytest.raises(Invalid, match="^hp1035_row$"):
        trial.readings("root", b"source", receipts)


@pytest.mark.parametrize("cause", ["order", "rows", "short", "key", "length", "bytes"])
def test_each_input_must_repeat_in_reverse(small, monkeypatch, cause):
    rows, answers, _ = small
    receipts = _receipts(rows, answers, monkeypatch)
    prepare = trial.bank.prepare

    def damage(root, raw, order):
        data, jobs = prepare(root, raw, order)
        if order == "reverse":
            key, x = jobs[-1]
            if cause == "order":
                jobs = jobs[::-1]
            elif cause == "rows":
                data[0]["position"] += 1
            elif cause == "short":
                jobs = jobs[:-1]
            elif cause == "key":
                jobs = (*jobs[:-1], ("guard-hp1000-1", x))
            elif cause == "length":
                jobs = (*jobs[:-1], (key, x[:-1280]))
            else:
                jobs = (*jobs[:-1], (key, jobs[0][1]))
        return data, jobs

    monkeypatch.setattr(trial.bank, "prepare", damage)
    with pytest.raises(Invalid, match="^hp1043_inputs$"):
        trial.readings("root", b"source", receipts)


def test_verified_answers_must_follow_physical_order(small, monkeypatch):
    rows, answers, _ = small
    receipts = _receipts(rows, answers, monkeypatch)
    verify = trial.cpu.verify

    def shuffled(raw, jobs):
        result = verify(raw, jobs)
        return dict(reversed(result.items())) if raw == receipts["reverse"] else result

    monkeypatch.setattr(trial.cpu, "verify", shuffled)
    with pytest.raises(Invalid, match="^hp1043_order$"):
        trial.readings("root", b"source", receipts)


_ZERO = dict(
    native_forward=0,
    native_reverse=0,
    original_forward=0,
    original_reverse=0,
    primary=0,
    secondary=0,
)


@pytest.mark.parametrize(
    ("cause", "delta"),
    [
        ("native", dict(native_forward=1, native_reverse=1)),
        ("original", dict(original_forward=1, original_reverse=1)),
        ("native_reverse", dict(native_reverse=1, secondary=1)),
        ("original_forward", dict(original_forward=1, primary=1)),
        ("shadow", dict(secondary=1)),
        ("reads", dict(primary=1)),
        ("quality", dict(primary=1)),
    ],
)
def test_never_erase_a_disagreement_between_passes(small, cause, delta):
    rows, answers, _ = small
    row = rows[-1]
    assert trial.drift(rows, answers) == _ZERO
    if cause == "native":
        row["item"]["shadow"] += "!"
    elif cause == "native_reverse":
        answers["reverse"][bank._id(row, 0)] = ("", 1)
    elif cause == "original_forward":
        row["primary"]["forward"]["native"]["text"] += "!"
    elif cause == "shadow":
        answers["forward"][bank._id(row, 2)] = ("", 1)
    elif cause == "reads":
        row["primary"]["reverse"]["review_peak"]["text"] += "!"
    elif cause == "quality":
        row["primary"]["reverse"]["review_peak"]["avg_logprob"] = -0.75
    else:
        row["item"]["reads"][0]["avg_logprob"] = -0.5
    counts = trial.drift(rows, answers)
    assert counts == _ZERO | delta
    assert all(type(value) is int for value in counts.values())
    with pytest.raises(Invalid, match="^hp1043_drift$"):
        trial._trials(None, None, None, rows, answers, None)


@pytest.mark.parametrize("empty", [True, False])
def test_empty_or_duplicate_cases_cannot_support_drift_or_simulation(small, empty):
    rows, answers, _ = small
    if empty:
        rows = []
        answers = {o: {} for o in src.ORDERS}
    else:
        rows[-1]["case"]["id"] = rows[0]["case"]["id"]
    with pytest.raises(Invalid, match="^hp1043_ids$"):
        trial.drift(rows, answers)
    with pytest.raises(Invalid, match="^hp1043_ids$"):
        trial._trials(None, None, None, rows, answers, None)


@pytest.mark.parametrize("damage", ["missing", "foreign", "duplicate"])
def test_symmetric_job_damage_is_not_coverage(small, monkeypatch, damage):
    rows, answers, _ = small
    jobs = _jobs(rows)
    if damage == "missing":
        jobs = jobs[1:]
    elif damage == "foreign":
        key = "holdout-hp1203-2"
        jobs = (*jobs, (key, jobs[-1][1]))
        for order in answers.values():
            order[key] = ("", 1)
    else:
        rows[-1]["case"]["split"] = rows[0]["case"]["split"]
        rows[-1]["position"] = rows[0]["position"]
        jobs = jobs[:-3]
    receipts = _receipts(rows, answers, monkeypatch, jobs)
    with pytest.raises(Invalid, match="^hp1043_grid$"):
        trial.readings("root", b"source", receipts)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "foreign",
        "one_side",
        "scalar",
        "truncated",
        "order",
        "extra_order",
        "extra_read",
        "no_read",
        "primary",
        "view",
        "extra_view",
        "quality",
        "no_primary",
        "no_shadow",
        "missing_time",
    ],
)
def test_incomplete_data_cannot_be_reported_as_no_drift(small, damage):
    rows, answers, _ = small
    row = rows[-1]
    key = bank._id(row, 2)
    if damage == "one_side":
        del answers["reverse"][key]
    elif damage == "order":
        del answers["reverse"]
    elif damage == "extra_order":
        answers["extra"] = {}
    elif damage == "extra_read":
        row["item"]["reads"] *= 2
    elif damage == "no_read":
        row["item"]["reads"].clear()
    elif damage == "no_shadow":
        del row["item"]["shadow"]
    elif damage == "no_primary":
        del row["primary"]
    elif damage == "quality":
        for arm in row["primary"].values():
            del arm["review_peak"]["compression_ratio"]
    elif damage == "missing_time":
        answers["forward"][key] = (answers["forward"][key][0], None)
    elif damage == "primary":
        del row["primary"]["forward"]
    elif damage == "view":
        del row["primary"]["reverse"]["review_peak"]
    elif damage == "extra_view":
        row["primary"]["forward"]["extra"] = {}
    else:
        for arm in answers.values():
            if damage == "missing":
                del arm[key]
            elif damage == "foreign":
                arm["foreign"] = ("", 1)
            elif damage == "scalar":
                arm[key] = "ab"
            else:
                arm[key] = ("ab",)
    with pytest.raises(Invalid, match="^hp1043_grid$"):
        trial.drift(rows, answers)


_VIEWS = ("native", "review_peak", "review_hp100")
_PLAN = [(o, a, b) for o in ("forward", "reverse") for a in _VIEWS for b in _VIEWS]


def test_reference_follows_the_named_native_view(small, monkeypatch):
    rows, answers, _ = small
    monkeypatch.setattr(trial, "VIEWS", ("review_hp100", "native", "review_peak"))
    for arm in answers.values():
        for row in rows:
            a, b, c = (bank._id(row, i) for i in range(3))
            arm[a], arm[b], arm[c] = arm[c], arm[a], arm[b]
    assert trial.drift(rows, answers) == _ZERO


def test_pair_selection_uses_the_requested_direction_even_for_equal_timings(small):
    rows, answers, _ = small
    row = rows[0]
    # Differing artificial labels isolate the selector. No inconsistent
    # reading is sent to the house, where the drift veto takes precedence.
    for order in src.ORDERS:
        for i, view in enumerate(_VIEWS):
            row["primary"][order][view]["text"] = f"a {order} {view}"
            answers[order][bank._id(row, i)] = (f"b {order} {view}", 30)
    for order, a, b in _PLAN:
        item = trial._item(row, answers, order, a, b)
        assert item["reads"][0]["text"] == f"a {order} {a}"
        assert item["shadow"] == f"b {order} {b}"


@pytest.fixture
def simulator(small, monkeypatch):
    rows, answers, rust = small
    inputs = {}
    checks = []

    def target(binary, pin):
        assert (binary, pin) == ("bin", "pin")
        checks.append(pin)
        return {"git": "test"}, 21

    def execute(root, binary, stamp, body):
        assert (root, binary, stamp) == ("root", "bin", 21)
        o, a, b = _PLAN[len(inputs)]
        inputs[f"{o}-{a}-{b}.jsonl"] = sha(body)
        sequence = rows if o == "forward" else rows[::-1]
        resp = []
        for r, line in zip(sequence, body.splitlines(), strict=True):
            key = r["case"]["id"]
            p = {k: v for k, v in r["item"].items() if k != "trace"}
            p.update(
                schema="ft63-echo-v1",
                model="silent",
                initial=r["case"]["initial"],
                reads=[r["primary"][o][a]],
                shadow=answers[o][bank._id(r, _VIEWS.index(b))][0],
            )
            wire = dict(rust[key], command_tail=p["command_tail"])
            fake._seal(r["case"], p, wire)
            assert encode(p) == line + b"\n"
            resp.append(encode(wire))
        return b"".join(resp)

    monkeypatch.setattr(trial.echo, "_target", target)
    monkeypatch.setattr(trial.echo, "execute", execute)
    return inputs, checks


def _args(small, monkeypatch):
    rows, answers, _ = small
    return "root", "bin", "pin", b"source", _receipts(rows, answers, monkeypatch)


def test_echo_binds_every_order_window_score_and_reply(small, simulator, monkeypatch):
    rows, answers, _ = small
    incoming, checks = simulator
    digest = sha(encode([rows, answers]))
    args = _args(small, monkeypatch)
    result = trial.replay(*args)
    data, values, files, inputs, columns = result
    assert data == rows and values == answers and list(columns) == _PLAN
    assert list(files) == list(inputs) == list(incoming) and inputs == incoming
    assert len(files) == len(set(inputs.values())) == 18
    for column in columns.values():
        assert list(column.rows) == [r["case"]["id"] for r in rows]
        assert all(b["success"] for b in column.bits.values())
    assert checks == ["pin"] * 2
    monkeypatch.setattr(
        trial.echo, "execute", lambda *_: pytest.fail("stored replay executed")
    )
    assert trial.replay(*args, stored=files) == result
    assert checks == ["pin"] * 4 and sha(encode([rows, answers])) == digest
    first, second, *_ = files
    for other in (second, first.replace("forward", "reverse")):
        with pytest.raises(Invalid, match="^ft63_row$"):
            trial.replay(*args, stored=files | {first: files[other]})
    for archive in (
        dict(list(files.items())[1:]),
        files | {"foreign": b"x"},
        list(files),
    ):
        with pytest.raises(Invalid, match="^hp1043_files$"):
            trial.replay(*args, stored=archive)


@pytest.mark.parametrize("change", ["reverse", "missing", "extra"])
def test_each_house_result_has_exactly_the_selected_row_sequence(
    small, simulator, monkeypatch, change
):
    evaluate = trial.echo.evaluate

    def damage(*args):
        original = evaluate(*args)
        if change == "reverse":
            return dict(reversed(original.items()))
        if change == "missing":
            original.popitem()
        else:
            original["extra"] = {}
        return original

    monkeypatch.setattr(trial.echo, "evaluate", damage)
    with pytest.raises(Invalid, match="^hp1043_rows$"):
        trial.replay(*_args(small, monkeypatch))
    assert len(simulator[0]) == 1


def test_unknown_tail_and_real_empty_are_not_repaired(small, simulator, monkeypatch):
    rows, answers, _ = small
    r = rows[0]
    r["item"]["command_tail"] = "unknown"
    key = bank._id(r, 2)
    answers["reverse"][key] = ("", 1990)
    answers["forward"][key] = ("", 1970)
    item = trial._item(r, answers, "reverse", "native", "review_hp100")
    assert item == dict(r["item"], shadow="")
    assert item["command_tail"] == "unknown" and r["item"]["shadow"]
    _, _, _, _, columns = trial.replay(*_args(small, monkeypatch))
    for (_, _, view), col in columns.items():
        result = col.rows[r["case"]["id"]]
        assert result["bad_gate"] is (view == "review_hp100")
        assert not result["quiet"] and not result["hit"]


@pytest.mark.parametrize("damage", ["receipt", "stamp", "target"])
def test_replay_rechecks_the_house_and_never_runs_on_changed_words(
    small, simulator, monkeypatch, damage
):
    inputs, checks = simulator
    target = trial.echo._target

    def changed(*args):
        env, stamp = target(*args)
        if len(checks) == 2:
            if damage == "stamp":
                stamp += 1
            else:
                env = {"git": "changed"}
        return env, stamp

    monkeypatch.setattr(trial.echo, "_target", changed)
    if damage == "receipt":
        small[0][0]["item"]["shadow"] = "changed"
    with pytest.raises(
        Invalid, match="^hp1043_drift$" if damage == "receipt" else "^hp1043_target$"
    ):
        trial.replay(*_args(small, monkeypatch))
    assert (len(checks), len(inputs)) == ((0, 0) if damage == "receipt" else (2, 18))
