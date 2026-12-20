"""FT109-S. Fabricated scene replies over the synthetic FT109 campaign double.

Run python -BsuP -m test_delivery_reply_delta separately in a clean checkout
to verify the actual files and historical pins without any pytest fixtures.
"""

from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import delivery_reply_delta as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_bank as bank
import test_delivery_repeat_score as fixtures

campaign, archive, sealed, bundle = (
    fixtures.campaign,
    fixtures.archive,
    fixtures.sealed,
    fixtures.bundle,
)
echo, stage, compare = lab.echo, lab.stage, lab.compare


@pytest.fixture(scope="module", autouse=True)
def include_scenes():
    # The normal 44 reference examples in this double stop before F12.
    # Swap two generated F06 publications for two F12s before sealing BA1.
    seen = Counter()
    original = bank._batch

    def scripted(pair, key, **options):
        case = pair[0][key]
        goal = case["goal"]
        if case["cohort"] == "reference" and goal in ("f06", "f12") and seen[goal] < 2:
            seen[goal] += 1
            options["kind"] = None if goal == "f06" else 1
        return original(pair, key, **options)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(bank, "_batch", scripted)
        yield


def _edition(bundle, revision, key=None):
    cases = bundle.data[0]
    _, ids, batches = bundle.schedule
    index = stage.record(bundle.anchor[echo.INDEX], "fixture")
    files, passes = {}, {}
    for model, order, name in echo.series(False):
        batch = batches[name]
        raw = bundle.anchor[name]
        if key is not None:
            raw = _reply(
                raw,
                batch,
                key,
                lab.pj.oracle(cases[key], batch[key]["initial"])["reply"],
            )
        files[name] = raw
        values = echo.evaluate(raw, cases, batch)
        passes.setdefault(model, {})[order] = {k: values[k] for k in ids}
    files[echo.TABLE] = encode(compare.tables.report(*bundle.data, passes))
    binary = sha(encode(revision))
    index.update(
        source=dict(git=revision, binary=binary, test=echo.TEST),
        outputs={name: sha(raw) for name, raw in files.items()},
    )
    files[echo.INDEX] = encode(index)
    return (revision, binary, sha(files[echo.INDEX])), files


def _reply(raw, batch, key, text):
    lines = raw.splitlines(keepends=True)
    i = list(batch).index(key)
    before = stage.record(lines[i], "fixture")
    lines[i] = encode(dict(before, reply=text))
    return b"".join(lines)


@pytest.fixture(scope="module")
def editions(bundle):
    cases = bundle.data[0]
    k, other = [k for k in bundle.schedule[1] if cases[k]["expected"] == "ask_scene"]
    left, a = _edition(bundle, lab.LEFT)
    right, b = _edition(bundle, lab.RIGHT, k)
    return SimpleNamespace(left=left, a=a, right=right, b=b, k=k, other=other)


@pytest.fixture(scope="module")
def comparison(bundle, editions, tmp_path_factory):
    root = tmp_path_factory.mktemp("history").resolve()
    root.chmod(0o700)
    stage.store_new(root, root / "ft63-echo1", bundle.anchor)
    for revision, files in ((lab.LEFT, editions.a), (lab.RIGHT, editions.b)):
        stage.store_new(root, compare.repeat.folder(root, revision), files)
    old = compare._source()
    seal = compare.run(root, compare.FT63, editions.left, editions.right)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(lab, "HISTORY", old)
        m.setattr(lab, "FILES", sha(encode(dict(reader={}))))
        m.setattr(
            echo.inputs.offline, "_source", lambda: dict(reader=dict(git="2" * 40))
        )
        yield root, compare.FT63, editions.left, editions.right, seal


def test_cli_checks_both_complete_campaigns_without_changing_scores(
    comparison, editions, capsys, monkeypatch
):
    root, ft63, left, right, summary = comparison
    folder = root / f"ft109-score-{lab.LEFT}-{lab.RIGHT}"
    archive = compare._summary(folder, summary)
    args = [
        str(root),
        "--ft63",
        ft63,
        "--left",
        *left,
        "--right",
        *right,
        "--summary",
        summary,
    ]
    mask = os.umask(0o022)
    try:
        assert lab.main(args) == 0
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(mask)
    out = root / f"ft109-reply-{lab.LEFT}-{lab.RIGHT}"
    assert out.stat().st_mode & 0o777 == 0o700
    assert (out / compare.SUMMARY).stat().st_mode & 0o777 == 0o600
    raw = (out / compare.SUMMARY).read_bytes()
    seal = sha(raw)
    assert capsys.readouterr() == (seal + "\n", "")
    initial = compare._summary(out, seal)
    assert lab.main([*args, "--verify", seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    with pytest.raises(Invalid, match="^ft109s_new$"):
        lab.run(*comparison)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.run(*comparison, "0" * 64)
    assert lab.main(args) == 1
    assert lab.main([*args, "--verify", "0" * 64]) == 1
    failures = []

    def observe(ok, code):
        if not ok:
            failures.append(code)
        lab.exp.require(ok, code)

    with monkeypatch.context() as m:
        m.setattr(lab, "require", observe)
        assert lab.main([*args, "--summary", summary]) == 1
    assert failures == ["ft109s_duplicate"]
    assert capsys.readouterr() == ("", "")
    assert archive == compare._summary(folder, summary) and initial == compare._summary(
        out, seal
    )
    old = stage.record(archive[0], "fixture")
    result = stage.record(raw, "fixture")
    assert result["synthetic_only"] and not result["physical_actions_measured"]
    assert result["historical_source"] == old["source"]
    assert result["source"]["git"] != result["historical_source"]["git"]
    assert result["same_single_scene_reply_only"]
    assert all(
        v == dict(common=1, unique=1, same_nonempty=True)
        for v in result["positions"].values()
    )
    assert set(result["models"]) == set(echo.MODELS)
    for model, direction in result["models"].items():
        assert set(direction) == set(echo.ORDERS)
        for order, cell in direction.items():
            assert (cell["n"], cell["absent"], cell["delivered"]) == (1204, 892, 312)
            assert (
                cell["scene_scheduled"],
                cell["scene_absent"],
                cell["scene_delivered"],
            ) == (8, 6, 2)
            assert (
                cell["wire_changed"]
                == cell["reply_only"]
                == cell["scene_both_meet"]
                == 1
            )
            assert cell["scene_left_meets_fj"] == cell["scene_right_meets_pj87"] == 1
            assert cell["changed_controls"] == sum(cell["other_fields"].values()) == 0
            # FT109-C still scores .61 against the old literal reply.
            assert (
                old["models"][model][order]["all"]["bits"]["success"]["left_only"] == 1
            )
    for secret in (editions.k, "escena", "Nexa", str(root), "podés", "Decí"):
        assert secret.encode() not in raw


def test_same_counts_at_different_positions_are_not_agreement(bundle, editions):
    second = editions.b.copy()
    name = "turn_off-reverse.jsonl"
    batch = bundle.schedule[2][name]
    k = editions.other
    second[name] = _reply(
        editions.a[name],
        batch,
        k,
        lab.pj.oracle(bundle.data[0][k], batch[k]["initial"])["reply"],
    )
    echo.evaluate(second[name], bundle.data[0], batch)
    result = lab._report(bundle.data, bundle.schedule, editions.a, second)
    assert not result["same_single_scene_reply_only"]
    assert result["positions"]["scene_both_meet"] == dict(
        unique=2, common=0, same_nonempty=False
    )
    assert all(
        result["models"][m][o]["scene_both_meet"] == 1 for m, o, _ in echo.series(False)
    )
    unchanged = lab._report(bundle.data, bundle.schedule, editions.a, editions.a)
    assert not unchanged["same_single_scene_reply_only"]
    assert not any(v["same_nonempty"] for v in unchanged["positions"].values())


def _pair(bundle, editions, key, name):
    batch = bundle.schedule[2][name]
    index = list(batch).index(key)
    a, b = (
        stage.record(files[name].splitlines()[index], "fixture")
        for files in (editions.a, editions.b)
    )
    return batch[key], a, b


def _single(bundle, editions, mutate, *, control=False, partial=False):
    cases, _, _, items = bundle.data
    bits, ids, _ = bundle.schedule
    key = next(k for k in ids if not cases[k]["request"]) if control else editions.k
    p, a, b = _pair(bundle, editions, key, "silent-forward.jsonl")
    batch = {key: p}
    mutate(a, b)
    x, y = encode(a), encode(b)
    for raw in (x, y):
        echo.evaluate(raw, cases, batch)
    if partial:
        bits = dict(bits)
        bits[key] = dict(bits[key], coverage=False)
    assert items[key]
    return lab._cell(bundle.data, bits, batch, x, y)[0]


@pytest.mark.parametrize("which", ["wrong", "reversed", "whitespace", "truncated"])
def test_phrase_mismatch_remains_unexplained(bundle, editions, which):
    def mutate(a, b):
        if which == "reversed":
            a["reply"], b["reply"] = b["reply"], a["reply"]
        elif which == "wrong":
            b["reply"] = "Escena confirmada."
        elif which == "truncated":
            b["reply"] = b["reply"][:-1]
        else:
            a["reply"] += " "

    cell = _single(bundle, editions, mutate)
    assert cell["scene_unexpected_reply_only"] == 1
    assert cell["scene_expected_reply_only"] == cell["scene_both_meet"] == 0


@pytest.mark.parametrize(
    "cause", ["model", "state", "denied", "playback", "tail", "partial"]
)
def test_exact_pair_requires_all_other_obligations(bundle, editions, cause):
    def mutate(a, b):
        for row in (a, b):
            if cause == "model":
                row["llm_calls"] = 1
            elif cause == "state":
                state = row["transition"]["after"]
                state["light_on"] = not state["light_on"]
            elif cause == "denied":
                row.update(admitted=False, reason="denied", path="PATH_TYPE_REJECTED")
            elif cause == "playback":
                row.update(playback="timeout", tts_events=0)
            elif cause == "tail":
                row["tail_checked"] = False

    cell = _single(bundle, editions, mutate, partial=cause == "partial")
    assert cell["scene_expected_reply_only"] == cell["scene_obligation_failed"] == 1
    assert (
        cell["scene_both_meet"]
        == cell["scene_left_meets_fj"]
        == cell["scene_right_meets_pj87"]
        == 0
    )


def test_other_changes_and_controls_stay_visible(bundle, editions):
    mixed = _single(bundle, editions, lambda a, b: b.update(llm_calls=1))
    assert mixed["reply_and_other"] == mixed["other_fields"]["llm_calls"] == 1
    assert mixed["reply_only"] == mixed["scene_both_meet"] == 0
    other = _single(
        bundle, editions, lambda a, b: b.update(reply=a["reply"], reason="changed")
    )
    assert other["other_only"] == other["other_fields"]["reason"] == 1
    scene = bundle.data[0][editions.k]
    _, ids, batches = bundle.schedule
    control_key = next(k for k in ids if not bundle.data[0][k]["request"])
    initial = batches["silent-forward.jsonl"][control_key]["initial"]

    def mutate(a, b):
        for row, oracle in ((a, lab.fj.oracle), (b, lab.pj.oracle)):
            row.update(
                reply=oracle(scene, initial)["reply"],
                speech_parts=1,
                tts_events=2,
                playback="completed",
            )

    control = _single(bundle, editions, mutate, control=True)
    assert control["non_scene_reply_only"] == control["changed_controls"] == 1
    assert control["scene_both_meet"] == 0


@pytest.fixture
def copy_inputs(comparison, tmp_path):
    prior, *pins = comparison
    root = tmp_path.resolve()
    root.chmod(0o700)
    for folder in prior.iterdir():
        if not folder.name.startswith("ft109-reply-"):
            stage.store_new(
                root,
                root / folder.name,
                {p.name: p.read_bytes() for p in folder.iterdir()},
            )
    return (root, *pins)


def test_cannot_exchange_versions_or_accept_wrong_hashes(copy_inputs):
    root, ft63, left, right, summary = copy_inputs
    for args, message in (
        ((ft63, right, left, summary), "ft109s_pins"),
        (("f" * 64, left, right, summary), "ft109s_pins"),
        ((ft63, left, right, "e" * 64), "ac7_seal"),
        ((ft63, (*left[:2], right[2]), right, summary), "ft109s_pins"),
        ((ft63, (*left[:2], "f" * 64), right, summary), "ac7_seal"),
        ((ft63, left, (right[0], left[1], right[2]), summary), "ft109_identity"),
    ):
        with pytest.raises(Invalid, match=message):
            lab.run(root, *args)
    assert len(list(root.iterdir())) == 4


@pytest.mark.parametrize("identity", [False, True])
def test_rebuild_historical_comparison_even_if_resealed(copy_inputs, identity):
    root, ft63, left, right, summary = copy_inputs
    folder = root / f"ft109-score-{lab.LEFT}-{lab.RIGHT}"
    body = stage.record(compare._summary(folder, summary)[0], "fixture")
    if identity:
        body["source"]["reader"] = "e" * 64
    else:
        body["models"]["silent"]["reverse"]["all"]["different_bits"] = 0
    raw = encode(body)
    assert sha(raw) != summary
    (folder / compare.SUMMARY).write_bytes(raw)
    with pytest.raises(Invalid, match="ft109s_history"):
        lab.run(root, ft63, left, right, sha(raw))
    assert len(list(root.iterdir())) == 4


@pytest.mark.parametrize("module", [lab.fj, lab.pj])
@pytest.mark.parametrize("change", ["path", "digest"])
def test_wrong_oracle_aborts_before_any_rebuild(
    copy_inputs, monkeypatch, module, change
):
    monkeypatch.setattr(
        compare, "_rebuild", lambda *_: pytest.fail("unverified oracle")
    )
    if change == "path":
        monkeypatch.setattr(module, "__file__", __file__)
    else:
        monkeypatch.setitem(lab.ORACLES, module.__name__, "d" * 64)
    with pytest.raises(Invalid, match="^ft109s_oracle$"):
        lab.run(*copy_inputs)


def test_changed_reader_files_fail_even_when_live_digest_matches(
    copy_inputs, monkeypatch
):
    monkeypatch.setattr(
        compare, "_rebuild", lambda *_: pytest.fail("unverified reader")
    )
    current = deepcopy(echo.inputs.offline._source())
    current["reader"]["files"] = {"fixture": "e" * 64}
    monkeypatch.setattr(echo.inputs.offline, "_source", lambda: current)
    with pytest.raises(Invalid, match="ft109s_source"):
        lab.run(*copy_inputs)


def test_wire_format_is_distinct_from_a_changed_reply(bundle, editions):
    original, _, batches = bundle.schedule
    name = "silent-forward.jsonl"
    a = editions.a[name]
    b = a.replace(b"{", b"{ ", 1)
    echo.evaluate(b, bundle.data[0], batches[name])
    cell, _ = lab._cell(bundle.data, original, batches[name], a, b)
    assert cell["serialization_only"] == cell["wire_changed"] == 1
    assert cell["reply_only"] == cell["other_only"] == cell["scene_both_meet"] == 0


@pytest.mark.parametrize("change", ["cases", "ledger", "baseline", "items"])
def test_last_inventory_read_must_match_even_when_delivery_ids_do_not_change(
    copy_inputs, monkeypatch, change
):
    load = echo._load
    seen = []

    def reload(root):
        data = load(root)
        seen.append(True)
        if len(seen) == 2:
            cases, ledger, baseline, items = data = deepcopy(data)
            absent = next(k for k, item in items.items() if item is None)
            first = echo.selected(cases, items, False)[0]
            if change == "cases":
                cases[absent]["text"] += "."
            elif change == "ledger":
                ledger[first]["begin"] += 1
            elif change == "baseline":
                bits = baseline[absent]["bits"]
                bits["coverage"] = not bits["coverage"]
            else:
                items[first]["reads"][0]["text"] += "."
        return data

    monkeypatch.setattr(echo, "_load", reload)
    with pytest.raises(Invalid, match="^ft109s_drift$"):
        lab.run(*copy_inputs)
    assert len(seen) == 2
    assert len(list(copy_inputs[0].iterdir())) == 4


@pytest.mark.parametrize("change", ["coverage", "initial", "reverse_order"])
def test_witness_binds_the_schedule_not_just_selected_ids(
    copy_inputs, monkeypatch, change
):
    schedule = compare._schedule
    seen = []

    def reschedule(data):
        original, ids, batches = result = deepcopy(schedule(data))
        seen.append(True)
        if len(seen) == 2:
            name = "turn_off-reverse.jsonl"
            if change == "coverage":
                original[ids[0]]["coverage"] = not original[ids[0]]["coverage"]
            elif change == "initial":
                p = batches[name][ids[-1]]
                p["initial"] = "off_on" if p["initial"] != "off_on" else "on_off"
            else:
                batches[name] = dict(reversed(list(batches[name].items())))
        return result

    monkeypatch.setattr(compare, "_schedule", reschedule)
    with pytest.raises(Invalid, match="^ft109s_drift$"):
        lab.run(*copy_inputs)
    assert len(seen) == 2
    assert len(list(copy_inputs[0].iterdir())) == 4


@pytest.mark.parametrize(
    "change",
    [
        "driver",
        "scorer",
        "producer",
        "reader",
        "files",
        "historical_driver",
        "supplement_path",
        "scorer_path",
        "reader_path",
    ],
)
def test_wrong_source_aborts_before_any_rebuild(copy_inputs, monkeypatch, change):
    def forbidden(*args):
        pytest.fail("unverified producer reached comparison")

    monkeypatch.setattr(compare, "_rebuild", forbidden)
    live = deepcopy(compare._source())
    if change == "driver":
        live["driver"]["delivery_echo"] = "0" * 64
    elif change == "scorer":
        live["scorer"] = "0" * 64
    elif change == "files":
        monkeypatch.setattr(lab, "FILES", "f" * 64)
    elif change == "historical_driver":
        monkeypatch.setitem(lab.HISTORY["driver"], "delivery_repeat", "f" * 64)
    elif change in ("producer", "reader"):
        field, n = ("git", 40) if change == "producer" else ("reader", 64)
        monkeypatch.setitem(lab.HISTORY, field, "e" * n)
    else:
        module = {
            "supplement_path": lab,
            "scorer_path": compare,
            "reader_path": echo.inputs.offline,
        }[change]
        monkeypatch.setattr(module, "__file__", __file__)
    monkeypatch.setattr(compare, "_source", lambda: live)
    with pytest.raises(Invalid, match="^ft109s_source$"):
        lab.run(*copy_inputs)


@pytest.mark.parametrize("side", ["left", "right"])
def test_each_scene_obligation_is_checked_independently(bundle, editions, side):
    k = editions.k
    cases, _, _, items = bundle.data
    bits = bundle.schedule[0]
    payload, a, b = _pair(bundle, editions, k, "silent-reverse.jsonl")
    (a if side == "left" else b)["llm_calls"] = 1
    for row in (a, b):
        echo.evaluate(encode(row), cases, {k: payload})
    assert lab._check_scene(cases[k], items[k], bits[k], payload, a, b) == (
        side != "left",
        side != "right",
    )
    # A different model count must leave the reply-only population.
    cell, _ = lab._cell(bundle.data, bits, {k: payload}, encode(a), encode(b))
    assert cell["reply_and_other"] == 1 and cell["reply_only"] == 0


def test_pj_may_change_only_the_literal_reply(bundle, editions, monkeypatch):
    k = editions.k
    payload, a, b = _pair(bundle, editions, k, "turn_on-reverse.jsonl")
    case = bundle.data[0][k]
    expected = lab.pj.oracle(case, payload["initial"])

    def altered(c, initial):
        assert c is case and initial == payload["initial"]
        return dict(expected, path="PATH_TYPE_REJECTED")

    monkeypatch.setattr(lab.pj, "oracle", altered)
    with pytest.raises(Invalid, match="^ft109s_contract$"):
        lab._check_scene(case, bundle.data[3][k], bundle.schedule[0][k], payload, a, b)


@pytest.mark.parametrize(
    "fault", ["empty", "missing_lf", "count", "invalid", "key", "duplicate"]
)
def test_delta_never_truncates_rows_or_ignores_extra_fields(bundle, editions, fault):
    k = editions.k
    payload, a, b = _pair(bundle, editions, k, "silent-forward.jsonl")
    batch, x, y = {k: payload}, encode(a), encode(b)
    if fault == "empty":
        batch, x, y = {}, b"", b""
    elif fault == "missing_lf":
        x = y = x[:-1]
    elif fault == "count":
        x += x
    elif fault == "invalid":
        y = b"{\n"
    elif fault == "key":
        y = encode(dict(b, extra=0))
    else:
        y = b'{"reply":"",' + y[1:]
    with pytest.raises(Invalid, match="^ft109s_row$"):
        lab._cell(bundle.data, bundle.schedule[0], batch, x, y)


def test_resealed_supplement_is_rebuilt_without_overwrite(copy_inputs):
    root = copy_inputs[0]
    out = root / f"ft109-reply-{lab.LEFT}-{lab.RIGHT}"
    seal = lab.run(*copy_inputs)
    doc = stage.record(compare._summary(out, seal)[0], "fixture")
    raw = encode(dict(doc, same_single_scene_reply_only=False))
    assert sha(raw) != seal
    (out / compare.SUMMARY).write_bytes(raw)
    before = compare._summary(out, sha(raw))
    with pytest.raises(Invalid, match="^ft109s_recheck$"):
        lab.run(*copy_inputs, sha(raw))
    assert compare._summary(out, sha(raw)) == before


def test_one_binary_cannot_stand_in_for_both_producers(copy_inputs):
    root, ft63, left, right, summary = copy_inputs
    index = compare.repeat.folder(root, lab.RIGHT) / echo.INDEX
    doc = stage.record(index.read_bytes(), "fixture")
    doc["source"]["binary"] = left[1]
    raw = encode(doc)
    index.write_bytes(raw)
    with pytest.raises(Invalid, match="^ft109s_binary$"):
        lab.run(root, ft63, left, (right[0], left[1], sha(raw)), summary)


def test_private_paths_and_dangling_output_never_publish(copy_inputs):
    root, *rest = copy_inputs
    alias = root / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(Invalid, match="^ac7_outside$"):
        lab.run(alias, *rest)
    alias.unlink()
    root.chmod(0o755)
    with pytest.raises(Invalid, match="^ac7_private$"):
        lab.run(*copy_inputs)
    root.chmod(0o700)
    out = root / f"ft109-reply-{lab.LEFT}-{lab.RIGHT}"
    out.symlink_to(root / "missing")
    with pytest.raises(Invalid, match="^ft109s_new$"):
        lab.run(*copy_inputs)
    assert out.is_symlink() and not out.exists()


def test_same_bytes_replaced_after_saved_check_are_detected(copy_inputs, monkeypatch):
    saved = echo._saved

    def replaced(folder, pilot, pin, reference=None):
        result = saved(folder, pilot, pin, reference)
        if reference is not None:
            fresh = folder / "replacement"
            stage.publish(fresh, result[echo.INDEX])
            fresh.replace(folder / echo.INDEX)
        return result

    monkeypatch.setattr(echo, "_saved", replaced)
    with pytest.raises(Invalid, match="^ft109s_files$"):
        lab.run(*copy_inputs)


def test_report_too_large_fails_before_publication(copy_inputs, monkeypatch):
    original = lab._report

    def reduced_limit(*args):
        result = original(*args)
        monkeypatch.setattr(stage, "LIMIT", 1)
        return result

    monkeypatch.setattr(lab, "_report", reduced_limit)
    with pytest.raises(Invalid, match="^ft109s_size$"):
        lab.run(*copy_inputs)
    assert len(list(copy_inputs[0].iterdir())) == 4


def test_read_back_of_publication_is_mandatory(copy_inputs, monkeypatch):
    original = compare._summary
    out = copy_inputs[0] / f"ft109-reply-{lab.LEFT}-{lab.RIGHT}"

    def altered(folder, pin):
        raw, stamp = original(folder, pin)
        return (b"{}" if folder == out else raw), stamp

    monkeypatch.setattr(compare, "_summary", altered)
    with pytest.raises(Invalid, match="^ft109s_output$"):
        lab.run(*copy_inputs)


def check_clean_checkout():
    # Deliberately outside fixture lifetimes. Git and the worker tree are
    # required here only, never faked by the portable campaign double.
    live = lab._source()
    assert live["git"] == lab.exp.source()["git"]
    assert live["supplement"] == lab.exp.digest(Path(lab.__file__))
    assert (
        sha(encode(lab.HISTORY))
        == "8534c0a311ad8df820806c955c6cb6e6b93c1c0b87215208b4223d9e1c6bf341"
    )
    assert (
        sha(encode(lab.ORACLES))
        == "bac52e246d1791365baefdfef00d2fa7905058edb8f7658e76ce26082ee7e6a7"
    )
    assert lab._source() == live


if __name__ == "__main__":
    check_clean_checkout()
