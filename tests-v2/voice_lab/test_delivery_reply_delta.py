"""FT109-S. Fabricated scene replies over the synthetic FT109 campaign double."""

from collections import Counter
from copy import deepcopy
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
            raw = _reply(raw, batch, key, lab.pj.oracle(cases[key])["reply"])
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
    comparison, editions, capsys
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
    assert lab.main(args) == 0
    out = root / f"ft109-reply-{lab.LEFT}-{lab.RIGHT}"
    raw = (out / compare.SUMMARY).read_bytes()
    seal = sha(raw)
    assert capsys.readouterr() == (seal + "\n", "")
    initial = compare._summary(out, seal)
    assert lab.main([*args, "--verify", seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    assert lab.main(args) == 1
    assert lab.main([*args, "--verify", "0" * 64]) == 1
    assert lab.main([*args, "--summary", summary]) == 1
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
        editions.a[name], batch, k, lab.pj.oracle(bundle.data[0][k])["reply"]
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


def _single(bundle, editions, mutate, *, control=False, partial=False):
    cases, _, _, items = bundle.data
    bits, ids, batches = bundle.schedule
    key = next(k for k in ids if not cases[k]["request"]) if control else editions.k
    name = "silent-forward.jsonl"
    p = batches[name][key]
    batch = {key: p}
    a, b = (
        stage.record(files[name].splitlines()[ids.index(key)], "fixture")
        for files in (editions.a, editions.b)
    )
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

    def mutate(a, b):
        for row, oracle in ((a, lab.fj.oracle), (b, lab.pj.oracle)):
            row.update(
                reply=oracle(scene)["reply"],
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


def test_changed_driver_or_guide_rejected_before_scoring(copy_inputs, monkeypatch):
    with monkeypatch.context() as m:
        m.setitem(lab.ORACLES, "prompt_reference", "d" * 64)
        with pytest.raises(Invalid, match="ft109s_oracle"):
            lab.run(*copy_inputs)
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
