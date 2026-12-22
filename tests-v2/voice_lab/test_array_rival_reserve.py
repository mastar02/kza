"""AR378-B. Invented signals, trajectories and authenticated AR231 envelopes."""

import json

import pytest

import array_reserve as ar
import array_rival_reserve as reserve
from experiment import Invalid
from hybrid_run import encode, sha
import test_array_reserve as synthetic
from test_array_reserve_score import _block, _grid, _publish


scene = synthetic.scene


def _empty(**fields):
    return (
        dict.fromkeys(("eligible", "relative", "joint", "one", "two", "short"), False)
        | fields
    )


@pytest.fixture
def sealed(scene, tmp_path, monkeypatch):
    # Keep all five profiles and all rotations of a single synthetic source.
    # Use the real AR231 serializer, trajectory readers, interval checks and
    # old objection. The complete 280-source scorer is exercised separately.
    grid, rows, traces, seen = scene
    cases = {grid["samples"][0]["id"]: dict(request=True)}
    rows[-1]["observed"]["counts"]["hall"]["detected"] = 2
    root = tmp_path.resolve() / "lab"
    root.mkdir(mode=0o700)
    out = root / ar.OUTPUT
    out.mkdir(mode=0o700)
    for name, raw in zip(
        ar.FILES,
        (encode(grid), b"".join(map(encode, traces)), b"".join(map(encode, rows))),
        strict=True,
    ):
        ar.store.publish(out / name, raw)
    previous = dict(
        schema="nexa-synthetic-ar231-v1",
        **ar.prev.FLAGS,
        protocol=ar.PLAN,
        bank=dict(cases=1),
        assets=dict(wake="4" * 64),
        source=dict(git=reserve.PRODUCER, dirty=False, runners=dict(old="2" * 64)),
    )
    current = dict(
        previous, source=dict(git="b" * 40, dirty=False, runners=dict(current="3" * 64))
    )
    monkeypatch.setattr(ar, "_source", lambda _: (current, cases))
    monkeypatch.setattr(
        ar.score, "report", lambda _, rr: dict(clocks=sum(r["clock_ok"] for r in rr))
    )
    raw = ar._inspect(root, out, previous, cases, reserve.RUNNER)
    ar.store.publish(out / "summary.json", raw)
    monkeypatch.setattr(reserve, "SUMMARY", sha(raw))
    monkeypatch.setattr(reserve, "SLOTS", json.loads(raw)["slots"])
    monkeypatch.setattr(reserve, "_SIZE", (1, 40, len(traces)))
    seen.clear()
    return root


def test_authenticate_then_assess_only_observations(sealed, scene):
    _, records, traces, seen = scene
    calls = []

    def assess(slot, waves, hits, vads):
        assert len(seen) == 2
        assert set(slot) == {"detected", "events", "clock_ok"}
        assert slot["clock_ok"] and slot["detected"] == [False, True, False, False]
        assert set(slot["events"][0]) == {
            "winner",
            "ambiguous",
            "clipped",
            "solo",
            "recovered",
            "start",
            "samples",
        }
        assert tuple(hits) == ([], [24], [], [])
        assert vads == ([0.0] * 104,) * 4
        assert all(w.flags.aligned and not w.flags.writeable for w in waves)
        assert [sha(w.tobytes()) for w in waves] == records[len(calls)]["hashes"]
        calls.append(1)
        # A callback's mutable arguments cannot affect any other observation.
        slot["events"].clear()
        hits[1].clear()
        vads[0].clear()
        waves[0].flags.aligned = False
        return _empty()

    report = reserve.analyze(sealed, assess)
    assert len(calls) == 39 and report["trials"] == 40
    assert report["cases"] == 1 and report["trajectories"] == len(traces)
    assert report["summary"] == reserve.SUMMARY
    assert report["slots"] == reserve.SLOTS
    assert report["producer"] == reserve.PRODUCER
    assert report["runner"] == reserve.RUNNER
    assert report["synthetic_only"] and not report["independent_validation"]
    assert not report["production_authorized_by_report"]
    assert b"holdout-" not in encode(report)
    assert report["primary"]["skew"]["request"]["clear_other"] == 1
    change = report["changes"]["skew"]["request"]["3_reverse"]
    assert change["ceased_clear"] == change["clock_changed"] == 1
    assert not change["one_changed"]
    assert report["any_run"]["skew"]["all"]["clock_excluded"] == 1


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_counts_are_bound_independently_of_the_summary(sealed, monkeypatch, axis):
    size = list(reserve._SIZE)
    size[axis] += 1
    monkeypatch.setattr(reserve, "_SIZE", tuple(size))
    with pytest.raises(Invalid, match="^ar378b_size$"):
        reserve.analyze(sealed, lambda *_: pytest.fail("unverified"))


def test_old_votes_recomputed_before_any_new_assessment(sealed, monkeypatch):
    original = ar.challenge.rule.objection

    def changed(*args):
        return dict(original(*args), eligible=True)

    monkeypatch.setattr(ar.challenge.rule, "objection", changed)
    with pytest.raises(Invalid, match="^ar378b_replay$"):
        reserve.analyze(sealed, lambda *_: pytest.fail("unverified"))


def test_each_source_once_even_when_different_runs_challenge_both_roles():
    cases, rows = _grid()
    block = _block(rows, 0)
    _publish(block[:1], winner=1)
    _publish(block[1:7])
    _publish(block[7:], winner=1)
    # A control has a local double objection only in the very last repeat.
    _publish(_block(rows, 279, "skew")[-1:])
    _publish(_block(rows, 1, "echo"), vote="joint")
    previous = ar.score.report(cases, rows)
    votes = [_empty(**(r["objection"] or {})) for r in rows]
    for v in (*votes[:7], votes[-1]):
        v.update(one=True, two=True)
    for v in votes[64:72]:
        v["short"] = True
    results = reserve._totals(cases, rows, votes)
    for profile in ar.score.PROFILES:
        for group, n in (("all", 280), ("request", 120), ("control", 160)):
            primary = results["primary"][profile][group]
            assert primary["cases"] == n == results["any_run"][profile][group]["cases"]
            assert all(
                primary[k] == v
                for k, v in previous["primary"][profile][group]["all"].items()
                if k in primary
            )
            assert all(type(x) is int for x in primary.values())
            deltas = results["changes"][profile][group]
            assert len(deltas) == 7 and all(x["cases"] == n for x in deltas.values())
    start = results["primary"]["gain"]["request"]
    assert start["clear_other_two"] == 1 and not start["clear_source_two"]
    union = results["any_run"]["gain"]["request"]
    assert union["clear_source_two"] == union["clear_other_two"] == 1
    assert union["two_changed"] == 1
    reverse = results["changes"]["gain"]["request"]["0_reverse"]
    assert reverse["role_changed"] == 1 and reverse["two_changed"] == 0
    assert reverse["clear_source_two_gained"] == reverse["clear_other_two_lost"] == 1
    assert results["changes"]["gain"]["request"]["3_reverse"]["two_changed"] == 1
    assert results["any_run"]["skew"]["control"]["clear_source_two"] == 1
    assert not results["primary"]["skew"]["control"]["clear_source_two"]
    echo = results["primary"]["echo"]["request"]
    assert echo["clear_source_joint"] == echo["clear_source_short"] == 1
    assert not echo["clear_source_one"]


@pytest.fixture
def clear():
    return dict(
        detected=[True] * 4,
        events=[
            dict(
                winner=0,
                start=9 * 1280,
                samples=32 * 1280,
                ambiguous=False,
                recovered=False,
                clipped=False,
                solo=False,
            )
        ],
        clock_ok=True,
        objection=dict(eligible=True, relative=False, joint=False),
    )


@pytest.mark.parametrize(
    "patch,reason",
    [
        (dict(eligible=1), "vote"),
        (dict(extra=False), "vote"),
        (dict(two=True), "vote"),
        (dict(one=True, short=True), "vote"),
        (dict(eligible=False), "baseline"),
        (dict(relative=True), "baseline"),
        (dict(joint=True), "baseline"),
    ],
)
def test_reject_inconsistent_or_misbound_flags(clear, patch, reason):
    with pytest.raises(Invalid, match=f"^ar378b_{reason}$"):
        reserve._vote(lambda *_: _empty(eligible=True) | patch, clear, (), (), ())


def test_future_detection_can_leave_an_earlier_rival_objection(clear):
    hits = ([24], [28], [29], [30])
    vote = _empty(eligible=True, one=True, two=True)
    assert reserve._vote(lambda *_: vote, clear, (), hits, ()) == vote
    clear["events"][0]["clipped"] = True
    clear["objection"] = None
    with pytest.raises(Invalid, match="^ar378b_baseline$"):
        reserve._vote(lambda *_: vote, clear, (), hits, ())


@pytest.mark.parametrize("name", [*ar.FILES, "summary.json", "extra"])
def test_wrong_file_never_reaches_assessment(sealed, name):
    path = sealed / ar.OUTPUT / name
    path.write_bytes(b"{}\n")
    path.chmod(0o600)
    with pytest.raises(Invalid, match="^(ar378b_inventory|ac7_seal|ar378b_files)$"):
        reserve.analyze(sealed, lambda *_: pytest.fail("unverified"))


@pytest.mark.parametrize(
    "name",
    [
        "git",
        "dirty",
        "runner",
        "slots",
        "trajectories",
        "stats",
        "bank",
        "assets",
        "independent_validation",
        "extra",
    ],
)
def test_only_the_pinned_producer_source_is_separate(sealed, monkeypatch, name):
    path = sealed / ar.OUTPUT / "summary.json"
    obj = json.loads(path.read_bytes())
    if name in ("git", "dirty"):
        obj["source"][name] = "0" * 40 if name == "git" else 0
    elif name == "stats":
        obj[name]["clocks"] -= 1
    elif name == "independent_validation":
        obj[name] = 0
    else:
        obj[name] = "5" * 64
    raw = encode(obj)
    path.write_bytes(raw)
    monkeypatch.setattr(reserve, "SUMMARY", sha(raw))
    with pytest.raises(Invalid, match="^ar378b_(identity|replay)$"):
        reserve.analyze(sealed, lambda *_: pytest.fail("unverified"))


def test_reordered_mixtures_in_the_second_pass(sealed, scene, monkeypatch):
    original = ar.signals.mixes

    def second(*args):
        waves = original(*args)
        return waves[::-1] if len(scene[3]) == 2 else waves

    monkeypatch.setattr(ar.signals, "mixes", second)
    with pytest.raises(Invalid, match="^ar378b_mixes$"):
        reserve.analyze(sealed, lambda *_: pytest.fail("unverified"))


@pytest.mark.parametrize("replace", ["artifact", "reader"])
def test_no_result_after_last_chronology_drift(sealed, replace):
    calls = []

    def changed(*args):
        calls.append(1)
        if len(calls) == 39:
            if replace == "artifact":
                p = sealed / ar.OUTPUT / ar.FILES[2]
                copy = p.with_suffix(".new")
                ar.store.publish(copy, p.read_bytes())
                copy.replace(p)
            else:
                ar._source(sealed)[0]["source"]["git"] = "3" * 40
        return _empty()

    with pytest.raises(Invalid, match="^ar378b_changed$"):
        reserve.analyze(sealed, changed)
