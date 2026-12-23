"""AC997. Synthetic measurements stay with their own arm, wave and ordinal."""

from copy import deepcopy

import pytest

import background_run as run
from experiment import Invalid
from hybrid_run import encode, sha
import test_guard_takeover as gp


@pytest.fixture
def bank(monkeypatch):
    f = gp.F
    control = "tune-0-017-0"
    rows = {
        gp.ID: gp._case(),
        control: gp._case(control, control=True, named=False),
    }
    cases, frames, waves = {}, {}, {}
    events = gp._version(rows, added=True)
    for i, (k, case) in enumerate(rows.items()):
        cases[k] = (
            case | dict(onset=7 * f, end=16 * f) | run.inputs.fj._annotation(case)
        )
        waves[k] = b"".join(
            (i * gp.N + j).to_bytes(2, "little") * f for j in range(gp.N)
        )
        frames[k] = tuple(
            run.inputs.acoustic.Frame(0.0 if not i and j < 25 else 0.5, a, b, 0.125)
            for j, (a, b, _) in enumerate(events["normal"][k]["trace"])
        )
        for arm in events:
            e = events[arm][k]
            if e["clips"]:
                first = e["clips"][0] | dict(start=7 * f, end=17 * f)
                e["clips"] = [first]
                if k == gp.ID:
                    e["clips"].append(first | dict(start=30 * f, end=40 * f))
                    e.update(selected=2, detected=2, dropped=0)
    item = run.inputs.Bank(cases, waves, frames, events)
    monkeypatch.setattr(
        run, "_CENSUS", dict(all=2, requests=1, controls=1, f02=1, f04=0)
    )
    monkeypatch.setattr(run, "_FRAMES", 2 * gp.N)
    monkeypatch.setattr(run.inputs, "prepare", lambda root: deepcopy(item))
    return item


def test_reports_bind_all_arms_and_ordinals_even_when_lengths_equal(
    bank, tmp_path, monkeypatch
):
    visits = []
    original = run.frames.measure

    def collect(raw, frames, clip):
        visits.append((raw[:2], clip["kind"], clip["start"]))
        return original(raw, frames, clip)

    monkeypatch.setattr(run.frames, "measure", collect)
    d = run.evaluate(tmp_path)
    assert len(visits) == 18 and visits[:9] == visits[9:][::-1]
    assert d["bank_sha256"] == bank.binding() and d["reverse_equal"]
    assert d["synthetic_only"] and not d["production_authorized_by_report"]
    assert not d["physical_actions_measured"] and not d["independent_validation"]
    assert d["reports_sha256"] == sha(encode(d["arms"]))
    assert (d["waves"], d["frames"]) == (2, 2 * gp.N)
    assert list(d["arms"]) == ["original", "normal", "strict", "cooldown"]
    assert len({x["observations_sha256"] for x in d["arms"].values()}) == 4
    for arm, item in d["arms"].items():
        total = item["report"]["total"]
        assert total["all"]["n"] == 2
        if arm == "cooldown":
            assert total["all"]["absent"] == 2
        else:
            assert total["requests"]["multiple"] == 1
            assert total["f02"]["first"]["all"]["background"] == 10
            assert total["f02"]["later"]["all"]["voice"] == 10
            assert total["controls"]["first"]["all"]["voice"] == 10
            assert item["report"]["veto"]["no_voice"]["blocked"]
    out = encode(d)
    assert all(
        x not in out
        for x in (gp.ID.encode(), b"private synthetic", b"shadow", b"trace", b"clips")
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("at,reason", [(2, "reopened"), (3, "final")])
def test_reopen_detects_unreported_clock_change_in_absent_row(
    bank, tmp_path, monkeypatch, at, reason
):
    reads = []

    def prepare(root):
        item = deepcopy(bank)
        reads.append(root)
        if len(reads) == at:
            item.events["cooldown"][gp.ID]["trace"][0][2] = 2.5
        return item

    monkeypatch.setattr(run.inputs, "prepare", prepare)
    with pytest.raises(Invalid, match="ac997_" + reason):
        run.evaluate(tmp_path)


def test_disagreement_with_identical_totals_still_blocks(bank, tmp_path, monkeypatch):
    original = run.frames.measure
    n = 0

    def drift(*args):
        nonlocal n
        n += 1
        row = original(*args)
        if n > 9 and args[2]["kind"] == 1:
            return row | dict(voice=row["voice"] - 1, middle=1) if row["voice"] else row
        return row

    # Make both orders return equal reports. The observation digest must
    # still detect a different distribution between two equal-sized clips.
    real = run.panel.report
    cache = {}

    def fixed(cases, events, obs):
        key = sha(encode(events))
        return cache.setdefault(key, real(cases, events, obs))

    monkeypatch.setattr(run.frames, "measure", drift)
    monkeypatch.setattr(run.panel, "report", fixed)
    with pytest.raises(Invalid, match="ac997_direction"):
        run.evaluate(tmp_path)


@pytest.mark.parametrize(
    "change", ["protocol", "arms", "order", "census", "frames", "mutate", "clip", "n"]
)
def test_untrusted_pass_fails_closed(bank, change, monkeypatch, tmp_path):
    reason = "inputs"
    if change == "protocol":
        reason = "protocol"
        monkeypatch.setattr(run, "_PROTOCOL", "1" * 64)
    elif change == "arms":
        del bank.events["normal"]
    elif change == "order":
        bank.events["normal"] = dict(reversed(bank.events["normal"].items()))
    elif change == "frames":
        monkeypatch.setattr(run, "_FRAMES", 1)
    elif change == "census":
        reason = "totals"
        monkeypatch.setitem(run._CENSUS, "requests", 2)
    elif change == "n":
        reason = "totals"
        old = run.panel.report

        def report(*args):
            d = old(*args)
            d["total"]["all"]["publications"]["all"]["n"] += 1
            return d

        monkeypatch.setattr(run.panel, "report", report)
    else:
        reason = "changed" if change == "mutate" else "clip"
        monkeypatch.setattr(run.inputs, "prepare", lambda root: bank)
        original = run.frames.measure

        def corrupt(*args):
            row = original(*args)
            if args[2]["start"] == 30 * gp.F:
                if change == "mutate":
                    bank.events["cooldown"][gp.ID]["trace"][0][2] = 2.0
                else:
                    bank.events["original"][gp.ID]["clips"][0]["shadow_ms"] += 1
            return row

        monkeypatch.setattr(run.frames, "measure", corrupt)
    with pytest.raises(Invalid, match="ac997_" + reason):
        run.evaluate(tmp_path)


@pytest.mark.parametrize(
    "change", ["observation", "replacement", "clock", "type", "clip_self"]
)
def test_caller_never_seals_changed_observations(bank, monkeypatch, tmp_path, change):
    reason = "observations"
    if change == "type":
        reads = 0

        class Other:
            def binding(self):
                return bank.binding()

        def fake(root):
            nonlocal reads
            reads += 1
            return Other() if reads == 3 else bank

        monkeypatch.setattr(run.inputs, "prepare", fake)
        reason = "final"
    elif change == "clip_self":
        old = run.frames.measure

        def measure(raw, frames, clip):
            clip["shadow_ms"] += 1
            return old(raw, frames, clip)

        monkeypatch.setattr(run.frames, "measure", measure)
        reason = "clip"
    else:
        old = run.panel.report

        def report(cases, events, observations):
            d = old(cases, events, observations)
            if observations[gp.ID]:
                if change == "observation":
                    observations[gp.ID][0]["silent"] = True
                elif change == "clock":
                    events[gp.ID]["trace"][0][2] += 1
                else:
                    observations[gp.ID] = observations[gp.ID][::-1]
            return d

        monkeypatch.setattr(run.panel, "report", report)
        if change == "clock":
            reason = "changed"
    with pytest.raises(Invalid, match="ac997_" + reason):
        run.evaluate(tmp_path)


def test_equal_totals_bind_different_arm_to_its_clip_only(bank, tmp_path):
    a = run.evaluate(tmp_path)
    bank.events["original"][gp.ID]["clips"][1]["shadow_ms"] += 1
    b = run.evaluate(tmp_path)
    assert a["bank_sha256"] != b["bank_sha256"]
    for arm, x in a["arms"].items():
        y = b["arms"][arm]
        assert x["report"] == y["report"]
        assert (x["observations_sha256"] != y["observations_sha256"]) == (
            arm == "original"
        )
    assert all(
        token not in encode(b)
        for token in (
            str(tmp_path).encode(),
            *(k.encode() for k in bank.cases),
            *bank.waves.values(),
        )
    )
