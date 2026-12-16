"""BA9-R. Artificial events and sealed synthetic house doubles only."""

from copy import deepcopy
import json

import pytest

import bridge_reserves as ba
import bridge_reserves_score as score
import test_modal_reads as lq
import test_speaker_reads as ks
from experiment import Invalid
from hybrid_run import encode, sha
from test_modal_score import bank as modal_bank
from test_transition_report import seal
from test_transition_score import bank, trial

F = score.proof.FRAME


@pytest.mark.parametrize("suite,toy", (("ks2", ks), ("lq1", lq)))
def test_sealed_cache_binds_historical_adapters_and_frame_bits(
    tmp_path, monkeypatch, suite, toy
):
    with monkeypatch.context() as writer:
        # The doubles use the historical adapter on write only.
        writer.setattr(
            ba.ks,
            "_key",
            lambda: ba.ks._cache_key(ba.ks.MANIFEST) | {"adapter": ba.ADAPTERS},
        )
        capture = toy.setup(tmp_path.resolve(), monkeypatch)
    _, cases, streams, origin = ba.historical_inputs(
        capture.root, capture.binding, suite=suite
    )
    assert len(cases) == 2 and origin["seal"] == capture.binding[1]
    assert not capture.calls
    assert all(
        score.screen(a, b).witness_frames == 1
        for a, b in zip(streams["cur"], streams["h90"], strict=True)
    )
    monkeypatch.setattr(ba, "ADAPTERS", list(reversed(ba.ADAPTERS)))
    with pytest.raises(Invalid, match="ba9_archive"):
        ba.historical_inputs(capture.root, capture.binding, suite=suite)


def isolated():
    batch = bank()
    k = next(iter(batch[0]))
    old = deepcopy(batch[1][k])
    trial(batch, k, secondary=True, start=10 * F)
    new = batch[1][k]
    new["trace"][30] = new["trace"][33]
    return old, new


def test_exact_shadow_only_after_an_anchored_increment():
    old, new = isolated()
    plan = score.screen(old, new)
    assert plan.status == score.KEPT and plan.arm == "h90"
    assert plan.literals == ("off",) and plan.witness_frames == 2
    new["clips"][0]["shadow"] = "Nexa, no apagues la luz"
    plan = score.screen(old, new)
    assert plan.status == score.REJECTED and plan.arm == "cur"
    new["clips"][0]["shadow"] = ""
    assert score.screen(old, new).arm == "cur"
    # A tie can have the same maximum and words without witnessing P12.
    old["trace"] = deepcopy(new["trace"])
    tied = score.screen(old, new)
    assert tied.witness_frames == 0 and tied.arm is None


@pytest.mark.parametrize(
    "issue",
    [
        "late_bank",
        "cut",
        "contested",
        "short_tail",
        "edge",
        "no_anchor",
        "no_increment",
        "continued",
        "primary",
        "dropped",
    ],
)
def test_unidentifiable_publication_is_not_a_rejection_or_an_addition(issue):
    old, new = isolated()
    c = new["clips"][0]
    if issue == "late_bank":
        old["trace"][-1] = new["trace"][-1] = [0.0, 0.56, 0.1]
    elif issue == "cut":
        c["leading_speech_cut"] = True
    elif issue == "contested":
        c["solo"] = False
    elif issue == "short_tail":
        c["end"] = (new["frames"] - 23) * F
    elif issue == "edge":
        c["start"] = 0
    elif issue == "no_anchor":
        new["trace"][30] = [0.0, 0.0, 0.1]
    elif issue == "no_increment":
        new["trace"] = old["trace"]
    elif issue == "continued":
        c["command_tail"] = "continued"
    elif issue == "primary":
        c["kind"] = 1
    else:
        old["dropped"] = 1
    p = score.screen(old, new)
    assert (
        p.arm is None and p.abstention and p.status not in (score.KEPT, score.REJECTED)
    )


def test_only_shadow_timing_ignored_and_mixed_order_not_assumed_additive():
    old, new = isolated()
    same = deepcopy(new)
    same["clips"][0]["shadow_ms"] += 25
    assert score.screen(new, same).status == "identical"
    same["clips"][0]["shadow"] = "Nexa, prendé la luz."
    assert score.screen(new, same).abstention == "ordinary_not_preserved"
    same["clips"].append(new["clips"][0])
    assert score.screen(new, same).abstention == "mixed"
    assert score.screen(old, same).abstention == "multiple_new"
    same["clips"].append(new["clips"][0])
    assert score.screen(new, same).abstention == "ambiguous_alignment"
    empty = deepcopy(new)
    empty["clips"] = []
    assert score.screen(new, empty).abstention == "lost_ordinary"
    assert score.screen(old, old).status == "empty"


def test_identity_covers_raw_evidence_and_semantic_routes():
    _, event = isolated()
    plan = score.screen(event, event)
    events = {"cur": {"k": event}, "h90": {"k": event}}
    a, b = dict(shadow_ms=1, x=1), dict(shadow_ms=2, x=1)
    reads = {"cur": {("k", 0): a}, "h90": {("k", 0): b}}
    r = dict.fromkeys(score.ROUTE, None)
    t = r | dict(decision_ms=100, observation_ms=1, input_sha256=[22], max_in_flight=3)
    receipts = {"cur": {("k", 0): r}, "h90": {("k", 0): t}}

    def run():
        return score.continuity({"k": plan}, events, reads, receipts)

    assert run() == {}
    t["reply"] = "fixture"
    assert run() == {"k": "receipt_drift"}
    t["path"] = "other"
    assert run() == {"k": "route_drift"}
    b["x"] = True
    with pytest.raises(Invalid, match="ordinary_read"):
        run()


def setup(root, suite, monkeypatch):
    template = bank() if suite == "ks2" else modal_bank()
    cases = template[0]
    literal = 0 if suite == "ks2" else 6
    good, bad, lost = [
        k for k, c in cases.items() if c["request"] and c["pair"] == literal
    ][:3]
    control = next(
        k for k, c in cases.items() if not c["request"] and c["pair"] == literal
    )
    ordinary = [k for k, c in cases.items() if c["request"] and c["pair"] != literal][
        :4
    ]
    fixture = ba.sv.tr._ks2() if suite == "ks2" else ba.sv.modal.FIXTURE
    path = root / ba.sv.BASE[suite][0]
    path.mkdir()
    (path / "commit").write_text(ba.sv.BRAIN + "\n")
    (path / "input").write_text(fixture.seal + "\n")
    streams, columns = {}, {}
    for arm in ba.sv.tr.ARMS:
        for initial in ba.sv.score.INITIALS:
            batch = deepcopy(template)
            for k in cases:
                if k in ordinary or k == lost and arm == "cur":
                    trial(batch, k, initial)
                elif arm == "h90" and k in (good, bad, control):
                    trial(batch, k, initial, "off", secondary=True, start=10 * F)
                    event = batch[1][k]
                    event["trace"][30] = event["trace"][33]
                    text = "private-canary" if k == bad else "Nexa, apagá la luz"
                    event["clips"][0]["shadow"] = text
                    batch[2][k, 0]["shadow"] = text
                elif arm == "h90" and k == lost:
                    batch[1][k]["trace"][33] = [0.6, 0.0, 0.1]
                    batch[1][k]["peak"] = 0.6
            streams[arm] = list(batch[1].values())
            raw = columns[arm] = b"".join(map(encode, batch[2].values()))
            for mode, suggestion in ba.sv.proof.MODES.items():
                rows = deepcopy(batch[3])
                # A route difference in just one cell should veto every
                # projection of that wave, without hiding observed results.
                if (arm, initial, mode) == ("h90", "on_on", "turn_on"):
                    rows[ordinary[0], 0]["reason"] = "sample"
                out = b"".join(
                    encode(
                        dict(
                            r,
                            input_sha256=list(bytes.fromhex(sha(raw))),
                            suggestion=suggestion,
                        )
                    )
                    for r in rows.values()
                )
                (path / f"{initial}-{arm}-{mode}.jsonl").write_bytes(out)
    monkeypatch.setitem(ba.sv.BASE, suite, (path.name, seal(path)))
    return cases, streams, columns


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    root = tmp_path_factory.mktemp("ba9").resolve()
    with pytest.MonkeyPatch.context() as patch:
        fixtures = {suite: setup(root, suite, patch) for suite in ba.SUITES}

        def frozen(folder, spec):
            assert folder == root
            return fixtures[spec.bank]

        patch.setattr(ba.sv.tr, "_frozen", frozen)
        patch.setattr(ba, "source", lambda: dict(git="fixture"))
        yield root, fixtures


def test_rebuild_ks2_lq1_full_grid_with_real_receipts_and_verify(lab):
    root, inputs = lab
    path = root / "ba9r-check.json"
    pin = ba.run(root, path)
    raw = path.read_bytes()
    assert ba.run(root, path, pin) == pin == sha(raw)
    assert b"private-canary" not in raw and b"Nexa" not in raw and b"blind-" not in raw
    report = json.loads(raw)
    assert not report["production_authorized_by_report"]
    for suite, n, local in (("ks2", 108, 27), ("lq1", 144, 48)):
        result = report["banks"][suite]
        assert len(inputs[suite][0]) == 2 * n
        assert result["coverage"]["requests"]["n"] == n
        assert result["coverage"]["off_here"]["n"] == local
        assert result["coverage"]["controls"]["n"] == n
        assert result["coverage"]["off_here_controls"]["n"] == local
        assert result["coverage"]["off_literal"]["abstentions"] == {"lost_ordinary": 1}
        assert "route_drift" in result["coverage"]["requests"]["abstentions"]
        assert {
            "semantic_drift",
            "internal_control",
            "ba7_control",
            "ba7_risk",
            "ba7_vs_h90_loss",
            "h90_vs_cur_loss",
        } <= set(result["blocked_by"])
        for state in ba.sv.score.INITIALS:
            for mode in ba.sv.proof.MODES:
                group = result["states"][state][mode]
                off = group["off_literal"]
                assert off["abstained"] == 1
                assert off["ba7"]["n"] == n // 12 - 1
                assert (
                    off["ba7"]["n"] == off["paired_cur"]["n"] == off["paired_h90"]["n"]
                )
                assert off["paired_cur"]["waves"].get("first_full_hit", 0) == 0
                assert off["paired_h90"]["waves"]["first_full_hit"] == 2
                assert off["ba7"]["waves"]["first_full_hit"] == 1
                attr = (
                    "first_full_transition"
                    if state.startswith("on_")
                    else "first_full_idempotent"
                )
                assert off["ba7"]["waves"][attr] == 1
                assert off["h90_vs_cur"]["gained"]["first_full_hit"] == 2
                assert off["h90_vs_cur"]["lost"]["first_full_hit"] == 1
                assert off["ba7_vs_cur"]["gained"]["first_full_hit"] == 1
                assert off["ba7_vs_h90"]["lost"]["first_full_hit"] == 1
                assert off["unresolved_cur"]["waves"]["first_full_hit"] == 1
                assert group["requests"]["abstained"] == 2
                control = group["controls"]
                assert control["ba7"]["waves"]["control_attempt"] == 1
                assert control["isolated_kept"]["totals"]["effects"] == 1
                assert not control["ba7"]["waves"].get("first_full_hit")
    with pytest.raises(Invalid, match="exists"):
        ba.run(root, path)
    with pytest.raises(Invalid, match="pin"):
        ba.run(root, path, "f" * 64)


def test_each_receipt_must_still_reference_the_right_arm_and_profile(lab):
    root, inputs = lab
    cases, streams, columns = inputs["ks2"]
    snapshots = deepcopy(streams)
    row = next(r for r in snapshots["h90"] if r["clips"])
    row["clips"][0]["shadow"] = "Nexa"
    with pytest.raises(Invalid, match="ba9_shadow"):
        ba.bind(cases, snapshots, columns)
    events, reads = ba.bind(cases, streams, columns)
    bodies = ba.sv._homes(root, ba.sv.BASE["ks2"], ba.sv.tr.SEAL)
    key = f"{ba.sv.score.INITIALS[0]}-cur-{next(iter(ba.sv.proof.MODES))}.jsonl"
    rows = list(map(json.loads, bodies[key].splitlines()))
    for change in (dict(input_sha256=[0] * 32), dict(suggestion="invalid")):
        broken = encode(rows[0] | change) + b"".join(map(encode, rows[1:]))
        with pytest.raises(Invalid, match="ea2_receipt_pin"):
            next(
                ba.matrix("ks2", cases, events, columns, reads, bodies | {key: broken})
            )
