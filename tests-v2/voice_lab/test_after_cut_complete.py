"""HF32-G. Numeric HF32-X fixture, synthetic 1,152-slot manifest and mock effects."""

from copy import deepcopy
import json
from types import SimpleNamespace as Bag

import pytest

import after_cut_complete as score
from experiment import Invalid
from hybrid_run import encode, sha
import test_after_cut_effects as legacy
import test_after_cut_extended as numeric

lab = numeric.lab
g, f, x, s = score.g, score.f, score.x, score.inputs32


def _batch(folder, arm, raw):
    rows = []
    for clip in map(json.loads, raw.splitlines()):
        row = legacy.result(clip, sha(raw))
        row.update({k: clip[k] for k in g.ECHO})
        if arm == "later":
            row.update(schema="nexa-hf32s-v1", intermediate=s.INTERMEDIATE.copy())
        rows.append(row)
    _store(folder, arm, rows)
    return rows


def _store(folder, arm, rows):
    raw = b"".join(map(encode, rows))
    for j in range(1, 4 if arm == "later" else 3):
        numeric._write(folder / f"{arm}{j}.jsonl", raw)


@pytest.fixture
def full(lab, monkeypatch):
    # Use the authentic inventory categories, with fabricated wake traces.
    cases = {c["id"]: dict(c, onset=1280, end=5 * 1280) for c in x.ba.bank._cases()}
    keys = list(cases)
    events = {}
    for i, key in enumerate(keys):
        primary = 0.75 if i in f.GAPS["a"] else legacy.f32(0.6)
        events[key] = dict(frames=64, trace=[(primary, 0.75)] * 64)
    monkeypatch.setattr(g.captures, "_inputs", lambda root: (cases, {}, events))

    meta = {}
    for a, n in (("a", 1), ("b", 2)):
        unresolved = [[i, 1, "no_frozen_match"] for i in f.GAPS[a]]
        counts = dict(
            observed=1152, paired=n, paired_request=n, no_frozen_match=len(unresolved)
        )
        if a == "a":
            unresolved += [[i, 2, "later_turn"] for i in f.LATER]
            counts.update(later_turn=7, not_a_wake=7)
        counts["no_publication"] = 1152 - n - len(unresolved)
        meta[a] = dict(counts=counts, unresolved=sorted(unresolved))
    initial = legacy.batch(
        lab.root,
        [legacy.clip(keys[0])],
        [legacy.clip(keys[0]), legacy.clip(keys[6])],
        meta,
    )
    initial.index["comparison"] = f.ORIGINAL
    pin = legacy.store(initial)
    monkeypatch.setattr(f, "PREVIOUS", pin)
    lab.doc.update(reference=pin, source=g._source())
    monkeypatch.setattr(x.old.gr, "source", g._source)
    for arm, prior in lab.doc["arms"].items():
        prior["reference"] = meta[arm]["input_sha256"]
        prior["counts"].update(
            paired=meta[arm]["counts"]["paired"],
            no_wake=meta[arm]["counts"]["no_publication"],
        )
    lab.doc["drain_audit"]["quarantined_waves"] = [178]
    lab.doc["drain_audit"]["ambient_drain_changes"][0]["index"] = 178
    later_clips = [
        dict(legacy.clip(keys[i]), clip=2, start=(29 + i % 2) * 1280) for i in f.LATER
    ]
    late_raw = b"".join(map(encode, later_clips))
    numeric._write(lab.proof / "later.jsonl", late_raw)
    proof_pin = numeric._seal(lab)
    monkeypatch.setattr(s, "PROOF", proof_pin)
    recipe = s._recipe(proof_pin)
    monkeypatch.setattr(x.ep.br.fa, "_source", lambda: deepcopy(recipe["source"]))
    monkeypatch.setattr(x.ep.br.fa, "_packages", lambda: deepcopy(recipe["packages"]))
    extended_pin = numeric._run(lab)
    assert len(lab.calls) == 32
    # Scoring must only verify the tape, even if the simulated GPU is now absent.
    monkeypatch.setattr(x.engine, "_decode", lambda *args: pytest.fail("inference"))
    extra = numeric._dir(lab.root / "extra")
    later = numeric._dir(lab.root / "later")
    more = {a: _batch(extra, a, (lab.out / (a + ".jsonl")).read_bytes()) for a in "ab"}
    late = _batch(later, "later", late_raw)
    for folder in (initial.target, extra):
        for tag in ("a1", "a2", "b1", "b2"):
            numeric._write(folder / (tag + ".time"), b"not evidence")
    args = dict(
        root=lab.root,
        inputs=initial.source,
        pin=pin,
        outputs=initial.target,
        proof=lab.proof,
        proof_pin=proof_pin,
        later=later,
        extended=lab.out,
        extended_pin=extended_pin,
        extra=extra,
    )
    return Bag(
        args=args,
        initial=initial,
        extra=more,
        later=late,
        lab=lab,
        events=events,
        keys=keys,
    )


def _cli(args):
    out = [str(args["root"])]
    for key, v in args.items():
        if key != "root":
            out.extend(
                ["--" + key.replace("_", "-"), v if isinstance(v, str) else v.name]
            )
    return out


def test_cli_pinned_replay_preserves_all_denominators_and_redacts(full, capsys):
    args = _cli(full.args)
    assert score.main(args) == 0
    raw = capsys.readouterr().out.encode()
    assert score.main(args + ["--verify", sha(raw)]) == 0
    assert raw == capsys.readouterr().out.encode()
    report = json.loads(raw)
    assert raw == encode(report)
    assert report["schema"] == "nexa-hf32g-v1"
    assert report["synthetic_only"] and not report["independent_validation"]
    assert (
        not report["production_authorized_by_report"]
        and not report["physical_actions_measured"]
    )
    assert report["verified_waves"] == report["observed_waves"] == 1152
    assert report["quarantine"]["ambient_only"] == [178]
    assert report["quarantine"]["changes"] == 1
    assert report["coverage"]["a"] == dict(
        waves=1152,
        original=1,
        extended=3,
        primary_tested=4,
        primary_untested=1148,
        later_only=7,
        no_wake=1141,
        unresolved=0,
    )
    assert report["coverage"]["b"]["primary_tested"] == 10
    assert report["extended"]["a"]["groups"]["all"]["tested"] == 3
    assert report["extended"]["b"]["groups"]["all"]["tested"] == 8
    primary = report["groups"]["all"]
    assert primary["a"]["counts"]["rejected"] == 4
    assert primary["a"]["counts"]["untested"] == 1148
    assert primary["b"]["counts"]["rejected"] == 10
    assert primary["comparison"]["both"] == 4
    assert report["later"]["intermediate"]["expired_followups"] == 7
    assert report["later"]["groups"]["all"]["rejected"] == 7
    assert report["later"]["groups"]["controls"]["tested"] == 4
    assert report["exposure"]["a"]["all"]["rejected"] == 11
    assert report["exposure"]["b"]["all"]["untested"] == 1142
    legacy_report = g.compare(
        full.args["root"], full.args["inputs"], full.args["pin"], full.args["outputs"]
    )
    assert (
        report["evidence"]["original_results_sha256"] == legacy_report["results_sha256"]
    )
    assert len(report["evidence"]["later"]["output_sha256"]) == 3
    for text in (b"privado_sintetico", b"unique-", b'synthetic"', b"blind-4"):
        assert text not in raw
    assert score.main(args + ["--verify", "0" * 64]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "HF32-G invalid\n"


def test_later_effects_are_observed_without_ever_becoming_first_turn_success(full):
    before = score.compare(**full.args)
    legacy.action(full.later[0], "off")
    legacy.action(full.later[3], "off")
    full.later[1]["reason"] = "private_synthetic_reason"
    _store(full.args["later"], "later", full.later)
    after = score.compare(**full.args)
    assert (
        before["groups"] == after["groups"]
        and before["primary_sha256"] == after["primary_sha256"]
    )
    assert after["later"]["primary_credit"] == 0
    counts = after["later"]["groups"]["all"]
    assert counts["admitted"] == 2 and counts["rejected"] == 5
    assert counts["latent_correct_action"] == 1 and counts["control_action"] == 1
    assert after["exposure"]["a"]["controls"]["wrong_action"] == 1
    assert after["groups"]["all"]["a"]["counts"]["correct_action"] == 0
    assert b"private_synthetic_reason" not in encode(after)


def test_real_primary_from_extra_is_scored_and_skip_is_not_a_denial(full):
    rows = full.extra["b"]
    legacy.action(rows[0], "on")
    rows[1].update(
        turn=False,
        skip="stale_captures",
        reason=None,
        path=None,
        multi_rate_gate=None,
        reads_requested=0,
        reads_used=0,
    )
    _store(full.args["extra"], "b", rows)
    report = score.compare(**full.args)
    totals = report["groups"]["all"]["b"]["counts"]
    assert totals["admitted"] == totals["skipped"] == totals["correct_action"] == 1
    assert totals["tested"] == 10 and totals["rejected"] == 8
    assert totals["untested"] == 1142


@pytest.mark.parametrize("target", ["outputs", "extra", "later"])
def test_one_replica_is_not_enough_even_for_unreported_codes(full, target):
    name = "later3" if target == "later" else "b2"
    path = full.args[target] / (name + ".jsonl")
    rows = numeric._lines(path)
    rows[-1]["reason"] = "new_unreported_code"
    numeric._write(path, b"".join(map(encode, rows)))
    with pytest.raises(Invalid, match="replica"):
        score.compare(**full.args)


@pytest.mark.parametrize(
    "damage",
    [
        "schema",
        "first",
        "ordinal",
        "intermediate",
        "read",
        "missing",
        "other",
        "parent",
        "late",
        "discarded",
        "origin",
        "shift",
        "repeat",
        "unexpected",
        "duplicate",
    ],
)
def test_later_rejects_even_three_identical_malformed_observations(full, damage):
    row = full.later[0]
    if damage == "schema":
        row["schema"] = g.SCHEMA
    elif damage == "first":
        row["first_reason"] = "other"
    elif damage == "ordinal":
        row["clip"] = 1
    elif damage == "intermediate":
        row["intermediate"]["clip"] = True
    elif damage == "read":
        row["intermediate"]["reads_requested"] = 1
    elif damage == "missing":
        del row["intermediate"]
    elif damage == "other":
        row["intermediate"]["extra"] = 0
    elif damage == "parent":
        row["intermediate"]["parent"] = False
    elif damage == "late":
        row["intermediate"]["delivery_ms"] += 80
    elif damage == "discarded":
        row["intermediate"]["turn"] = True
    elif damage == "origin":
        row["input_sha256"] = [0] * 32
    elif damage == "shift":
        row["delivery_ms"] += 1
    elif damage == "repeat":
        full.later[1] = row
    elif damage == "unexpected":
        row["confirmed"] = True
    elif damage == "duplicate":
        full.later.append(row)
    _store(full.args["later"], "later", full.later)
    with pytest.raises(Invalid):
        score.compare(**full.args)


@pytest.mark.parametrize(
    "field,value",
    [
        ("clip", 1),
        ("clip", 2.0),
        ("parent", True),
        ("kind", 5),
        ("start", 35840),
        ("start", 39680),
        ("samples", 1280),
        ("shadow", "x"),
        ("score", 0.5),
    ],
)
def test_later_validates_real_ordinal_and_trace_before_scoring(full, field, value):
    row = numeric._lines(full.lab.proof / "later.jsonl")[0]
    with pytest.raises(Invalid):
        s._second(6, dict(row, **{field: value}), full.events[row["id"]], full.later[0])


@pytest.mark.parametrize("key", ["pin", "proof_pin", "extended_pin"])
def test_external_pins_required_separately(full, key):
    full.args[key] = "0" * 64
    with pytest.raises(Invalid):
        score.compare(**full.args)


@pytest.mark.parametrize("change", ["sha", "recipe", "clip", "read", "position"])
def test_extended_inputs_bound_to_actual_reverse_decode_even_if_resealed(full, change):
    path = full.args["extended"]
    index = json.loads((path / "index.json").read_bytes())
    if change == "sha":
        index["hf32t"] = "0" * 64
    elif change == "recipe":
        index["padding_ms"] = 0
    elif change == "position":
        index["passes"]["reverse"]["order"].reverse()
    else:
        key = "reverse-b.jsonl" if change == "read" else "b.jsonl"
        rows = numeric._lines(path / key)
        if change == "read":
            rows[0]["reads"][0]["avg_logprob"] = -0.75
        else:
            rows[0]["start"] += 1280
        index["files"][key] = numeric._write(path / key, b"".join(map(encode, rows)))
    full.args["extended_pin"] = numeric._write(path / "index.json", encode(index))
    with pytest.raises(Invalid, match="hf32g_recipe|hf32g_decode"):
        score.compare(**full.args)


def test_drain_quarantine_is_specific_to_the_sealed_ambient_wave(full, monkeypatch):
    audit = full.lab.doc["drain_audit"]
    audit["quarantined_waves"] = [180]
    audit["ambient_drain_changes"][0]["index"] = 180
    pin = numeric._seal(full.lab)
    full.args["proof_pin"] = pin
    monkeypatch.setattr(s, "PROOF", pin)
    with pytest.raises(Invalid, match="hf32g_proof"):
        score.compare(**full.args)


def test_extra_admission_must_echo_bound_input_and_matching_scores(full):
    for row in full.extra["a"]:
        row["input_sha256_hex"] = full.args["pin"]
    _store(full.args["extra"], "a", full.extra["a"])
    with pytest.raises(Invalid, match="hf31g_identity"):
        score.compare(**full.args)


def test_evidence_must_stay_private_and_stable_through_last_read(full, monkeypatch):
    path = full.args["later"] / "later1.jsonl"
    path.chmod(0o644)
    with pytest.raises(Invalid, match="ac7_private"):
        score.compare(**full.args)
    path.chmod(0o600)
    original = score._merge

    def swap(*args):
        result = original(*args)
        replacement = full.lab.root / "same"
        numeric._write(replacement, path.read_bytes())
        replacement.replace(path)
        return result

    monkeypatch.setattr(score, "_merge", swap)
    with pytest.raises(Invalid, match="hf32g_changed"):
        score.compare(**full.args)
