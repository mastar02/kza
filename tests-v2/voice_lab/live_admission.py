"""BA14-E. Transfer only authenticated individual mock turns after event parity."""

import json
import wave
from collections import Counter
from pathlib import Path

import bridge_admission as ba
import bridge_courtesy as courtesy
import bridge_front as front
import bridge_preflight_score as score
import bridge_proof as proof
import bridge_proof_inputs as native
import experiment as exp
import p12_increment_inputs as src
from experiment import require
from pair_safety_observe import coverage
from rebind_reads import BANKS, same

ARMS = ("current", "observe", "veto")
BA7 = (
    "ba7p-rc45ba7p1.json",
    "30428efc5d5b6f69df05e4c4f3fbe1c136866c187886d653faadfa6412382071",
)


def _reference(root):
    # Fix every choice before opening any simulator result. BA3-R validates
    # the BA1 captures, crops, reads and all three sets of Brain receipts.
    ba4, ba5, choices = courtesy.screen(root)
    _, rows, evidence, samples = src.load(root)
    keys = [s.key for s in samples]
    courtesy._checked_baseline(
        root, courtesy.formulas.compare(rows, evidence, keys, ba4, ba5)
    )
    result = score.report(rows, evidence, keys, choices)
    result["rule"] = "literal_v3"
    sealed = json.loads(src.read(root, *BA7), object_pairs_hook=src.unique)
    require(
        sealed["source"]["frozen"] == courtesy.FROZEN
        and sealed["synthetic_only"] is True
        and sealed["production_authorized_by_report"] is False
        and same(sealed["ba7"], result),
        "live_projection",
    )
    pins = json.loads(
        src.read(root, "rc34ba1/summary.json", front.SUMMARY),
        object_pairs_hook=src.unique,
    )["inputs"]
    return rows, result, pins


def _expected(root, split, pins, choices):
    def events(tag):
        name = f"{tag}-{split}/capture.jsonl"
        return src.mapping(src.read(root, name, pins[name]))

    current = events("rc25pre2-cur")
    observe = events("rc26br2")
    veto = {}
    for key, row in observe.items():
        if key in choices:
            (clip,) = row["clips"]
            require(
                not current[key]["clips"]
                and clip["kind"] == 5
                and choices[key]
                == dict(
                    literal=courtesy.literal(clip["shadow"]),
                    clip_sha256=proof.signature(clip),
                ),
                "live_extra",
            )
            if choices[key]["literal"] is None:
                # The proposal was selected. The screen withdraws it before
                # publication, which settles exactly one new lab drop.
                row = row | dict(clips=[], dropped=row["dropped"] + 1)
        veto[key] = row
    return dict(current=current, observe=observe, veto=veto)


def _diff(a, b):
    # Both events are validated against the same manifest in order. The
    # inference clock belongs to the common cache, unlike the live verifier.
    for name in sorted(native.EVENT - {"clips"}):
        if not same(a[name], b[name]):
            yield name
    old, new = a["clips"], b["clips"]
    if len(old) != len(new):
        yield "added_publication" if len(new) > len(old) else "lost_publication"
    elif old and proof.signature(old[0]) != proof.signature(new[0]):
        for name in sorted(native.CLIP - {"shadow_ms"}):
            if not same(old[0][name], new[0][name]):
                yield "clip_" + name


def _parity(cases, expected, actual):
    require(
        type(actual) is dict
        and all(type(row) is dict and row["id"] == k for k, row in actual.items()),
        "live_identity",
    )
    native.validate_events(actual, cases)
    require(list(expected) == list(cases), "live_order")
    differences = Counter()
    changed = 0
    for k in cases:
        causes = tuple(_diff(expected[k], actual[k]))
        changed += bool(causes)
        differences.update(causes)
    return dict(
        waves=len(cases),
        different_waves=changed,
        expected_publications=sum(len(e["clips"]) for e in expected.values()),
        actual_publications=sum(len(e["clips"]) for e in actual.values()),
        differences_by_field=dict(differences),
    )


def _profile(cases, rows, streams, profile, group, comparison):
    # At most one clip per wave. Distinguish BA1's successful outcome
    # from full coverage of the annotated speech. Neither implies that a
    # physical state actually changed in a fresh, initially-off fixture.
    controls, requests = {}, {}
    for arm in ARMS:
        observed, shapes, successes = [], Counter(), Counter()
        for row in rows:
            key = row["id"]
            clips = streams[arm][key]["clips"]
            # Same choice as BA7. Ordinary receipts have zero semantic drift.
            extra = row["origin"] == "new" and bool(clips)
            side = "subordinate" if arm == "observe" or extra else "current"
            record = row["profiles"][profile][side]
            require(("published" in record["flags"]) == bool(clips), "live_receipt")
            if row["cohort"] == "control":
                observed.append(record)
                continue
            geometry = "unpublished"
            if clips:
                bounds = cases[key]["onset"], cases[key]["end"]
                geometry = coverage(bounds, clips[0])["state"]
            shapes[geometry] += 1
            if record["correct"]:
                successes[geometry] += 1
        controls[arm] = score._exposure(observed)
        requests[arm] = {
            k: dict(waves=shapes[k], hits=successes[k])
            for k in ("unpublished", "missed", "partial", "complete")
        }

    def accuracy(counts):
        gained = len(counts["gained_vs_ordinary"])
        lost = len(counts["lost_vs_observed"])
        require(
            counts["ordinary"] + gained == counts["projected"]
            and counts["projected"] + lost == counts["observed"],
            "live_counts",
        )
        return dict(
            n=counts["n"],
            current=counts["ordinary"],
            observe=counts["observed"],
            veto=counts["projected"],
            gained_vs_current=gained,
            lost_vs_observe=lost,
        )

    outcomes = {k: accuracy(v) for k, v in group["accuracy"].items()}
    for arm, outcomes_by_shape in requests.items():
        require(
            sum(v["waves"] for v in outcomes_by_shape.values())
            == outcomes["requests"]["n"]
            and sum(v["hits"] for v in outcomes_by_shape.values())
            == outcomes["requests"][arm],
            "live_geometry",
        )
    return dict(
        accuracy=outcomes,
        first_request_coverage=requests,
        current=group["ordinary"],
        observe=group["observed"],
        veto=group["projected"],
        controls=controls,
        observe_extra=group["observed_extra"],
        veto_extra=group["retained_extra"],
        withheld_in_veto=group["discarded_extra"],
        retained_risks=dict(
            Counter(f for flags in comparison["risk"].values() for f in flags)
        ),
    )


def _bank(root, split, streams, rows, projection, pins):
    require(type(streams) is dict and streams.keys() == set(ARMS), "live_arms")
    cases = src.mapping(src.read(root, f"{split}/manifest.jsonl", BANKS[split]))
    require([r["id"] for r in rows] == list(cases), "live_population")
    choices = projection["choices"]
    expected = _expected(root, split, pins, choices)
    parity = {arm: _parity(cases, expected[arm], streams[arm]) for arm in ARMS}
    # No cherry-picking compatible events or profiles within a divergent bank.
    if any(result["different_waves"] for result in parity.values()):
        return dict(parity=parity, attributed=False, profiles=None)
    group = projection["by_bank"][split]
    return dict(
        parity=parity,
        attributed=True,
        waves=group["waves"],
        observe_extra=group["verified_and_published"],
        veto_extra=group["projected_extra_publications"],
        withheld_in_veto=group["discarded_publications"],
        profiles={
            p: _profile(
                cases,
                rows,
                streams,
                p,
                group["profiles"][p],
                projection["comparison"][split][p],
            )
            for p in ba.PROFILES
        },
    )


def report(root: Path, captures: dict) -> dict:
    """No inference. The caller separately authenticates BA14 runs and probe origin."""
    try:
        require(root == exp.outside(root) and root.is_dir(), "live_root")
        require(
            type(captures) is dict and captures.keys() == ba.GRID.keys(), "live_banks"
        )
        rows, projection, pins = _reference(root)
        banks = {
            s: _bank(root, s, captures[s], rows[s], projection, pins) for s in ba.GRID
        }
        matched = all(g["attributed"] for g in banks.values())
        blockers = set(projection["blockers"]) if matched else {"capture_drift"}
        if matched and not projection["zero_new_internal_control_checks"]:
            blockers.add("internal_control")
        return dict(
            schema="nexa-synthetic-live-admission-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            scope="ba1_individual_mock_turns",
            initial_light_on=False,
            initial_cosmos_on=False,
            profiles_are_model_suggestions=True,
            transitions_measured=False,
            physical_actions_measured=False,
            inference_executed=False,
            all_banks_attributed=matched,
            blocked_by=sorted(blockers),
            by_bank=banks,
        )
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        EOFError,
        wave.Error,
        StopIteration,
    ):
        raise exp.Invalid("live_evidence") from None
