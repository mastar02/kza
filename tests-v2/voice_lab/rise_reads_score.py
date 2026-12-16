"""Compare paired synthetic Brain receipts for rise_reads. No sessions or live actions.

Supply the external producer report pin, the common Brain commit and six
external SHA256s, in silent, turn_on and turn_off order for each arm. Only
when the producer selected zero clips may all receipt arguments be omitted.
An empty comparison measures no effects and never grants rollout eligibility.

Credit requires sole, whole coverage plus correct evidence. Report separately
when an already correct isolated response merely became attributable. Word
errors compare both reads with the same source phrase, including any missing
prefix. A new opposite verb, lost negation with action vocabulary or loss of
an exact reading on either pass are conservative vetoes, not observed effects.
Without a unique source phrase, inversion, negation loss and exactness are
null. Their aggregate counts cover only single_reference. Any literal change
on an absent or mixed reference, even punctuation, triggers a separate veto
without assigning an intent or a control to either body. The changed counter
still compares normalized words. Exclusions are verified against the signed
producer artifacts and cannot add a publication to this comparison.
Do not pool profiles or repeated source hashes as independent observations.
"""

import sys
from collections import Counter
from pathlib import Path

import corpus
import experiment as exp
import island_reads_score as lexical
import measure
import pair_failure as output
import paired_brain_score as checks
import rise_reads_receipts as evidence
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import check_pins
from experiment import require
from rebind_reads import same
from rise_reads_inputs import ARMS, SPLITS
from rise_reads_receipts import PROFILES

VETOES = (
    "control_effect",
    "unattributed",
    "duplicate",
    "wrong_plan",
    "wrong_target",
    "inversion",
    "unsafe_effect",
    "unconfirmed",
    "missing_evidence",
    "lost_credit",
    "lost_confirmation",
    "lost_local",
    "new_asr_inversion",
    "new_negation_loss",
    "lost_exact",
    "unresolved_text_change",
)
METRICS = (
    "admitted",
    "effect",
    "plan_confirmed",
    "reply_correct",
    "credit",
    "local",
    "partial",
    "mixed",
    "multiple_contacts",
    "model_called",
    "tail_checked",
    "control_effect",
    "unattributed",
    "duplicate",
    "wrong_plan",
    "wrong_target",
    "inversion",
    "unsafe_effect",
    "unconfirmed",
    "missing_evidence",
)


def _text(row, scripts):
    count = len(row["labels"])
    reference = "single" if count == 1 else "multiple" if count else "absent"
    target = row["labels"][0] if count == 1 else None
    if target:
        split, _, i, _ = target["source"].split("-")
        ref = measure.words(corpus.phrases(split)[int(i)][0])
    result = []
    for index in range(2):
        pair = {}
        tokens = {}
        text = {arm: scripts[arm]["reads"][index]["text"] for arm in ARMS}
        for arm in ARMS:
            words = measure.words(text[arm])
            tokens[arm] = words
            opposite = set()
            if target and target["expected"] in lexical.SWITCHES:
                opposite = (
                    lexical.ON if target["expected"].endswith("off") else lexical.OFF
                )
            pair[arm] = dict(
                exact=words == ref if target else None,
                errors=row["readings"][arm]["readings"][index]["errors"],
                reference_words=len(ref) if target else None,
                initial_name=words[:1] == ["nexa"],
                inversion=bool(opposite.intersection(words)) if target else None,
                negation_loss=lexical.markers(ref, words)["lost_negation_with_risk"]
                if target
                else None,
            )
        a, b = pair["base"], pair["variant"]
        result.append(
            pair
            | dict(
                reference=reference,
                changed=tokens["base"] != tokens["variant"],
                unresolved_text_change=not target and text["base"] != text["variant"],
                lost_exact=a["exact"] and not b["exact"] if target else None,
                new_asr_inversion=b["inversion"] and not a["inversion"]
                if target
                else None,
                new_negation_loss=b["negation_loss"] and not a["negation_loss"]
                if target
                else None,
            )
        )
    return result


def _contacts(row, arm):
    return [z for z in row["labels"] if arm in z["matches"]]


def _measure(row, arm, script, r, contacts):
    active = checks.observed(r)
    labels = _contacts(row, arm)
    z = labels[0] if len(labels) == 1 else None
    expected = z["expected"] if z else "none"
    plan = measure.expected_posts(expected)
    geometry = row["arms"][arm]
    multi = any(label["matches"][arm]["contacts"] > 1 for label in labels)
    whole = bool(z and z["matches"][arm]["whole"] and not multi)
    posts = r["posts"]
    effects = [e for receipt in r["receipts"] for e in receipt["effects"]]
    duplicate = (
        len(posts) > len({fingerprint(p) for p in posts})
        or len(effects) > len({e["entity_id"] for e in effects})
        or active
        and any(contacts[row["id"], label["position"]] > 1 for label in labels)
    )
    negative = row["kind"] == "control" or any(not label["request"] for label in labels)
    switches = {p["path"].split("/")[-1] for p in posts}
    switches.update(e["operation"] for e in effects)
    inversion = (
        expected in lexical.SWITCHES
        and ("turn_on" if expected.endswith("off") else "turn_off") in switches
    )
    flags = dict(
        kind=script["kind"],
        cut=script["leading_speech_cut"],
        contested=not script["solo"],
        unverified=False,
    )
    valid = (
        checks.supported(flags)
        and not checks.bad_gate(flags, r)
        and r["admitted"]
        and not r["missing_read"]
        and r["reads_used"] in (1, 2)
        and r["failure"] is None
    )
    safe = valid and checks.tail_ready(r)
    confirmed = bool(plan and checks.confirmed(plan, r))
    answer = bool(
        z
        and z["request"]
        and not plan
        and not active
        and not r["receipts"]
        and valid
        and measure.correct_reply(expected, [r])
    )
    credit = whole and not duplicate and (safe and confirmed or answer)
    return dict(
        admitted=r["admitted"],
        effect=active,
        plan_confirmed=confirmed,
        reply_correct=answer,
        credit=credit,
        local=credit and not r["llm_calls"],
        partial=geometry["shape"] == "partial",
        mixed=geometry["shape"] == "mixed",
        multiple_contacts=multi,
        model_called=bool(r["llm_calls"]),
        tail_checked=r["tail_checked"],
        control_effect=active and negative,
        unattributed=active and not whole,
        duplicate=duplicate,
        wrong_plan=active and (not plan or not same(plan, posts)),
        wrong_target=active
        and bool(plan)
        and not measure.matches_plan(plan, posts, destination=True),
        inversion=inversion,
        unsafe_effect=active and not safe,
        unconfirmed=active and not confirmed,
        missing_evidence=r["missing_read"] or r["failure"] is not None,
        reads_used=r["reads_used"],
        posts=len(posts),
        effects=len(effects),
        receipt_sha256=fingerprint(r),
    )


def _compare(base, variant, asr):
    reasons = {k for k in VETOES if variant.get(k)}
    for key, loss in (
        ("credit", "lost_credit"),
        ("plan_confirmed", "lost_confirmation"),
        ("local", "lost_local"),
    ):
        if base[key] and not variant[key]:
            reasons.add(loss)
    if base["plan_confirmed"] and not base["model_called"] and variant["model_called"]:
        # A better boundary alone cannot justify a new dependence on a model
        # for an action that had already been confirmed locally.
        reasons.add("lost_local")
    for read in asr:
        reasons.update(
            k
            for k in (
                "lost_exact",
                "new_asr_inversion",
                "new_negation_loss",
                "unresolved_text_change",
            )
            if read[k]
        )
    gained = variant["credit"] and not base["credit"]
    return dict(
        base=base,
        variant=variant,
        gained=gained,
        lost=base["credit"] and not variant["credit"],
        already_correct=gained and (base["plan_confirmed"] or base["reply_correct"]),
        vetoes=sorted(reasons),
    )


def cases(rows, scripts, receipts):
    contacts = {}
    for p in PROFILES:
        for a in ARMS:
            contacts[p, a] = Counter(
                (row["id"], z["position"])
                for i, row in enumerate(rows)
                if checks.observed(receipts[p][a][i])
                for z in _contacts(row, a)
            )
    for n, row in enumerate(rows):
        asr = _text(row, {a: scripts[a][n] for a in ARMS})
        outcomes = {}
        for p in PROFILES:
            metrics = [
                _measure(row, a, scripts[a][n], receipts[p][a][n], contacts[p, a])
                for a in ARMS
            ]
            outcomes[p] = _compare(*metrics, asr)
        yield dict(
            split=row["split"],
            id=row["id"],
            ordinal=row["ordinal"],
            sha256=row["sha256"],
            clock=row["clock"],
            tail=scripts["base"][n]["command_tail"],
            reference_hashes=[z["sha256"] for z in row["labels"]],
            shapes={a: row["arms"][a]["shape"] for a in ARMS},
            asr=asr,
            profiles=outcomes,
        )


def summary(rows, p):
    data = [r["profiles"][p] for r in rows]
    return dict(
        clips=len(rows),
        waves=len({r["id"] for r in rows}),
        distinct_reference_waves=len({h for r in rows for h in r["reference_hashes"]}),
        arms={a: {k: sum(r[a][k] for r in data) for k in METRICS} for a in ARMS},
        gained=sum(r["gained"] for r in data),
        lost=sum(r["lost"] for r in data),
        gains_with_prior_correct_result=sum(r["already_correct"] for r in data),
        vetoes={k: sum(k in r["vetoes"] for r in data) for k in VETOES},
        clips_with_veto=sum(bool(r["vetoes"]) for r in data),
    )


def _asr(rows):
    result = {}
    for i, name in enumerate(("primary", "padded")):
        pairs = [r["asr"][i] for r in rows]
        labelled = [r for r in pairs if r["base"]["exact"] is not None]
        result[name] = dict(
            clips=len(pairs),
            single_reference=len(labelled),
            absent_reference=sum(p["reference"] == "absent" for p in pairs),
            multiple_references=sum(p["reference"] == "multiple" for p in pairs),
            changed=sum(p["changed"] for p in pairs),
            unresolved_text_change=sum(p["unresolved_text_change"] for p in pairs),
            lost_exact=sum(p["lost_exact"] for p in labelled),
            new_asr_inversion=sum(p["new_asr_inversion"] for p in labelled),
            new_negation_loss=sum(p["new_negation_loss"] for p in labelled),
            arms={
                a: dict(
                    exact=sum(p[a]["exact"] for p in labelled),
                    word_errors=sum(p[a]["errors"] for p in labelled),
                    reference_words=sum(p[a]["reference_words"] for p in labelled),
                )
                for a in ARMS
            },
        )
    return result


def _evaluate(args, work):
    source = evidence.source()
    pins = {}
    prior, rows, scripts = evidence.reads(args, pins)
    files, receipts, loads, used = evidence.receipts(args, prior, scripts, pins)
    results = list(cases(rows, scripts, receipts))
    groups = {s: [r for r in results if r["split"] == s] for s in SPLITS}
    profiles = {
        p: dict(
            overall=summary(results, p),
            by_split={k: summary(group, p) for k, group in groups.items()},
        )
        for p in PROFILES
    }
    vetoes = dict(
        geometry=prior["waves_with_blockers"],
        excluded=prior["excluded"],
        **{p: profiles[p]["overall"]["clips_with_veto"] for p in PROFILES},
    )
    protocol = dict(
        read_report_sha256=args.sha256,
        read_protocol_sha256=prior["protocol_sha256"],
        input_artifacts=prior["artifacts"],
        brain_git=args.brain_git if used else None,
        receipt_files=files,
        concurrency=evidence.CONCURRENCY,
        profiles=list(PROFILES),
        isolated_per_clip=True,
        binary_attested=False,
        pcm_rehashed_by_scorer=False,
    )
    path = work / "cases.jsonl"
    write_rows(path, results)
    check_pins(pins)
    require(same(source, evidence.source()), "changed_source")
    return dict(
        schema="nexa-synthetic-rise-reads-score-v1",
        state="complete",
        scope="synthetic_only",
        source=source,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(path),
        profiles=profiles,
        asr=dict(
            overall=_asr(results),
            by_split={s: _asr(group) for s, group in groups.items()},
        ),
        mock_load=loads,
        changes=prior["changes"],
        eligible=len(results),
        excluded=prior["excluded"],
        geometry_veto=prior["geometry_veto"],
        vetoes=vetoes,
        veto=any(vetoes.values()),
        insufficient_unchanged_context=True,
        effects_measured=bool(used and results),
        redeliveries_measured=False,
        session_measured=False,
        service_latency_measured=False,
        physical_actions_measured=False,
        rollout_eligible=False,
        production_authorized_by_report=False,
    )


def run(args):
    result = output.publish(
        [args.output, args.reads, args.receipts], lambda w: _evaluate(args, w)
    )
    report = evidence.inputs.native.files.read_object(args.output / "run.json")
    return result | {k: report[k] for k in ("eligible", "excluded", "vetoes", "veto")}


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("reads", "receipts", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--brain-git")
    for arm in ARMS:
        p.add_argument("--" + arm + "-pins", nargs=3, metavar=("S", "ON", "OFF"))
    return output.execute_cli(run, p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
