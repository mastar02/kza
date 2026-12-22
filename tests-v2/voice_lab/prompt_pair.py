"""PJ87-C. Compare a sealed FJ2 acquisition to a pinned candidate or repeat.

The right side must be a candidate. The left may be historical or another
candidate. Distinct candidates can be compared in either direction in the
same acquisition order. Only repetitions of one build may change order.
These comparisons of synthetic receipts do not authorize a deployment.
"""

import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_clock
import journey_delta
import journey_effects
import journey_identity as identity
import journey_inputs as inputs
import journey_pair as pair
import journey_reasons as reasons
import journey_run as run
import journey_score as score
import journey_times
import profile_stage as storage
import prompt_reference as prompt

# These pins bind receipts to builds verified outside this reader.
CANDIDATES = {
    "6f5b40bb0336b8fb02f9acfe421ee48e657244c2": "d4c7aa06c14f9e0f7398fec229053bfee294ad35a58844c22d0eaaa73ec51af9",
    "1b0e07506c9d84dde8110321d0f978be4bfc3ea6": "be38d4aab416f9218665777856412f6b41577a02643aeb986744e678b167a944",
    "15ac51117d34eb5ba141ed41ae85bf9b7e41bc44": "400da54fd29d7467e5906724685751e020b90307011f8a840e5a6b55fb9935fa",
    "178b4039359595b73c42275abc68bb6630c25291": "e8cdc6ac1298570e8895fb75615602ee079e77ef5f6c9bdac3ef92d9a8081794",
    "96b0f0c69990ec072072ddc8bed7b7758a06dc02": "b3a81ae61537f0e5ba9a066c6505c0e88bf275177e554e86c6fe6a1a8c684aa7",
    "5c2f16c732f93ed156f76dbb2cb02e5cfd03e6c8": "06aabbd0616a067154f5f4ca8ab978f20852bd75ebeff671df1e00153af3be13",
    "5da8a1b5139d91937e4d435c592c60d366fdb571": "4a5d9ea155a3c9017df9c9b96ec168bda9667dc9c844e54ece07527dcfd258b7",
    "8733d94b10ed843a4ac43f19be375b5f7f79bd44": "afe6b9f2a79340251f8d2da9dbdeb855d4c2c825630d6aa4479c844218ba526d",
    "e621f686a1ba7efd2f876273fa87f845d45a4835": "95f11c5a5231aa78f5003fe350aa2be4b48df0c93e91ad87e3e9c35122086a6c",
    # LP150 only changes when the primary can preserve its initial frames.
    # The integrated builds and both capture experiments use PJ87 replies.
    "f0163b1617379464cccf6c6c9e673d3cba31d431": "7442d1ea58f8d0f0214d3fa849f6e75c474424524e73da472280193558b4b26b",
    "553d6dc3a9717a5e1351289b455dae7f23b57b74": "642f8c13760533da406254d088746ed0e9e47f43b55e9896fcde7265d7837226",
    "609683445f465518d669a9d0d10b3ac6b3207590": "b276eaa4f207612f559ac4d62bebb73fc42f96082f9be05ff5cc07b5519cc6bd",
    "5a6aee49158b896b54dac5cdc4af841f3e0e1c26": "d44320dd0fb886aa513df37f720bb5f74e1502959d847bd8a4a5380810dc1687",
}


def _registry():
    require(
        type(CANDIDATES) is dict
        and all(
            identity.revision(git)
            and identity.digest(pin)
            and git not in pair.NATIVES
            and pin not in pair.NATIVES.values()
            for git, pin in CANDIDATES.items()
        )
        and len(set(CANDIDATES.values())) == len(CANDIDATES),
        "pj_registry",
    )
    return dict(CANDIDATES)


def _source():
    files = (Path(prompt.__file__), Path(__file__))
    require(
        files == (run.ROOT / "prompt_reference.py", run.ROOT / "prompt_pair.py")
        and all(p.resolve() == p and p.is_file() for p in files),
        "pj_source",
    )
    return run.source(), *(exp.digest(p) for p in files)


def _inputs(root, specs):
    require(
        type(specs) is list and 0 < len(specs) <= max(pair.BATCHES.values()),
        "pj_length",
    )
    paths = []
    for spec in specs:
        require(
            type(spec) is str and re.fullmatch("[a-z0-9-]{1,55}=[0-9a-f]{64}", spec),
            "pj_pin",
        )
        label, pin = spec.split("=")
        paths.append((root / ("fj1-" + label), pin))
    return paths


def _origin(idx, asr):
    registry = _registry()
    binary = idx["binary"]
    git = binary["git"]
    require(
        idx["source"]["git"] == identity.PRODUCER
        and sha(encode(idx["source"])) == identity.SOURCE
        and sha(encode(asr["identity"])) == pair.READS
        and binary["test"] == inputs.TEST
        and git in registry
        and registry[git] == binary["sha256"],
        "pj_origin",
    )
    options = dict(idx["options"])
    number = options.pop("batch")
    require(type(number) is int and options["arm"] in pair.BATCHES, "pj_batch")
    return dict(binary=git, sha256=binary["sha256"], options=options), number


def _response(row, w, t, decisions, kind, guides):
    playback, category, label = reasons._response(row, w, t, decisions, kind)
    if category == "clarification" and label in ("climate", "scene"):
        # These strings belong to the historical oracle, even on a control.
        return playback, "other", "none"
    # Like FJ2, label what was actually played even on a control. This
    # observation cannot grant reply credit. The oracle and the control's
    # exposure bits were checked separately before the labels are attached.
    if (
        playback == "complete"
        and category == "other"
        and len(decisions) == 1
        and decisions[0]["admitted"]
        and len(row["speech"]) == 1
        and row["speech"][0] in guides
        and t["session_ok"]
        and not (w["attempted"] or w["transition"] or w["false_confirmation"])
        and not {"multiple_commands", "turn_failed", "late_action"}.intersection(
            w["reasons"]
        )
    ):
        return playback, "clarification", guides[row["speech"][0]]
    return playback, category, label


def _turns(row):
    return [
        e["body"]["value"]
        for e in row["events"]
        if e["event"] == "turn" and "admitted" in e["body"]["value"]
    ]


def _corrections(cases, rows):
    # The historical FJ2 domain codes this as "other". Preserve the exact
    # decision positions separately, in zero-based BA1 and turn order.
    positions = {key: i for i, key in enumerate(cases)}
    hits = []
    for row in rows:
        for j, turn in enumerate(_turns(row)):
            if turn.get("reason") == "incomplete_light_correction":
                require(turn["admitted"] is False, "pj_correction")
                hits.append((positions[row["case"]["id"]], j))
    return dict(
        turns=len(hits),
        positions=sorted({i for i, _ in hits}),
        digest=sha(encode(sorted(hits))),
    )


def _reading(case, row, item, guides):
    # reasons._reading hardcodes both the original replies and effects.check.
    # Reconcile the candidate's entire item against the authenticated row.
    w = journey_effects._check(case, row, prompt.oracle)
    t = journey_clock._check(case, row, prompt.oracle)
    kind = prompt.oracle(case, row["case"]["initial"])["kind"]
    check = score._item(case, row, item["signal"], w, t, kind)
    require(encode(check) == encode(item), "pj_alignment")
    decisions = [reasons._decision(turn) for turn in _turns(row)]
    receipts = [
        dict(status=r["status"], leaves=[e["status"] for e in r["effects"]])
        for r in row["history"]["receipts"]
    ]
    playback, response, guide = _response(row, w, t, decisions, kind, guides)
    updates = [
        label
        for reason, label in (
            ("turn_failed", "failed"),
            ("late_action", "action_recorded"),
        )
        if reason in w["reasons"]
    ]
    labels = dict(
        turn_update="both" if len(updates) == 2 else updates[0] if updates else "none",
        first=check["first"],
        **reasons._decision_labels(decisions, receipts),
        model_calls=reasons._count(row["house"]["llm_calls"]),
        posts=reasons._count(check["posts"]),
        state_change="observed" if w["transition"] else "none",
        playback=playback,
        response=response,
        prompt=guide,
        reply="supported" if w["reply_ok"] else "not_proven",
        tail=t["tail"],
    )
    return dict(
        condition=dict(row["case"]),
        bits=check["bits"],
        labels=labels,
        decisions=decisions,
        receipts=receipts,
    )


def _candidate(root, cases, paths):
    rows, items, records = [], [], []
    base = None
    for n, (folder, pin) in enumerate(paths):
        _, batch, asr, idx = run.verified(root, folder, pin, cases)
        meta, number = _origin(idx, asr)
        if base is None:
            base = meta
        require(
            base == meta
            and n == number
            and len(paths) == pair.BATCHES[meta["options"]["arm"]],
            "pj_batches",
        )
        items.extend(prompt.analyze(root, cases, batch, asr))
        rows.extend(batch)
        records.append(
            dict(
                pin=pin,
                native=idx["native"],
                calls=asr["counts"],
                asr_load_ns=asr["load_ns"],
            )
        )
    opts = base["options"]
    keys = [key for key, c in cases.items() if c["cohort"] == opts["arm"]]
    if opts["order"] == "reverse":
        keys.reverse()
    require(
        [r["case"]["id"] for r in rows] == [x["case"]["id"] for x in items] == keys,
        "pj_inventory",
    )
    stats, bits = score.summarize(cases, items)
    perf = journey_times.summarize(
        rows, [x["clock"] for x in items], [x["signal"] for x in items]
    )
    guides = {
        prompt.oracle(c)["reply"]: c["expected"].removeprefix("ask_")
        for c in cases.values()
        if c["expected"] in ("ask_climate", "ask_scene")
    }
    require(
        len(guides) == 2 and set(guides.values()) == {"climate", "scene"}, "pj_guides"
    )
    readings = {
        k: _reading(cases[k], r, x, guides)
        for k, r, x in zip(keys, rows, items, strict=True)
    }
    require(encode(reasons._bits(readings)) == encode(bits), "pj_bits")
    return (
        dict(
            **base,
            acquisitions=records,
            counts=stats,
            performance=perf,
            incomplete_light_correction=_corrections(cases, rows),
        ),
        bits,
        readings,
    )


def build(root, before, after):
    with run._evidence():
        storage.private(root, folder=True)
        registry = _registry()
        left, right = _inputs(root, before), _inputs(root, after)
        folders = [folder for folder, _ in left + right]
        require(len(set(folders)) == len(folders), "pj_unique")
        stamps = [run._stamp(root, path) for path in folders]
        src, oracle_sha, pair_sha = _source()
        cases = inputs.bank(root)
        matrix = encode(list(cases.items()))
        # This pinned header only chooses the verifier. Each side must then
        # pass full reconstruction of every receipt, calendar and ASR record.
        folder, pin = left[0]
        header = storage.record(
            storage.locked(folder / run.OUTPUTS[-1], pin), "pj_index"
        )
        if header["binary"]["git"] in pair.NATIVES:
            a, bits, first = pair._series(root, cases, before)
        else:
            a, bits, first = _candidate(root, cases, left)
        b, other, second = _candidate(root, cases, right)
        delta = journey_delta.compare(cases, bits, other)
        decision, routes = pair._routes(cases, a, b, delta, first, second)
        decision["repeat_correction_divergence"] = (
            decision["repetition"]
            and a["incomplete_light_correction"] != b["incomplete_light_correction"]
        )
        if decision["repeat_correction_divergence"]:
            decision.update(
                discard=True,
                blockers=sorted(set(decision["blockers"]) | {"repeat_divergence"}),
            )
        require(
            matrix
            == encode(list(cases.items()))
            == encode(list(inputs.bank(root).items()))
            and _source() == (src, oracle_sha, pair_sha)
            and _registry() == registry
            and stamps == [run._stamp(root, path) for path in folders],
            "pj_changed",
        )
        return encode(
            dict(
                schema="nexa-synthetic-fj2-prompt-pair-v1",
                **score._SCOPES,
                **decision,
                source=src["git"],
                code=sha(encode(src)),
                prompt_reference_sha256=oracle_sha,
                prompt_pair_sha256=pair_sha,
                matrix=inputs.MATRIX,
                assets=inputs.ASSETS,
                driver=identity.PRODUCER,
                driver_sha256=identity.SOURCE,
                asr_sha256=pair.READS,
                before=a,
                after=b,
                delta=delta,
                routes=routes,
            )
        )


def publish(root, label, before, after, verify=None):
    require(type(label) is str and re.fullmatch("[a-z0-9-]{1,52}", label), "pj_label")
    out = root / ("fj1-score-" + label)
    if verify is None:
        require(not os.path.lexists(out), "pj_new")
    else:
        require(identity.digest(verify), "pj_digest")
    data = build(root, before, after)
    if verify is None:
        storage.store_new(root, out, {pair.REPORT: data})
        verify = sha(data)
    storage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {pair.REPORT}
        and storage.locked(out / pair.REPORT, verify) == data,
        "pj_result",
    )
    return verify


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("label")
        p.add_argument("--before", nargs="+", required=True, action="append")
        p.add_argument("--after", nargs="+", required=True, action="append")
        p.add_argument("--verify", action="append")
        a = p.parse_args(argv)
        # No later occurrence may replace a seal from the same invocation.
        [before], [after], [verify] = a.before, a.after, a.verify or [None]
        print(publish(a.root, a.label, before, after, verify))
    except (Exception, KeyboardInterrupt, SystemExit):
        print("pj_pair_failure", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    raise SystemExit(main())
