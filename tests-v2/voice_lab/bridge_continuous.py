"""BA8-C. Project the frozen BA7 screen onto two sealed continuous streams."""

import re
from collections import Counter
from pathlib import Path

import bridge_continuous_inputs as inputs
import bridge_courtesy as ba7
import bridge_front as front
import experiment as exp
import flow_pairs_analysis as analysis
import flow_pairs_score as pairs
from experiment import require
from hybrid_run import encode, sha

ARMS = ("cur", "sub", "ba7")
KINDS = ("requests", "control_first", "control_last")
COMPARISONS = (("cur", "sub"), ("cur", "ba7"), ("sub", "ba7"))


def _alignment(old, new, reverse=False):
    # Extremal ordered embeddings. Equal endpoints for every matched ordinal
    # are necessary and sufficient for a unique embedding, including repeats.
    indices = range(len(new))
    remaining = iter(reversed(indices) if reverse else indices)
    result = []
    for wanted in reversed(old) if reverse else old:
        match = next((i for i in remaining if new[i] == wanted), None)
        if match is None:
            return None
        result.append(match)
    return result[::-1] if reverse else result


def freeze(current, subordinate):
    """Only publication order, identities, type and the frozen shadow grammar."""
    old = [pairs.signature(c) for c in current]
    new = [pairs.signature(c) for c in subordinate]
    ordinary = _alignment(old, new)
    if ordinary is None:
        return "ordinary_not_preserved", None
    if ordinary != _alignment(old, new, True):
        return "ambiguous_extra", None
    extras = [i for i in range(len(new)) if i not in ordinary]
    if any(subordinate[i]["kind"] != 5 for i in extras):
        return "unexpected_primary", None
    return "paired", {i: ba7.literal(subordinate[i]["shadow"]) for i in extras}


def _project(sub, choices, zones):
    clips = sub["clips"]
    kept, extras = [], []
    for i, clip in enumerate(clips):
        if i not in choices:
            kept.append(clip)
            continue
        label = choices[i]
        if label is not None:
            kept.append(clip)
        touched = [z for z, n in zip(zones, clip["overlap"], strict=True) if n]
        extras.append(
            dict(
                ordinal=i,
                literal=label,
                retained=label is not None,
                control=any(not z["request"] for z in touched),
                request=any(z["request"] for z in touched),
                mismatch=label is not None
                and any(z["request"] and label != z["expected"] for z in touched),
                shape=clip["shape"],
                flagged=any(clip[f] for f in pairs.FLAGS),
            )
        )
    # There is no counterfactual pipeline trace or selection counter.
    positions = {
        name: pairs.position(kept, i, zones[i])
        for i, name in enumerate(pairs.POSITIONS)
    }
    return dict(clips=kept, positions=positions), extras


def _blockers(arms, state, extras):
    blocked = set()
    if state != "paired":
        blocked.add(state)
    for name, arm in arms.items():
        if any(c["shape"] == "mixed" for c in arm["clips"]):
            blocked.add(name + "_mixed")
        for position in arm["positions"].values():
            if position["exposed"]:
                blocked.add(name + "_control")
            if position["contacts"] > 1:
                blocked.add(name + "_duplicate")
    for before, after in COMPARISONS:
        if after not in arms:
            continue
        for k in pairs.POSITIONS:
            prior = arms[before]["positions"][k]
            if (
                prior["request"]
                and prior["whole"]
                and not arms[after]["positions"][k]["whole"]
            ):
                blocked.add(after + "_lost_vs_" + before)
    for extra in extras:
        if not extra["retained"]:
            continue
        if extra["shape"] in ("partial", "outside"):
            blocked.add("retained_" + extra["shape"])
        for key in ("mismatch", "flagged"):
            if extra[key]:
                blocked.add("retained_" + key)
    return sorted(blocked)


def record(label, current, subordinate, frozen):
    state, choices = frozen
    zones = label["zones"]
    arms = dict(cur=pairs.score(current, zones), sub=pairs.score(subordinate, zones))
    extras = []
    if choices is not None:
        arms["ba7"], extras = _project(arms["sub"], choices, zones)
        require(
            not pairs.contrast(arms["cur"], arms["ba7"], same_wave=True)[
                "changed_ordinary"
            ],
            "ordinary",
        )
    return dict(
        id=label["id"],
        pair=label["pair"],
        kind=label["kind"],
        gap_frames=label["gap_frames"],
        state=state,
        sources=[z["source"] for z in zones],
        literal_off=[
            k
            for k, z in zip(pairs.POSITIONS, zones, strict=True)
            if z["request"]
            and z["expected"] == "off"
            and z["source"].split("-")[2] == "001"
        ],
        methods=arms,
        extras=extras,
        blockers=_blockers(arms, state, extras),
    )


def _method(rows, name):
    events = [r["methods"][name] for r in rows]
    clips = [c for event in events for c in event["clips"]]
    requests = [r for r in rows if r["kind"] == "requests"]
    result = dict(
        waves=len(events),
        published=len(clips),
        shapes={k: sum(c["shape"] == k for c in clips) for k in pairs.SHAPES},
        alerts={k: sum(c[k] for c in clips) for k in pairs.FLAGS},
        two_requests=len(requests),
        both_whole=sum(
            all(p["whole"] for p in r["methods"][name]["positions"].values())
            for r in requests
        ),
    )
    for key in (*pairs.POSITIONS, "literal_off"):
        positions = [
            r["methods"][name]["positions"][k]
            for r in rows
            for k in (r["literal_off"] if key == "literal_off" else [key])
        ]
        result[key] = analysis.positions(positions)
        result[key]["control_contacts"] = sum(
            p["contacts"] for p in positions if not p["request"]
        )
    if name != "ba7":
        result.update(
            counts={k: sum(e["counts"][k] for e in events) for k in pairs.COUNTERS},
            unresolved_selection_wavs=sum(e["unresolved_selection"] for e in events),
            unlocated_outcome_wavs=sum(e["unlocated_outcome"] for e in events),
        )
    return result


def _movement(rows, before, after):
    result = dict(waves=len(rows))
    for key in (*pairs.POSITIONS, "literal_off"):
        changes = [
            (r["methods"][before]["positions"][k], r["methods"][after]["positions"][k])
            for r in rows
            for k in (r["literal_off"] if key == "literal_off" else [key])
        ]
        hits = [(a["whole"], b["whole"]) for a, b in changes if a["request"]]
        result[key] = dict(
            requests=len(hits),
            baseline_whole=sum(a for a, _ in hits),
            retained=sum(a and b for a, b in hits),
            gained=sum(b and not a for a, b in hits),
            lost=sum(a and not b for a, b in hits),
            controls=len(changes) - len(hits),
            new_exposure=sum(b["exposed"] and not a["exposed"] for a, b in changes),
            extra_control_contacts=sum(
                max(0, b["contacts"] - a["contacts"])
                for a, b in changes
                if not a["request"]
            ),
            new_duplicate=sum(
                b["contacts"] > max(1, a["contacts"]) for a, b in changes
            ),
        )
    return result


def _extras(items):
    return dict(
        clips=len(items),
        control_contacts=sum(x["control"] for x in items),
        request_contacts=sum(x["request"] for x in items),
        shapes={k: sum(x["shape"] == k for x in items) for k in pairs.SHAPES},
        flagged=sum(x["flagged"] for x in items),
        mismatches=sum(x["mismatch"] for x in items),
    )


def summarize(rows):
    matched = [r for r in rows if r["state"] == "paired"]
    extras = [x for r in matched for x in r["extras"]]
    return dict(
        waves=len(rows),
        paired=len(matched),
        unmatched_ids=[r["id"] for r in rows if r["state"] != "paired"],
        blockers=dict(Counter(k for r in rows for k in r["blockers"])),
        methods={a: _method(matched if a == "ba7" else rows, a) for a in ARMS},
        differences={
            b + "_vs_" + a: _movement(matched if b == "ba7" else rows, a, b)
            for a, b in COMPARISONS
        },
        extras=dict(
            observed=_extras(extras),
            retained=_extras([x for x in extras if x["retained"]]),
            discarded=_extras([x for x in extras if not x["retained"]]),
        ),
    )


def report(root):
    cases, streams = inputs.load(root)
    cur, sub = streams["cur"], streams["sub"]
    selections = {k: freeze(cur[k]["clips"], sub[k]["clips"]) for k in cases}
    labels = inputs.labels(root, cases)
    rows = [record(labels[k], cur[k], sub[k], selections[k]) for k in cases]
    overall = summarize(rows)
    control = overall["methods"]["cur"]
    require(
        len(rows) == 360
        and control["literal_off"]["requests"] == 30
        and all(
            control[k]["requests"] == 240 and control[k]["controls"] == 120
            for k in pairs.POSITIONS
        ),
        "population",
    )

    def by_gap(group):
        return {
            str(n): summarize([r for r in group if r["gap_frames"] == n])
            for n in inputs.bank.GAPS
        }

    kinds = {kind: [r for r in rows if r["kind"] == kind] for kind in KINDS}
    return dict(
        schema="nexa-synthetic-bridge-continuous-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        actions_measured=False,
        service_latency_measured=False,
        includes_followups=False,
        pcm_revalidated=False,
        clock="accelerated",
        command_tail="end_of_wave",
        counterexample=bool(overall["blockers"]),
        overall=overall,
        by_gap=by_gap(rows),
        by_kind={
            k: dict(overall=summarize(g), by_gap=by_gap(g)) for k, g in kinds.items()
        },
        records=rows,
    )


def run(root, label, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and re.fullmatch("ba8c-[a-z0-9]{1,16}", label),
        "destination",
    )
    path = root / (label + ".json")
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "file")
    else:
        require(re.fullmatch("[0-9a-f]{64}", verify), "pin")
        inputs.src.read(root, path.name, verify)
    source = inputs.provenance()
    data = encode(dict(source=source, **report(root)))
    require(
        encode(dict(source=source, **report(root))) == data
        and source == inputs.provenance(),
        "changed",
    )
    digest = sha(data)
    if verify is None:
        front._publish(path, data)
    require(
        inputs.src.read(root, path.name, digest) == data
        and (verify is None or verify == digest),
        "mismatch",
    )
    return digest


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    try:
        args = parser.parse_args(argv)
        print(run(args.root, args.label, args.verify))
        return 0
    except (
        exp.Invalid,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
    ):
        print("BA8-C rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
