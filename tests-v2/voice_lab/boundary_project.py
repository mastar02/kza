"""EA2-PG. Project verified isolated outcomes onto exact synthetic G captures."""

from __future__ import annotations

import re
from pathlib import Path

import boundary_audit as audit
import boundary_decisions as dec
import boundary_proof as proof
import boundary_score as score
import experiment as exp
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha

ARMS = "abcdef"
READS = "rc38ea2r2"
HOUSE = "rc38ea2n2"
G = (
    "g",
    "rc38ea2g1",
    "3dba34edc6fe0ccb6130a0c04df460c797dcac65",
    "93bcc21b7268ab23cc99188d525bd10ae3b316b1f50c08858e07a9720811f06a",
)


def select(b, f, g):
    """Use complete canonical rows, including non-deliveries. No receipt access."""
    require(all(len(v) == score.N for v in (b, f, g)), "ea2p_coverage")
    sources, ties = [], []
    for left, right, row in zip(b, f, g, strict=True):
        target = encode(row)
        match_b, match_f = encode(left) == target, encode(right) == target
        require(match_b or match_f, "ea2p_unseen")
        sources.append("b" if match_b else "f")
        ties.append(match_b and match_f)
    return sources, ties


def _captures(root, trials, arm):
    args = [
        (k, trials[k]["label"], trials[k]["commit"], trials[k]["sha256"]) for k in "abf"
    ] + [arm]
    # EA2-R checks both banks, native replicas, VAD, offsets and waveform hashes.
    report = audit.evaluate(root, args)
    frozen, paths = audit.files(root, args)
    require(report["trials"] == frozen, "ea2p_trials")
    rows = audit.readings({"g": frozen["g"]}, paths)["g"]
    return rows, dict(**frozen["g"], audit_sha256=sha(encode(report)))


def _outcomes(cases, native, payloads, groups, bodies, mode, suggestion):
    # Check every complete native run separately, even C/D/E. Never splice
    # receipts or evaluate a concurrency trace made from selected cases.
    waves = {}
    for k in ARMS:
        rows = proof.records(bodies[f"{k}-{mode}.jsonl"], False)
        proof.bind_receipts(payloads[k], rows, suggestion)
        events, bound, _ = dec._bind(cases, native[k], groups[k], rows, suggestion)
        waves[k] = [dec._wave(event, bound) for event in events]
    return waves


def _changes(pairs, field):
    counts = dict(neither=0, gained=0, lost=0, both=0)
    for a, g in pairs:
        before, after = bool(a.get(field)), bool(g.get(field))
        counts[("neither", "gained", "lost", "both")[2 * before + after]] += 1
    return counts


def _summary(baseline, projected):
    cases = [w.event.case for w in projected]
    a = [w.outcome for w in baseline]
    g = [w.outcome for w in projected]
    transitions = proof.transitions(cases, a, g)
    pairs = list(zip(a, g, strict=True))
    for label, group in (
        ("requests", [p for p, c in zip(pairs, cases, strict=True) if c["request"]]),
        ("off_here", [p for p, c in zip(pairs, cases, strict=True) if c["item"] == 0]),
        (
            "controls",
            [p for p, c in zip(pairs, cases, strict=True) if not c["request"]],
        ),
    ):
        section = transitions[label]
        for key in ("admitted", "response", "effect", "model_called", "duplicate"):
            if key not in section:
                section[key] = _changes(group, key)
    transitions["risks"] = dict(n=len(pairs)) | {
        k: _changes(pairs, k) for k in dec._RISKS
    }
    return dict(
        overall=dec._slice(projected),
        off_here=dec._requests([w for w in projected if w.event.case["item"] == 0]),
        vs_a=transitions,
    )


def project(root, inputs, outputs, arm):
    cases, native, payloads, groups, context = proof.checked_inputs(root, *inputs)
    trials = context["trials"]
    require(
        all(set(d) == set(ARMS) for d in (native, payloads, groups, trials)),
        "ea2p_grid",
    )
    g, audited = _captures(root, trials, arm)
    sources, ties = select(native["b"], native["f"], g)
    label, pin, brain = outputs
    bodies = proof.receipt_files(root / label, groups, pin, brain, inputs[1])
    decisions = {}
    for mode, suggestion in proof.MODES.items():
        waves = _outcomes(cases, native, payloads, groups, bodies, mode, suggestion)
        projected = [waves[k][i] for i, k in enumerate(sources)]
        by_profile = {}
        for profile in score.PROFILES:
            indexes = [i for i, c in enumerate(cases) if c["profile"] == profile]
            by_profile[profile] = _summary(
                [waves["a"][i] for i in indexes], [projected[i] for i in indexes]
            )
        decisions[mode] = _summary(waves["a"], projected) | dict(
            by_profile=by_profile,
            different_outcomes_on_ties=sum(
                tie and b.outcome != f.outcome
                for tie, b, f in zip(ties, waves["b"], waves["f"], strict=True)
            ),
        )
    return dict(
        schema="nexa-ea2-projection-v1",
        synthetic_only=True,
        synthetic_pulse_only=True,
        production_authorized_by_report=False,
        projection_only=True,
        measured_g=dict(asr=False, brain=False, concurrency=False, latency=False),
        source=exp.source(),
        asr=dict(context, label=inputs[0]),
        house=dict(label=label, commit=brain, sha256=pin),
        arm=audited,
        selection=dict(
            n=len(sources),
            priority=["b", "f"],
            b_only=sources.count("b") - sum(ties),
            f_only=sources.count("f"),
            both=sum(ties),
            selected={k: sources.count(k) for k in "bf"},
            sources_sha256=sha(encode(sources)),
        ),
        decisions=decisions,
    )


def run(root, inputs, outputs, arm, out, pin=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and out == exp.outside(out)
        and not out.is_symlink()
        and re.fullmatch(r"ea2-projection-[a-z0-9-]+\.json", out.name),
        "ea2p_paths",
    )
    require(tuple(arm) == G, "ea2p_arm")
    for (label, seal, ref), expected in ((inputs, READS), (outputs, HOUSE)):
        require(
            label == expected
            and re.fullmatch("[a-f0-9]{64}", seal)
            and re.fullmatch("[a-f0-9]{40}", ref),
            "ea2p_args",
        )
    if pin is None:
        require(not out.exists(), "ea2p_exists")
    else:
        require(
            re.fullmatch("[a-f0-9]{64}", pin)
            and sha(audit.read(out, proof.MAX)) == pin,
            "ea2p_pin",
        )
    start = exp.source()
    data = encode(project(root, inputs, outputs, arm))
    require(len(data) <= proof.MAX and start == exp.source(), "ea2p_source")
    if pin is None:
        publish(out, data)
    require(
        data == audit.read(out, proof.MAX) and (pin is None or sha(data) == pin),
        "ea2p_drift",
    )
    return sha(data)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    for name, n in (("reads", 3), ("house", 3), ("arm", 4)):
        parser.add_argument("--" + name, nargs=n, action="append", required=True)
    parser.add_argument("--verify", action="append", default=[])
    a = parser.parse_args(argv)
    try:
        require(
            len(a.reads) == len(a.house) == len(a.arm) == 1 and len(a.verify) <= 1,
            "ea2p_repeated",
        )
        print(
            run(
                a.root,
                a.reads[0],
                a.house[0],
                a.arm[0],
                a.out,
                a.verify[0] if a.verify else None,
            )
        )
    except Invalid as exc:
        code = exc.args[0] if len(exc.args) == 1 else None
        print(
            code
            if type(code) is str and re.fullmatch("ea2[dp]?_[a-z_]{1,45}", code)
            else "invalid"
        )
        return 2
    except Exception:
        print("ea2p_failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
