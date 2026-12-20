"""HF32-F. Reconcile every later wake against HF31 and GR5 on sealed BA15.

FollowUp has no STT script. Its intervening publication has its own
causal test in HF32-S. A different interval requires a fresh decode.
"""

from pathlib import Path
import re
import sys

import after_cut_bind as old
import after_cut_receipts as stamps
import after_cut_drain as drain
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage

LATER = (6, 14, 30, 62, 78, 110, 126)
GAPS = {"a": (49, 205, 865), "b": (17, 49, 65, 89, 205, 209, 865, 913)}
ORIGINAL = "170c77160cd23c49491c8d230c673e8746e7659d783a8810e6f49c6ff38c8e16"
PREVIOUS = "71bdeebe27134a4b4a8517444af96e6716b4a2f878039ddfa7cb597d136cf2d6"
N = 1152


def _authenticate(root, proof, pin, legacy, paths, *, inspect=None):
    require(
        type(pin) is str
        and re.fullmatch("[0-9a-f]{64}", pin)
        and len(paths) in (2, 4)
        and len(set(paths)) == len(paths),
        "hf32f_arguments",
    )
    supplied = stage.locked(proof, pin)
    previous = stage.record(stage.locked(legacy, ORIGINAL), "hf32f_previous")
    report, arms = stamps.acquire(root, "cut-proof", *paths[:2], paths[2:] or None)
    require(
        supplied == encode(report)
        and (
            inspect is not None
            or report["legacy_observation_sha256"] == previous["observation_sha256"]
        )
        and report["waves"] == previous["waves"] == N
        and previous["mode"] == "cut",
        "hf32f_projection",
    )
    if inspect is not None:
        return arms, drain.reconcile(legacy, ORIGINAL, inspect, arms, report)
    return arms


def _later(key, i, clips):
    """Match the exact ordered publication pair expected by the HF32-S fixture."""
    require(
        i in LATER and key == f"blind-40-{i//4:03}-2" and len(clips) == 2,
        "hf32f_population",
    )
    a, b = clips
    require(
        a["ordinal"] == 1
        and a["kind"] == "FollowUp"
        and a["start"] == 34560
        and a["end"] == 46080
        and a["samples"] == 11520
        and a["parent"] == 0
        and a["has_parent"] is True
        and b["ordinal"] == 2
        and b["kind"] == "Command"
        and b["start"] in (37120, 38400)
        and b["end"] >= 56320
        and b["parent"] is None
        and b["has_parent"] is False
        and all(c["after_snapshot"] is False for c in clips),
        "hf32f_sequence",
    )


def _header(key, c):
    require(
        c["kind"] in old.KINDS
        and c["ambiguous_source"] is False
        and c["continues_segment"] is False
        and c["parent"] in (0, None)
        and c["start"] is not None
        and c["end"] - c["start"] == c["samples"]
        and c["has_parent"] is (c["parent"] is not None)
        and c["shadow_nonempty"] is bool(c["shadow"].strip()),
        "hf32f_flags",
    )
    return dict(
        schema="nexa-synthetic-v1",
        id=key,
        kind=old.KINDS[c["kind"]],
        score=c["wake_score"],
        solo=c["uncontested_wake"],
        parent=c["has_parent"],
        clip=c["ordinal"],
        **{
            k: c[k]
            for k in (
                "rms",
                "samples",
                "start",
                "shadow",
                "leading_speech_cut",
                "command_tail",
            )
        },
    )


def _match(bank, columns, key, c):
    """Require identical PCM, interval and receipt. Preserve the actual ordinal."""
    actual = _header(key, c)
    candidates = set()
    for arm, events in bank.batch[1].items():
        for source in events[key]["clips"]:
            cell = bank.keys[bank.slots[arm][key]]
            if not old._binding(c, source, cell):
                continue
            raw = old._make(key, c, columns[arm][key], source)
            data = stage.record(raw, "hf32f_data")
            for k, v in actual.items():
                require(encode(data[k]) == encode(v), "hf32f_mismatch_" + k)
            candidates.add(raw)
    require(len(candidates) <= 1, "hf32f_disagreement")
    return candidates.pop() if candidates else None


def _column(bank, columns, rows, arm):
    paired, later, gaps = [], [], []
    missing = 0
    for i, ((key, case), row) in enumerate(
        zip(bank.batch[0].items(), rows, strict=True)
    ):
        require(
            (row["id"], row["index"], row["sha256"]) == (key, i, case["sha256"]),
            "hf32f_order",
        )
        clips = row["observation"]["clips"]
        wakes = [c for c in clips if c["kind"] in old.KINDS]
        require(len(wakes) <= 1, "hf32f_multiple")
        if not wakes:
            missing += 1
            continue
        c = wakes[0]
        hit = _match(bank, columns, key, c)
        if c["ordinal"] > 1:
            require(arm == "a" and hit is not None, "hf32f_later")
            _later(key, i, clips)
            later.append((i, hit))
        elif hit is not None:
            paired.append(hit)
        else:
            gaps.append(
                dict(
                    index=i,
                    pcm_sha256=c["pcm_sha256"],
                    sha256=case["sha256"],
                    header=_header(key, c),
                )
            )
    metrics = dict(
        no_wake=missing, paired=len(paired), later=len(later), gaps=len(gaps)
    )
    require(sum(metrics.values()) == len(rows), "hf32f_coverage")
    return b"".join(paired), later, gaps, metrics


def _reconcile(arm, data, original):
    body, later, gaps, metrics = data
    require(
        tuple(i for i, _ in later) == (LATER if arm == "a" else ())
        and tuple(g["index"] for g in gaps) == GAPS[arm]
        and sha(body) == original["input_sha256"]
        and sum(metrics.values()) == N,
        "hf32f_lineage",
    )
    census = [[i, 2, "later_turn"] for i, _ in later] + [
        [g["index"], 1, "no_frozen_match"] for g in gaps
    ]
    require(encode(sorted(census)) == encode(original["unresolved"]), "hf32f_census")


def _distinct(gaps):
    """Only PCM and source must agree to reuse the two reads across deliveries."""
    seen = {}
    for arm in "ab":
        for g in gaps[arm]:
            h = g["header"]
            key = g["pcm_sha256"]
            facts = [g["index"], g["sha256"], h["id"], h["start"], h["samples"]]
            require(seen.setdefault(key, facts) == facts, "hf32f_collision")
    require(
        len(seen) == len(GAPS["b"]) and len(seen) == len({v[0] for v in seen.values()}),
        "hf32f_gap_count",
    )
    return len(seen)


def bind(root, proof, pin, legacy, previous, paths, out, verify=None, *, inspect=None):
    stage.private(root, folder=True)
    stage.private(previous, folder=True)
    baseline = stage.record(
        stage.locked(previous / "index.json", PREVIOUS), "hf32f_previous"
    )
    require(baseline["comparison"] == ORIGINAL, "hf32f_previous")
    source = old.gr.source()
    require(source["analysis"] == old.ANALYSIS, "hf32f_source")
    result = _authenticate(root, proof, pin, legacy, paths, inspect=inspect)
    if inspect is not None:
        captures, delta = result
    else:
        captures, delta = result, None
    bank = old.gr.inventory(root)
    _, columns = old.gr.score._prepare(*bank.batch)
    meta, gaps, files = {}, {}, {}
    for arm, rows in zip("ab", captures, strict=True):
        result = _column(bank, columns, rows, arm)
        _reconcile(arm, result, baseline["arms"][arm])
        body, later, gaps[arm], metrics = result
        meta[arm] = dict(counts=metrics, reference=sha(body))
        require(
            stage.locked(previous / (arm + ".jsonl"), sha(body)) == body,
            "hf32f_reference",
        )
        if arm == "a":
            files["later.jsonl"] = b"".join(r for _, r in later)
    files["extended.json"] = encode(gaps)
    index = encode(
        dict(
            schema="nexa-hf32t-v1" if inspect is not None else "nexa-hf32f-v1",
            drain_audit=delta,
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            comparison=pin,
            projection=ORIGINAL,
            reference=PREVIOUS,
            source=source,
            scripts={
                Path(p).name: exp.digest(Path(p))
                for p in (__file__, stamps.__file__, old.__file__)
            },
            reads=old.gr.SUMMARY,
            arms=meta,
            proof_runs=len(paths),
            distinct_missing=_distinct(gaps),
            files={k: sha(v) for k, v in files.items()},
        )
    )
    files["index.json"] = index
    require(
        source == old.gr.source() and pin == sha(stage.locked(proof, pin)),
        "hf32f_changed",
    )
    if verify is None:
        stage.store_new(root, out, files)
    else:
        require(sha(index) == verify, "hf32f_verification")
    stage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == set(files)
        and all(stage.locked(out / k, sha(v)) == v for k, v in files.items()),
        "hf32f_stored",
    )
    return sha(index)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for k in ("root", "proof", "legacy", "previous", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument("--captures", required=True, nargs="+", type=Path)
    p.add_argument("--verify")
    p.add_argument("--audit-drain", type=Path, nargs=2, metavar=("OLD_A", "OLD_B"))
    a = p.parse_args(argv)
    try:
        pin = bind(
            a.root,
            a.proof,
            a.pin,
            a.legacy,
            a.previous,
            a.captures,
            a.out,
            a.verify,
            inspect=a.audit_drain,
        )
    except (
        Invalid,
        AttributeError,
        TypeError,
        ValueError,
        OSError,
        KeyError,
        IndexError,
        OverflowError,
    ):
        print("HF32-F invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
