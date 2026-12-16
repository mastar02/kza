"""SV2-B. Pair sealed secondary verifiers against one frozen synthetic Brain."""

from pathlib import Path
import re

import aux_states_pairs as pairs
import boundary_proof as proof
import endpoint_report as ep
import experiment as exp
import modal_report as modal
import transition_diff as diff
import transition_report as tr
import transition_score as score
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

BRAIN = "d9cd24f4a49edae3c9ec6e76228f47981b106922"
BASE = {
    "ks2": (
        "rc40trks3",
        "8c32a1fa6f023c9cfe3b3fadce50ef2fd3fea56e74204af8a0296be2b628253a",
    ),
    "lq1": (
        "rc40lqtr2",
        "b0854486b35b81beaada1aff489706a15a36cb5ad9ab2019a32d8a185fc350e0",
    ),
}
CONDITIONS = tuple(f"{initial}-{arm}" for initial in score.INITIALS for arm in tr.ARMS)
INVENTORY = {"commit", "input", "output.pins"} | {
    f"{c}-{m}.jsonl" for c in CONDITIONS for m in proof.MODES
}
INDEX = r"[1-9][0-9]{0,3}"


def source():
    return dict(
        modal.source(),
        sv2={
            name: exp.digest(exp.LAB / name)
            for name in (
                "aux_states.py",
                "aux_states_pairs.py",
                "AUX_STATES.md",
                "aux_tempo.py",
                "sherpa_score.py",
                "verifier_compare.py",
                "word_context_score.py",
                "rate_views.py",
                "third_vote_report.py",
                "light_losses_score.py",
                "ablate_transcript.py",
                "rebind_reads.py",
                "fresh_bank.py",
                "hybrid_run.py",
            )
        },
    )


def _homes(root, house, reader_seal):
    name, seal = house
    path = root / name
    require(
        path.resolve() == path
        and path.is_dir()
        and {p.name for p in path.iterdir()} == INVENTORY,
        "sv2_inventory",
    )
    return proof.receipt_files(path, CONDITIONS, seal, BRAIN, reader_seal)


def _hashes(columns):
    require(columns.keys() == set(tr.ARMS), "sv2_columns")
    return {arm: sha(data) for arm, data in columns.items()}


def _load(root, suite, reader, house):
    from aux_tempo import load_verified

    fixture = tr._ks2() if suite == "ks2" else modal.FIXTURE
    baseline = tr._frozen(root, fixture)
    cases, events, columns, report = load_verified(
        root, root / reader[0], suite, reader[1]
    )
    origin = dict(
        reader=fixture.reader,
        producer=fixture.producer,
        seal=fixture.seal,
        capture=list(fixture.capture),
        manifest=fixture.manifest,
        files=_hashes(baseline[2]),
    )
    require(
        sha(encode(report)) == reader[1]
        and report["schema"] == "nexa-sv2-reads-v1"
        and report["suite"] == suite
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False
        and re.fullmatch("[0-9a-f]{40}", report["source"]["git"])
        and report["baseline"] == origin
        and report["files"] == _hashes(columns)
        and encode(list(cases.items())) == encode(list(baseline[0].items()))
        and events.keys() == baseline[1].keys() == set(tr.ARMS),
        "sv2_origin",
    )
    homes = (_homes(root, BASE[suite], fixture.seal), _homes(root, house, reader[1]))
    provenance = dict(
        baseline=origin,
        reader_git=report["source"]["git"],
        files=report["files"],
        reads_sha256=reader[1],
        brain=BRAIN,
        receipts_sha256=dict(before=BASE[suite][1], after=house[1]),
    )
    return (baseline, (cases, events, columns)), homes, provenance


def _bind(inputs, arm):
    """The only permitted replacement is a kind-5 shadow shared by both views."""
    cases, original, _ = inputs[0]
    streams = tuple(events[arm] for _, events, _ in inputs)
    native = tuple({e["id"]: e for e in stream} for stream in streams)
    require(
        all([e["id"] for e in stream] == list(cases) for stream in streams),
        "sv2_order",
    )
    slots = [(k, i) for k, e in native[0].items() for i in range(len(e["clips"]))]
    require(slots, "sv2_empty_column")
    raw = tuple(columns[arm] for _, _, columns in inputs)
    readings = tuple(ep._slots(data, slots) for data in raw)
    projected, expected = [], bytearray()
    for event in original[arm]:
        clips = []
        for i, clip in enumerate(event["clips"]):
            slot = event["id"], i
            before, after = (r[slot] for r in readings)
            require(clip["shadow"] == before["shadow"], "sv2_original_shadow")
            change = {"shadow": after["shadow"]} if clip["kind"] == 5 else {}
            clips.append(clip | change)
            expected.extend(encode(before | change))
        projected.append(dict(event, clips=clips))
    require(
        expected == raw[1] and encode(projected) == encode(streams[1]),
        "sv2_other_change",
    )
    return native, raw, readings


def _matrix(suite, inputs, homes):
    cases = inputs[0][0]
    evaluate = score.summarize if suite == "ks2" else modal.modal_score.summarize
    reports = {v: {} for v in tr.VERSIONS}
    lexical, contacts = {}, {}
    for arm in tr.ARMS:
        native, raw, readings = _bind(inputs, arm)
        lexical[arm] = pairs.lexical(cases, native[0], *readings)
        contacts[arm] = {}
        for version in tr.VERSIONS:
            reports[version][arm] = {}
        for initial in score.INITIALS:
            contacts[arm][initial] = {}
            for version in tr.VERSIONS:
                reports[version][arm][initial] = {}
            for mode, suggestion in proof.MODES.items():
                rows = []
                name = f"{initial}-{arm}-{mode}.jsonl"
                for i, version in enumerate(tr.VERSIONS):
                    receipts = ep._slots(homes[i][name], list(readings[i]))
                    proof.bind_receipts(raw[i], receipts.values(), suggestion)
                    reports[version][arm][initial][mode] = evaluate(
                        cases,
                        native[i],
                        readings[i],
                        receipts,
                        initial=initial,
                        profile=(4, suggestion),
                    )
                    rows.append(receipts)
                contacts[arm][initial][mode] = pairs.receipts(cases, readings, rows)
    design, protocol = (
        (diff._design(), "tr1") if suite == "ks2" else (modal._design(), "lq1")
    )
    differences = pairs.compare(reports, design, protocol)
    rejected, benefit = {}, {}
    for arm, result in differences["before_to_after"].items():
        rejected[arm] = bool(
            result["rejected"]
            or lexical[arm]["blocked_by"]
            or any(
                c["blocked_by"]
                for modes in contacts[arm].values()
                for c in modes.values()
            )
        )
        benefit[arm] = any(
            c["requests"]["first_full_hit"]["gained"]
            for state in result["initials"].values()
            for c in state["modes"].values()
        )
    return dict(
        reports=reports,
        differences=differences,
        secondary_text=lexical,
        contacts=contacts,
        any_first_full_gain=benefit,
        rejected_by_arm=rejected,
        rejected=any(rejected.values()),
    )


def run(root, label, suite, reader, house, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and suite in BASE
        and re.fullmatch(f"sv2-report-{suite}-r" + INDEX, label)
        and re.fullmatch(f"sv2-{suite}-rc40sv2r" + INDEX, reader[0])
        and re.fullmatch(f"rc40sv2{suite[:2]}" + INDEX, house[0])
        and tr.PIN.fullmatch(reader[1])
        and tr.PIN.fullmatch(house[1]),
        "sv2_arguments",
    )
    out = root / (label + ".json")
    require(
        not out.is_symlink()
        and (
            (verify is None and not out.exists())
            or (
                verify is not None
                and tr.PIN.fullmatch(verify)
                and sha(read(out, tr.MAX)) == verify
            )
        ),
        "sv2_output",
    )
    src = source()
    inputs, homes, pins = _load(root, suite, reader, house)
    result = _matrix(suite, inputs, homes)
    data = encode(
        dict(
            schema="nexa-sv2-states-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            suite=suite,
            source=src,
            verifier=dict(before="parakeet", after="cohere_nano"),
            provenance=pins,
            **result,
        )
    )
    require(
        0 < len(data) <= tr.MAX
        and _load(root, suite, reader, house) == (inputs, homes, pins)
        and source() == src,
        "sv2_drift",
    )
    if verify is None:
        publish(out, data)
    require(
        read(out, tr.MAX) == data and (verify is None or sha(data) == verify),
        "sv2_result",
    )
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("--suite", choices=tuple(BASE), required=True)
    for flag in ("reader", "house"):
        p.add_argument("--" + flag, nargs=2, required=True, metavar=("RUN", "SHA256"))
    p.add_argument("--verify")
    try:
        a = p.parse_args(argv)
        print(run(a.root, a.label, a.suite, a.reader, a.house, a.verify))
        return 0
    except (ImportError, RuntimeError):
        print("SV2 unavailable")
        return 3
    except (exp.Invalid, OSError, ValueError, KeyError, TypeError):
        print("SV2 rejected")
        return 2
    except Exception:
        print("SV2 internal error")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
