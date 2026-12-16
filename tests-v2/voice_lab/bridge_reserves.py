"""BA9-R. Rebuild only the original KS2 and LQ1 Parakeet simulations."""

import re
from dataclasses import replace
from functools import partial
from pathlib import Path

import aux_states as sv
import bridge_reserves_score as score
import experiment as exp
import modal_reads as lq
import speaker_reads as ks
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

PROTOCOL = "8095ecf67de6e10876719412b8c6cc941c7cd84e"
SUITES = ("ks2", "lq1")
# Same ordered tuple in both writers. The current mod.rs has since changed.
ADAPTERS = [
    "a2737f3e74ccdc50e12c4a61a3991f0c65490fb2f978baaabeb928955598deec",
    "4ba887bd17766933f4632095a096314ed5e370ef6797ab22fa4520d2485050d1",
    "e17243b72b062ba564ba1d5b1e054c3d16241ce1c4386a9d6d7c28c6b80812dd",
]
FROZEN = {
    "aux_states.py": "27c230a5bf6b6649a70f6e565047a5815e9c5786b8cd7a5ad76fd9e7f6292193",
    "transition_report.py": "32aa92bda835e3386480fd12c5eef7318f677bda622216bb93bd680993690379",
    "modal_report.py": "9d8d8aedffbe7ad3b5a2400961e09252ea98ab7ce384e632551deeddcb713e79",
    "name_cover.py": "f64bcd0ce5d388f7012067a202a158bf284eea5976d4226b10785ff6b5a0383f",
    "bridge_continuous.py": "1ba17145db708fd7f2e3ad4b813649595cae4607f45ac9402b573c174d8e78f0",
    "bridge_continuous_inputs.py": "898efe7e2837c7f784fd16d0c4a3671c512b862a5b9114c7c8df61e81f6537a0",
    "bridge_proof.py": "0057b97b3b2b6c5d81b91d41278a3e2f247f27bc9e571cb148b67d297d7c0717",
    "bridge_proof_inputs.py": "b74d401598f061f38153bc96a4b89e573ddd5c184f3ca33f5f78ffbe7b4e4c1c",
    **score.alignment.inputs.FROZEN,
}


def source():
    require(
        all(exp.digest(exp.LAB / name) == pin for name, pin in FROZEN.items()),
        "ba9_frozen",
    )
    return dict(
        sv.source(),
        frozen=FROZEN,
        diagnostic={
            f: exp.digest(exp.LAB / f)
            for f in (
                "bridge_reserves.py",
                "bridge_reserves_score.py",
                "BRIDGE_RESERVES.md",
            )
        },
    )


def historical_inputs(root, capture, *, suite):
    """Recheck both original native adapters instead of hashing today's code as theirs."""
    require(suite in SUITES, "ba9_suite")
    if suite == "ks2":
        reader, native = ks, "ks1"
        bank = root / "ks1-bank-a"
        ks.ks.verify(root, bank, ks.MANIFEST)
        body = read(bank / "manifest.jsonl", 2**20)
        require(sha(body) == ks.MANIFEST, "ba9_manifest")
        cases = {row["id"]: row for row in map(ks.parse, body.splitlines())}
    else:
        reader, native = lq, "lq1"
        bank, cases = lq._bank(root)
    data, meta = reader._capture(root, capture)
    archive = ks.parse(data[reader.SCORES])["bank"]
    key = ks._cache_key(reader.MANIFEST) | {"adapter": ADAPTERS}
    waves = archive["waves"]
    require(
        archive.keys() == {"key", "waves"}
        and ks.binder.same(archive["key"], key)
        and ks.native.archive_sha(key, waves) == meta["files"][reader.SCORES],
        "ba9_archive",
    )
    events = ks._native_streams(cases, data, meta["files"], key, native)
    ks._check_frames(bank, events, waves)
    return bank, cases, events, meta


def bind(cases, streams, columns):
    events, reads = {}, {}
    require(streams.keys() == columns.keys() == set(sv.tr.ARMS), "ba9_arms")
    for arm in sv.tr.ARMS:
        require([e["id"] for e in streams[arm]] == list(cases), "ba9_order")
        native = events[arm] = {e["id"]: e for e in streams[arm]}
        score.proof.source.validate_events(native, cases)
        slots = [(k, i) for k, e in native.items() for i in range(len(e["clips"]))]
        reads[arm] = sv.ep._slots(columns[arm], slots)
        for k, i in slots:
            require(
                reads[arm][k, i]["shadow"] == native[k]["clips"][i]["shadow"],
                "ba9_shadow",
            )
    return events, reads


def matrix(suite, cases, events, columns, reads, bodies):
    require(
        suite in SUITES
        and bodies.keys() == sv.INVENTORY - {"commit", "input", "output.pins"},
        "ba9_grid",
    )
    evaluate, design, protocol = (
        (sv.score.summarize, sv.diff._design(), "tr1")
        if suite == "ks2"
        else (sv.modal.modal_score.summarize, sv.modal._design(), "lq1")
    )
    grid, _, needed = design
    require(list(grid) == list(cases), "ba9_order")
    for initial in sv.score.INITIALS:
        for mode, suggestion in sv.proof.MODES.items():
            arms, receipts = {}, {}
            for arm in sv.tr.ARMS:
                rows = receipts[arm] = sv.ep._slots(
                    bodies[f"{initial}-{arm}-{mode}.jsonl"], reads[arm]
                )
                sv.proof.bind_receipts(columns[arm], rows.values(), suggestion)
                report = evaluate(
                    cases,
                    events[arm],
                    reads[arm],
                    rows,
                    initial=initial,
                    profile=(4, suggestion),
                )
                sv.diff._index(report, grid, needed[initial], initial, mode, protocol)
                arms[arm] = {
                    k: score.observe(c, events[arm][k], rows, report["cases"][k])
                    for k, c in cases.items()
                }
            yield initial, mode, arms, receipts


def aggregate(suite, cases, events, columns, reads, bodies, plans):
    cells = {}
    veto = set()
    drift = {}
    for initial, mode, arms, receipts in matrix(
        suite, cases, events, columns, reads, bodies
    ):
        different = score.continuity(plans, events, reads, receipts)
        for key, reason in different.items():
            if drift.get(key) != "route_drift":
                drift[key] = reason
        cells[initial, mode] = arms, different
    # Require continuity in every original cell. Do not pick a favorable
    # receipt, change the screen or substitute H90 for a missing baseline.
    fixed = {
        k: p._replace(abstention=drift[k]) if k in drift else p
        for k, p in plans.items()
    }
    groups = score.groups(suite, cases)
    coverage = {
        name: score.coverage(keys, cases, fixed, events)
        for name, keys in groups.items()
    }
    if any(p.abstention for p in fixed.values()):
        veto.add("unresolved")
    if drift:
        veto.add("semantic_drift")
    for arm in ("cur", "h90", "ba7"):
        if coverage["controls"][arm]["published"]:
            veto.add(arm + "_control")
        for role in ("requests", "controls"):
            if coverage[role][arm]["multiple"]:
                veto.add(arm + "_multiple")
    if coverage["requests"]["diagnostics"]["isolated_category_mismatch"]:
        veto.add("category_mismatch")
    if any(
        group["diagnostics"][f"isolated_kept_{shape}"]
        for group in (coverage["requests"], coverage["controls"])
        for shape in ("partial", "missed")
    ):
        veto.add("incomplete_kept")
    if {score.KEPT, score.REJECTED} & coverage["controls"]["status"].keys():
        veto.add("internal_control")
    states = {}
    for (initial, mode), (arms, different) in cells.items():
        cell = states.setdefault(initial, {})[mode] = {
            name: score.summary(keys, fixed, arms, different)
            for name, keys in groups.items()
        }
        for role in ("requests", "controls"):
            row = cell[role]
            for arm in ("cur", "h90", "ba7"):
                if row[arm]["waves"].keys() & set(sv.score.RISKS):
                    veto.add(arm + "_risk")
            for comparison in ("h90_vs_cur", "ba7_vs_h90", "ba7_vs_cur"):
                if row[comparison]["lost"]["first_full_hit"]:
                    veto.add(comparison + "_loss")
    return dict(coverage=coverage, states=states, blocked_by=sorted(veto))


def suite_report(root, suite):
    require(suite in SUITES, "ba9_suite")
    fixture = sv.tr._ks2() if suite == "ks2" else sv.modal.FIXTURE
    fixture = replace(fixture, inputs=partial(historical_inputs, suite=suite))
    cases, streams, columns = sv.tr._frozen(root, fixture)
    events, reads = bind(cases, streams, columns)
    plans = {k: score.screen(events["cur"][k], events["h90"][k]) for k in cases}
    houses = sv._homes(root, sv.BASE[suite], fixture.seal)
    result = aggregate(suite, cases, events, columns, reads, houses, plans)
    return dict(
        evidence=dict(
            manifest=fixture.manifest,
            capture=fixture.capture,
            capture_adapters=ADAPTERS,
            reader=fixture.reader,
            reader_git=fixture.producer,
            reader_sha256=fixture.seal,
            columns=sv._hashes(columns),
            house=sv.BASE[suite],
            brain=sv.BRAIN,
        ),
        **result,
    )


def payload(root, origin):
    return encode(
        dict(
            schema="nexa-synthetic-bridge-reserves-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            inference_executed=False,
            source=origin,
            protocol=PROTOCOL,
            banks={key: suite_report(root, key) for key in SUITES},
        )
    )


def run(root, out, verify=None):
    require(
        root.is_dir()
        and root == exp.outside(root)
        and out.parent == root
        and out == exp.outside(out)
        and not out.is_symlink()
        and re.fullmatch(r"ba9r-[a-z0-9]{1,24}\.json", out.name),
        "ba9_target",
    )
    if verify is None:
        require(not out.exists(), "ba9_exists")
    else:
        require(
            sv.tr.PIN.fullmatch(verify) and sha(read(out, sv.tr.MAX)) == verify,
            "ba9_pin",
        )
    origin = source()
    raw = payload(root, origin)
    require(
        len(raw) <= sv.tr.MAX and payload(root, origin) == raw and source() == origin,
        "ba9_drift",
    )
    if verify is None:
        publish(out, raw)
    require(
        read(out, sv.tr.MAX) == raw and (verify is None or sha(raw) == verify),
        "ba9_output",
    )
    return sha(raw)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.out, args.verify))
        return 0
    except (exp.Invalid, ValueError) as error:
        code = error.args[0] if len(error.args) == 1 else None
        if type(code) is str and re.fullmatch(
            r"(?:ba9|tr1|ks2|lq1|ea[12]|sv2|invalid)_[a-z0-9_]{1,40}", code
        ):
            print(code)
            return 2
    except Exception:
        pass
    print("ba9_failed")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
