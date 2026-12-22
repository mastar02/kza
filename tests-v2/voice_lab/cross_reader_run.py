"""CR187. Match verified VD54 first segments and test cross-reader agreement.

Follow CROSS_READER.md and the two-checkout arrangement in CT2_RESCUE.md.
Only FT58's pinned synthetic fixture runs. No model, service or live action.
"""

import logging
import os
from pathlib import Path
import sys

import alternate_inputs as alt
import causal_compare as ft56
import cross_reader_score as score
import ct2_rescue_run as cs
from experiment import require
from hybrid_run import encode, sha
import voice_design_journey as journey
import whisper_edges_inputs as edges
import whisper_guard_audio as guard

PLAN = "307ab3a1675a9a830428e17b01dd771b0c7f01c548a6ae768efd66ce3b17b263"
WT102 = "33755bc7517d026ed1077874c07d056311bb25fab6fb754aa542ce59bf3b8bae"
LAYOUT = "e67e792dd87c3669a55c39afba4e0a99c86e45f2b2bad932941695b9697e38dc"
OUTPUT = "cr187-comparison-vd54"
SUITE = "vd54"
VIEWS = ("native", "short", "pause")
SIZES = (198, 235, 235)
REVIEWERS = ("ctces", "rnnte", "q17", "cohere", "nano")
FLAGS = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    physical_actions_measured=False,
    functional_success_measured=False,
    independent_validation=False,
    repeats_are_independent=False,
    room_scored=False,
    eos_observed=False,
)


def _source(root, binary):
    initial = cs._source(root, binary)
    runner = Path(cs.__file__).parent
    plan = runner / "CROSS_READER.md"
    fixture = cs.prior.link.route.router
    require(
        all(
            Path(m.__file__) == folder / (m.__name__ + ".py")
            and Path(m.__file__) == Path(m.__file__).resolve(strict=True)
            for modules, folder in (
                ((cs, score), runner),
                (
                    (
                        alt,
                        ft56,
                        journey,
                        edges,
                        guard,
                        score.measure,
                        score.projection,
                        score.typed,
                    ),
                    cs.exp.LAB,
                ),
            )
            for m in modules
        )
        and Path(__file__) == runner / "cross_reader_run.py"
        and Path(__file__).resolve(strict=True) == Path(__file__)
        and plan.resolve(strict=True) == plan
        and cs.exp.digest(plan) == PLAN
        and score.observer is cs.prior.observer
        and score.paired is cs.prior.paired
        and score.router is fixture is score.typed.router
        and score.REVIEWERS == REVIEWERS
        and edges.VIEWS == VIEWS
        and alt.historical is ft56
        and cs.reader.ORDERS == ("forward", "reverse"),
        "cr187_sources",
    )
    selected = tuple((name, guard.VD_READERS[name]) for name in REVIEWERS)
    require(len({pin for _, pin in selected}) == len(REVIEWERS), "cr187_duplicate")
    return initial, ft56._source(), selected


def _align(data, slots, pcm, layout):
    inventory, originals, windows = data
    journey._blocks(inventory.slots)
    require(
        len(slots) == len(layout) == 240
        and len(pcm) == sum(SIZES)
        and len(originals) == 1580
        and sha(encode(layout)) == LAYOUT,
        "cr187_size",
    )
    copies = {}
    counts = dict.fromkeys(VIEWS, 0)
    for i, (case, wave, _) in enumerate(slots):
        original, _, _, x, _ = inventory.slots[i]
        require(
            encode(case) == encode(original)
            and (
                (wave is None and x is None)
                or (
                    wave is not None
                    and x is not None
                    and wave.shape == x.shape
                    and wave.dtype == x.dtype
                    and wave.tobytes() == x.tobytes()
                )
            ),
            "cr187_case",
        )
        for view in VIEWS:
            entry = edges._first(copies, x, view, windows[view][i], originals)
            require(encode(entry) == encode(layout[i][view]), "cr187_clip")
            counts[view] += int(entry is not None)
    require(
        tuple(counts.values()) == SIZES
        and list(copies) == list(pcm)
        and all(
            x.shape == pcm[k].shape
            and x.dtype == pcm[k].dtype
            and x.tobytes() == pcm[k].tobytes()
            for k, x in copies.items()
        ),
        "cr187_pcm",
    )
    return counts


def _columns(root, source, data, pcm, selected):
    readings = {}
    for item in selected:
        (a, b), changed = ft56._passes(root, source, data, item)
        require(
            list(a) == list(data[1]) == list(reversed(b))
            and type(changed) is int
            and sum(a[k] != b[k] for k in a) == changed,
            "cr187_order",
        )
        readings[item[0]] = ({k: a[k] for k in pcm}, {k: b[k] for k in reversed(pcm)})
    return readings


def _review(root, binary, identity, slots, pcm, layout):
    _, (source, _), selected = identity
    historical = ft56._inventory(root, source)
    counts = _align(historical, slots, pcm, layout)
    readings = _columns(root, source, historical, pcm, selected)
    proof = sha(encode(readings))
    alternate = score.router.inspect(root, binary, cs.BINARY, readings)
    require(sha(encode(readings)) == proof, "cr187_review")
    return (
        readings,
        alternate,
        dict(
            ft56=ft56.INVENTORY,
            segments=counts,
            readers=dict(selected),
            readings=proof,
            proposals=sha(encode(alternate)),
            distinct_texts=len(alternate),
        ),
    )


def _primary(root, binary):
    folder = root / "wt102-comparison-vd54"
    original = cs.ft97._sealed(folder, WT102)
    row = cs.store.record(original[1], "cr187_json")
    pins = cs._inputs(row, SUITE)
    args = (SUITE, cs.BASELINES[SUITE], cs.EXPORTED)
    require(
        cs.prior.run(root, binary, *args, list(pins.values()), verify=WT102) == WT102,
        "cr187_prior",
    )
    scope, columns, data = cs.reader.inventory(root, *args)
    require(
        all(encode(row[k]) == encode(v) for k, v in {**scope[1], **columns}.items()),
        "cr187_header",
    )
    stamps, tapes, telemetry = cs.prior._tapes(root, scope[1], columns, data[1], pins)
    proof = cs.prior._proof(tapes, telemetry, pins)
    receipts = cs.prior.link.inspect(root, binary, cs.BINARY, data[1], tapes)
    require(
        row["receipts"] == sha(encode(receipts))
        and row["distinct_texts"] == len(receipts)
        and encode(row["telemetry"]) == encode(telemetry),
        "cr187_primary",
    )

    def confirm():
        require(
            row["receipts"] == sha(encode(receipts))
            and proof == cs.prior._proof(tapes, telemetry, pins)
            and columns == cs.reader._columns(SUITE, *data)
            and scope == cs.reader._scope(root, *args)
            and original == cs.ft97._sealed(folder, WT102)
            and all(
                cs.ft97._sealed(cs.reader.destination(root, SUITE, o, a), pin)[0]
                == stamp
                for ((o, a), pin), stamp in zip(pins.items(), stamps, strict=True)
            ),
            "cr187_drift",
        )

    return (
        data[:3],
        tapes,
        receipts,
        dict(
            comparison=WT102, inputs=row["inputs"], receipts=row["receipts"], **columns
        ),
        confirm,
    )


def _replay(root, binary):
    identity = _source(root, binary)
    data, tapes, receipts, primary, confirm = _primary(root, binary)
    readings, alternate, review = _review(root, binary, identity, *data)
    panel = score.report(*data, tapes, receipts, readings, alternate)
    require(
        type(panel) is dict
        and panel.get("schema") == "nexa-synthetic-cr187-v1"
        and panel.get("suite") == SUITE
        and type(panel.get("slots")) is int
        and panel["slots"] == primary["slots"]
        and type(panel.get("groups")) is dict
        and {
            "request",
            "control",
            "f02",
            "off_literal",
            "split/evaluation/request",
            "split/evaluation/control",
            "control/other_name",
            "missed/request",
            "missed/control",
            "missed/control/other_name",
        }
        <= panel["groups"].keys()
        and all(panel.get(k) is v for k, v in FLAGS.items()),
        "cr187_panel",
    )
    confirm()
    alt._recheck(root, identity[1][0], identity[2])
    require(
        identity == _source(root, binary)
        and review["readings"] == sha(encode(readings))
        and review["proposals"] == sha(encode(alternate)),
        "cr187_changed",
    )
    return encode(
        dict(
            schema="nexa-synthetic-cr187-comparison-v1",
            suite=SUITE,
            **FLAGS,
            results_are_proposals=True,
            plan=PLAN,
            source=identity[0][1],
            baseline=cs.BASELINES[SUITE],
            exported=cs.EXPORTED,
            primary=primary,
            review=review,
            panel=panel,
        )
    )


def run(root: Path, binary: Path, verify=None):
    cs.store.private(root, folder=True)
    folder = root / OUTPUT
    if verify is None:
        require(not os.path.lexists(folder), "cr187_exists")
    else:
        existing = cs.ft97._sealed(folder, cs.reader.bank._pin(verify))
    raw = _replay(root, binary)
    require(len(raw) < cs.store.LIMIT, "cr187_limit")
    pin = sha(raw)
    if verify is None:
        cs.store.store_new(root, folder, {cs.ft97.SUMMARY: raw})
    else:
        require(
            verify == pin and existing == cs.ft97._sealed(folder, pin), "cr187_verify"
        )
    require(cs.ft97._sealed(folder, pin)[1] == raw, "cr187_saved")
    return pin


def main(argv=None):
    mask = os.umask(0o077)
    level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        p = cs.exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("binary", type=Path)
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("cr187_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)
        logging.disable(level)


if __name__ == "__main__":
    raise SystemExit(main())
