"""VN99. Score sealed VD86 first cuts with frozen WLA readers and the FT58-I2 double.

This entry point only verifies existing reads. The supplied binary must
be the exact inert router from WLA6. It cannot act on a device.
"""

import os
from pathlib import Path
import sys

import experiment as exp
from experiment import Invalid, require
import fresh_decoder as reader
import fresh_encoder as enc
import fresh_intervals as intervals
import fresh_proposals as typed
import fresh_words as words
from hybrid_run import encode, sha
import onset_evidence as onset
import profile_stage as store
import transfer_project as project
import whisper_edges_decode as decoder
import whisper_edges_router as router

OUT = "vn99-comparison1"
BINARY = "3b99d4103dbee052b422844355e62e64ef1ede4eadc813b353c50ce9081f85ed"


def _digest(data):
    return sha(encode(data))


def _validate(words_table, routes, metrics):
    for k in (
        "slots",
        "signals",
        "cohorts",
        "failed",
        "repeats_match",
        "between_orders",
    ):
        require(encode(words_table[k]) == encode(routes[k]), "vn99_scope")
    for result in (words_table, routes):
        require(
            all(result[k] is v for k, v in project.POLICY.items())
            and result["repeats_are_independent"] is False,
            "vn99_claim",
        )
    sizes = words_table["cohorts"]
    require(
        words_table["slots"] == 1536
        and sizes["request"] == sizes["control"] == 768
        and words_table["signals"] == metrics["signals"]
        and metrics["rows"] == 6 * metrics["signals"],
        "vn99_volumes",
    )
    for arm in decoder.ARMS:
        drift = words_table["between_orders"][arm]
        require(
            all(
                drift[k] == metrics["between_orders"][arm][k] for k in ("text", "ended")
            ),
            "vn99_drift",
        )
        for order in decoder.ORDERS:
            for view in intervals.VIEWS:
                left = words_table[order]["by_view"][view][arm]
                right = routes[order]["by_view"][view][arm]
                require(left.keys() == right.keys() == sizes.keys(), "vn99_cohorts")
                for group, n in sizes.items():
                    w, r = left[group], right[group]
                    x, y = w["all"], r["all"]
                    require(
                        x["n"] == y["n"] == n
                        and y["missing"]
                        == x["failed"] + x["unpublished"]
                        == n - w["present"]
                        and x["truncated"] == y["truncated"]
                        and w["delivered"]["n"] == y["read"] + y["empty"]
                        and x["empty"] == y["empty"]
                        and w["present"] == r["full"]["n"] + r["partial"]["n"],
                        "vn99_count",
                    )


def _materials(root, binary, baseline, encoder, ledger):
    keys, passes, evidence = reader.verified(root, baseline, encoder, ledger)
    require(
        _digest(evidence) == ledger
        and evidence["source"] == project._source()
        and evidence["baseline"] == baseline
        and evidence["encoder"] == encoder
        and evidence["metrics"]["ledger"] == evidence["ledger"],
        "vn99_ledger",
    )
    sample = intervals.scope(root, baseline)
    pcm, layout, overlap = intervals.inputs(root, sample)
    require(
        keys == enc._catalog(pcm, layout, overlap)
        and _digest(keys) == evidence["order"]
        and _digest(layout) == evidence["layout"]
        and _digest(overlap) == evidence["overlap"],
        "vn99_binding",
    )
    del pcm
    before = _digest((keys, passes, layout, overlap))
    responses = router.inspect(root, binary, BINARY, keys, passes)
    digest = _digest(responses)
    lexical = words.report(sample[0], layout, overlap, keys, passes)
    routes = typed.report(sample[0], layout, overlap, keys, passes, responses)
    _validate(lexical, routes, evidence["metrics"])
    require(
        before == _digest((keys, passes, layout, overlap))
        and digest == _digest(responses)
        and _digest(evidence) == ledger
        and sample.binding == intervals._binding(sample)
        and sample.anchor == intervals._anchor(root, baseline)
        and evidence["source"] == project._source(),
        "vn99_changed",
    )
    return dict(
        schema="nexa-synthetic-vn99-comparison-v1",
        **project.POLICY,
        repeats_are_independent=False,
        room_labels=False,
        results_are_proposals=True,
        baseline=baseline,
        encoder=encoder,
        ledger=ledger,
        binary=BINARY,
        source=evidence["source"],
        inputs=before,
        outcomes=digest,
        distinct_texts=len(responses),
        decoder=evidence["metrics"],
        overlap=evidence["overlap"],
        layout=evidence["layout"],
        lexical=lexical,
        proposals=routes,
    )


def run(root: Path, binary: Path, baseline, encoder, ledger, verify=None):
    """Reproduce the full report from its three parents, including every projection."""
    try:
        require(all(enc._pin(v) for v in (baseline, encoder, ledger)), "vn99_pin")
        store.private(root, folder=True)
        folder = root / OUT
        if verify is not None:
            previous = onset._sealed(folder, onset.bank._pin(verify))
        else:
            require(not os.path.lexists(folder), "vn99_exists")
        raw = encode(_materials(root, binary, baseline, encoder, ledger))
        require(len(raw) < store.LIMIT, "vn99_size")
        seal = sha(raw)
        if verify is None:
            store.store_new(root, folder, {onset.SUMMARY: raw})
        else:
            require(
                verify == seal and previous == onset._sealed(folder, verify),
                "vn99_recheck",
            )
        require(onset._sealed(folder, seal)[1] == raw, "vn99_saved")
        return seal
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, OSError):
        raise Invalid("vn99_invalid") from None


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("binary", type=Path)
        p.add_argument("baseline")
        p.add_argument("encoder")
        p.add_argument("ledger")
        p.add_argument("--verify", action="append")
        a = p.parse_args(argv)
        [check] = a.verify or [None]
        print(run(a.root, a.binary, a.baseline, a.encoder, a.ledger, check))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("vn99_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
