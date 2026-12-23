"""KS844. Bind two pinned KS840 transfers to the same temporal fit.

The caller supplies the authenticated source, WN3 corpus and KS824 reference.
The caller still checks the label digests against WN3, the individual clocks,
traces and resources, and the decision criteria. A failed transfer is readable.
"""

from pathlib import Path

from experiment import Invalid, require
from hybrid_run import encode, sha
import ssl_transfer as transfer

_SCHEMA = "nexa-synthetic-ks840-v1"
_FIT_KEYS = transfer._FIT_KEYS | {"labels", "steps"}


def _header(data, keys):
    require(
        type(data) is dict
        and data.keys() == keys
        and data["schema"] == _SCHEMA
        and all(data[k] is v for k, v in transfer._FLAGS.items()),
        "ks844_header",
    )


def _fit(data, source, corpus, reference):
    labels = data["labels"]
    require(
        type(labels) is dict
        and labels.keys() == {"classes", "parts"}
        and all(map(transfer._hash, labels.values()))
        and transfer._hash(data["steps"]),
        "ks844_targets",
    )
    require(
        type(source) is dict
        and source.get("arm") == "mh"
        and type(source.get("reference")) is dict
        and type(reference) is dict
        and reference.get("schema") == transfer.acq.SCHEMA
        and sha(encode(reference)) == source["reference"].get("fit")
        and all(
            data[k] == reference.get(k) for k in ("tones", "feature_order", "exposures")
        ),
        "ks844_reference",
    )
    # Only the shared KS819 fit contract is reused. This view is never
    # serialized, returned or used to compute either receipt's digest.
    common = {k: data[k] for k in transfer._FIT_KEYS}
    common["schema"] = transfer.acq.SCHEMA
    transfer._fit(common, source, corpus)


def read(root, campaign, pins, source, corpus, reference):
    """Return the original KS840 fit and runs in forward, inverse order."""
    require(isinstance(root, Path) and root.is_absolute(), "ks844_root")
    paths = transfer._paths(root, campaign, pins)
    try:
        docs = {
            path.name: transfer.banks.grid.sc2.artifact(path, pin)
            for path, pin in paths.items()
        }
    except (OSError, ValueError, RecursionError):
        raise Invalid("ks844_file") from None

    runs = {}
    receipt = None
    for reverse, direction in enumerate(transfer._DIRECTIONS):
        fit = docs[f"{campaign}-{direction}.fit"]
        run = docs[f"{campaign}-{direction}.json"]
        _header(fit, _FIT_KEYS)
        _header(run, transfer._RUN_KEYS)
        require(
            run["arm"] == "mh"
            and run["reverse"] is bool(reverse)
            and run["fit"] == pins[direction]["fit"] == sha(encode(fit))
            and all(type(run[k]) is dict for k in ("order", "trace", "resources")),
            "ks844_identity",
        )
        if reverse:
            require(
                encode(fit) == encode(receipt)
                and encode(run["trace"]) == encode(runs["forward"]["trace"]),
                "ks844_repeat",
            )
        receipt = fit
        runs[direction] = run
    _fit(receipt, source, corpus, reference)
    return receipt, runs
