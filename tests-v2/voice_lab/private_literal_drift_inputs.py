"""WN10-E. Bind original geometry and truth without reopening synthetic WAVs."""

from dataclasses import dataclass
from pathlib import Path

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import private_literal_rpc_inputs as uds
import private_literal_run as direct
import profile_stage as store
import wake_literal_run as wn9

data = direct.data
fj = wn9.journey.fj
judge = direct.judge
W8 = "8d9e33363f7b08d8ada9f5cd32ddbf3b71b57088fcc17bf400ef28bee7f0d2a4"
W9 = (
    "0c2eea2dd189cc92645adc38bc89c2a401a4bdda70c4159ca0b75934e3745c43",
    "826199c60217e108a0647452a9f6f38c3041a377e62abedaa030b5eac68d6071",
)
BANKS = ("ba15", "wn4v", "fj1")


def _sealed(path, pin):
    raw = store.locked(path, pin)
    obj = store.record(raw, "drift_record")
    require(
        raw == encode(obj)
        and obj["synthetic_only"] is True
        and obj["production_authorized"] is False,
        "drift_canonical",
    )
    return obj


def _history(root):
    """WN8 is a witness for geometry only. Its field named wn6 is a different model."""
    witness = _sealed(root / "wn8-transfer1.json", W8)
    records = [
        {k: row[k] for k in ("id", "trace", "pcm_sha256")}
        for row in witness["science"]["journey_rows"]
    ]
    require(
        witness["replica"] == 1
        and witness["matrix"] == wn9.journey.MATRIX
        and witness["transfer_agenda"] == data.prior.AGENDA
        and wn9.journey._inventory(records) == witness["inventory"] == wn9.inputs.FJ,
        "drift_geometry",
    )
    # Authenticate the source manifests against FJ1, without decoding any WAV.
    files = fj.files._Files()
    manifest = []
    for split in fj.SPLITS:
        raw = files.read(root / split / "manifest.jsonl", fj.BANKS[split])
        manifest.extend(fj.files._rows(raw))
    files.verify()
    cases, matrix = fj._matrix(manifest)
    wn9.journey.score._population(cases)
    require(
        matrix["matrix_sha256"] == wn9.journey.MATRIX
        and len(records) == len(cases) == wn9.journey.TOTAL,
        "drift_matrix",
    )
    result = []
    for c, r in zip(cases.values(), records, strict=True):
        trace = r["trace"]
        require(
            c["id"] == r["id"] and uds.ledger._trace(trace) * 1280 == c["samples"],
            "drift_fj_position",
        )
        result.append(
            {
                k: c[k]
                for k in (
                    "goal",
                    "cohort",
                    "control",
                    "expected",
                    "split",
                    "profile",
                    "onset",
                    "end",
                )
            }
            | dict(trace=trace)
        )
    return result


def history(root):
    provenance = wn9.source(root)
    before = wn9.prior._baseline(root, 1, wn9.prior.source()["old"])
    receipts = []
    observations = []
    for i, (name, seal) in enumerate(zip(wn9.OUTPUTS, W9, strict=True), 1):
        receipt = _sealed(root / name, seal)
        wn9._receipt(receipt, i)
        require(
            receipt["schema"] == "nexa-synthetic-wn9-literal-v1"
            and encode(receipt["source"]) == encode(provenance)
            and receipt["transfer"] == list(data.PINS)
            and receipt["semantic_sha256"] == data.SIGNATURE
            and receipt["agenda"] == data.prior.AGENDA
            and receipt["validated_against"] == [wn9.PAIRS, wn9.JOURNEY],
            "drift_wn9",
        )
        pairs, journey = wn9._references(root, i)
        rows = pairs["observations"]
        require(
            encode(wn9.prior.pairs.compare(before["observations"], rows))
            == encode(pairs["pairs"])
            and journey["matrix"] == wn9.journey.MATRIX
            and journey["ready"] == 1099,
            "drift_banks",
        )
        observations.append(rows)
        receipts.append(receipt)
    wn9._compare(receipts)
    require(encode(observations[0]) == encode(observations[1]), "drift_order")
    return {**observations[0], "fj1": _history(root)}, receipts[0]["metrics"]["rules"]


@dataclass(frozen=True, repr=False)
class Conflict:
    index: int
    slot: tuple
    prob: object
    before: tuple
    after: tuple


def _pass(root, seal, i, identity, ml):
    """Rebuild the fixed producer's entire receipt, not the 28-case UDS subset."""
    path = root / direct.FILES[i - 1]
    raw = store.locked(path, uds.pin(seal))
    saved = store.record(raw, "drift_receipt")
    require(encode(saved["identity"]) == encode(identity), "drift_identity")
    slots, values = data.verified(root, identity["pin"], i)
    old = [
        direct._original(ml, slot, prob)
        for slot, prob in zip(slots, values, strict=True)
    ]
    report = direct._report(identity, slots, old, saved["rows"], i, saved["rss_kib"])
    require(raw == encode(report) == store.locked(path, seal), "drift_rebuild")
    changes = [
        Conflict(k, slots[k], values[k], tuple(old[k]), tuple(row[1]))
        for k, row in enumerate(report["rows"])
        if old[k] != row[1]
    ]
    # Keep all old masses for an independent recount of the sealed WN9 tables.
    masses = [ml._masses(x) for x in values] if i == 1 else None
    return report, masses, changes


def evidence(root, pin, reviews, ml, runtime):
    original = direct._source()
    require(sha(encode(original)) == uds.ORIGINAL and len(reviews) == 2, "drift_source")
    identity = dict(
        checkout=uds.PRODUCER,
        source=original,
        resources=runtime,
        pin=uds.pin(pin),
        prior=data.SIGNATURE,
    )
    a, masses, left = _pass(root, reviews[0], 1, identity, ml)
    b, _, right = _pass(root, reviews[1], 2, identity, ml)
    key = direct._check_pair([a, b])
    require(
        len(left) == len(right)
        and all(
            (x.index, x.slot[:3], x.before, x.after)
            == (y.index, y.slot[:3], y.before, y.after)
            and x.slot[3].tobytes() == y.slot[3].tobytes()
            and x.prob.tobytes() == y.prob.tobytes()
            for x, y in zip(left, right, strict=True)
        ),
        "drift_conflicts",
    )
    return key, a, masses, left


def source(root, inputs, reviews):
    require(sha(encode(direct._source())) == uds.ORIGINAL, "drift_prior")
    scripts = [
        Path(__file__),
        exp.LAB / "private_literal_drift.py",
        exp.LAB / "private_literal_drift_score.py",
        exp.LAB / "PRIVATE_LITERAL_DRIFT.md",
        Path(uds.__file__),
        Path(wn9.__file__),
    ]
    files = {
        data.FOLDER: root / data.FOLDER / data.INDEX,
        **{name: root / name for name in direct.FILES},
    }
    for path, digest in zip(files.values(), [inputs, *reviews], strict=True):
        store.locked(path, uds.pin(digest))
    data.prior.front.paths(root)
    return dict(
        scripts={p.name: exp.digest(p) for p in scripts},
        producer=uds.PRODUCER,
        producer_sha256=uds.ORIGINAL,
        inputs=inputs,
        reviews=reviews,
        wn8_geometry=W8,
        wn9=W9,
        wn9_matrices=data.PINS,
        wn9_signature=data.SIGNATURE,
        wn9_agenda=data.prior.AGENDA,
        wn9_sources=sha(encode(wn9.source(root))),
        wn5=wn9.prior.REFERENCES,
        wn6=wn9.PAIRS,
        wn7=wn9.JOURNEY,
        fj1=wn9.journey.MATRIX,
        manifests=fj.BANKS,
    )
