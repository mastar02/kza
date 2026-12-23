"""HP1037. Freeze a small derived table from the historical FT64 reader.

Run freeze(root, binary) in the exact checkout below, with that directory's
tests-v2/voice_lab and workers/nexa-ml/src ahead of this module on PYTHONPATH.
The original loader verifies every delivery, including absent positions. Only
synthetic rows that went through both readers enter the repeated experiment.
No waveform or model runs are needed to reopen the two original receipts.
"""

from pathlib import Path

import delivery_signal_trials as historical
import delivery_signals as signals
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_inputs import git

SOURCE = "deb475303bbc72fe463e1d1bc96848a59382cc69"
BINARY = "19e71cc16ccd22c7199dcb8cdc06103d5eaebe092523afb4e1c2cc5a3e6fc3a4"
READINGS = "f6e8df8a2f9479226b7c6c74c1822f01b251ea2ac3f2eb10bc0ff1d2ad5f4134"
EFFECTS = "aa751265cb2b9e42e03b0a7405c1c35dd8ed34f2d86f09f79e5e48ceb1e42d77"
PROTOCOL = "0c17ac5b85e099973495f2d37f7483da4763cc992c7ddc2e2e4f151596671437"
INVENTORY = [
    "73a2a8797d5b421778ea217c7e4cd606759319b876131472306792678ffe0541",
    "aacdc33a40c3e2ed0c5a21f0b4c7b221f4a014dc28cbb32a740b5f2b2e40580e",
    "a359918efb0b37fa885c0d378328831ee436ccaef657e30f7ef4c40b275bdda4",
    "788942b1d323a51682b714ae53a3ff8ad605641ce12bf3d3ca86ff4b925db635",
]
ORDERS = ("forward", "reverse")
VIEWS = ("native", "review_peak", "review_hp100")
PASSES = "ced3e1e26f8ec34d9df8567ce8a34bb8bbcb890fc69bf5d5f74f6b75692a39c9"


def _check(root, binary):
    plan = Path(__file__).with_name("PAIRED_VERIFIER.md")
    require(
        sha(plan.read_bytes()) == PROTOCOL
        and git(exp.ROOT, "rev-parse", "HEAD") == SOURCE
        and not git(exp.ROOT, "status", "--porcelain", "--untracked-files=all")
        and exp.digest(binary) == BINARY,
        "hp1037_origin",
    )
    for module in historical, signals, historical.signals:
        file = Path(module.__file__)
        require(
            file.resolve(strict=True) == file == exp.LAB / (module.__name__ + ".py"),
            "hp1037_module",
        )
    historical.stage.private(root, folder=True)


def _row(i, case, entry, baseline, item, views, passes):
    key = case["id"]
    require(
        item["kind"] == entry["kind"] == 5
        and len(item["reads"]) == 1
        and item["samples"] == entry["end"] - entry["begin"]
        and 0 < item["samples"] <= 112000
        and item["samples"] % 1280 == 0
        and item["command_tail"] in ("quiet", "unknown")
        and bool(item["shadow"].strip()),
        "hp1037_clip",
    )
    fingerprints = {name: sha(views[name]) for name in VIEWS}
    require(fingerprints["native"] == entry["key"], "hp1037_native")
    primary = {order: {v: passes[order][key][v] for v in VIEWS} for order in ORDERS}
    return dict(
        position=i,
        case=case,
        entry=entry,
        baseline=baseline,
        item=item,
        fingerprints=fingerprints,
        primary=primary,
    )


def _freeze(grid, bank):
    cases, ledger, baseline, items, passes = grid
    originals = signals._seals(cases, ledger, baseline, items)
    require(
        list(originals) == INVENTORY
        and sha(encode(passes)) == PASSES
        and signals._seals(*bank[:4]) == originals,
        "hp1037_inputs",
    )
    selected = historical.signals.words._validate(
        cases, ledger, baseline, items, passes
    )
    require(
        len(cases) == 1204
        and len(selected) == 312
        and list(bank[4]) == selected == historical.echo.selected(cases, items, False),
        "hp1037_coverage",
    )
    rows = [
        _row(i, c, ledger[k], baseline[k], items[k], bank[4][k], passes)
        for i, (k, c) in enumerate(cases.items())
        if items[k] is not None and items[k]["kind"] == 5
    ]
    require(
        len(rows) == 65
        and sum(r["case"]["request"] for r in rows) == 35
        and sum(r["item"]["command_tail"] == "quiet" for r in rows) == 12,
        "hp1037_census",
    )
    return encode(
        dict(
            schema="nexa-synthetic-paired-verifier-v1",
            source=SOURCE,
            protocol=PROTOCOL,
            readings=READINGS,
            effects=EFFECTS,
            passes=PASSES,
            inventory=originals,
            rows=rows,
        )
    )


def freeze(root: Path, binary: Path) -> bytes:
    _check(root, binary)
    require(
        historical.run(root, binary, BINARY, READINGS, verify=EFFECTS) == EFFECTS,
        "hp1037_historical",
    )
    raw = _freeze(historical.signals.load(root, READINGS), signals.load(root))
    _check(root, binary)
    return raw
