"""FT58-R. Verify FT57-BR receipts without opening a model or running VAD.

Return both observations of each synthetic clip, including empty, truncated
and divergent reads. The directions are repeats, not independent samples.
"""

from pathlib import Path

from experiment import Invalid, require
from hybrid_run import encode, sha
import transfer_pass as producer
from voice_design_capture import BAD


NAMES = ("rnnte", "ctces", "turbo", "q17", "nano", "cohere")
READER = "1b763952d8707890b43be18545ce280b5b6e357f"
# SHA-256 of encode(transfer_pass._source()) in the clean acquisition checkout.
SOURCE = "52cb4f4082ce50c5783301c4acd18238849cf37af97ff2c30f355d9270d843be"


def _load(root, selected):
    producer.stage.private(root, folder=True)
    current = producer._source()
    checkout = sha(encode(current))
    # Only the enclosing checkout moves. Recompute every file digest and
    # keep the inventory producer's own Git identity distinct from READER.
    source = dict(current, reader=dict(current["reader"], git=READER))
    require(sha(encode(source)) == SOURCE, "ft58r_source")

    receipts, readings = [], {}
    inputs = producer._rebuild(root, source)
    for name, pin in selected:
        folder = root / ("ft57br-" + name)
        engine, run = producer._stored(folder, pin, source, name)
        require(sha(encode(engine)) == producer.CONTEXT[name], "ft58r_engine")
        files = producer._outputs(source, name, engine, inputs, run)
        receipts.append((folder, pin, files))
        # _outputs authenticates both schedules against the PCM ledger.
        # Undo only the reverse iteration, preserving its own read objects.
        forward, reverse = run["passes"]
        readings[name] = (
            {row["key"]: row["read"] for row in forward},
            {row["key"]: row["read"] for row in reversed(reverse)},
        )

    cases, views = inputs[0], inputs[2]
    del inputs  # release the waveform bank before the second reconstruction
    producer._rebuild(root, source)
    for folder, pin, files in receipts:
        producer.vd._verify(folder, pin, files)
    require(sha(encode(producer._source())) == checkout, "ft58r_drift")
    return cases, views, readings


def load(root: Path, pins: dict[str, str]) -> tuple[dict, dict, dict]:
    """Return canonical cases, views and readings[name][0=forward, 1=reverse]."""
    require(
        isinstance(root, Path) and type(pins) is dict and 1 <= len(pins) <= len(NAMES),
        "ft58r_selection",
    )
    selected = tuple(pins.items())
    require(
        all(
            type(name) is str
            and name in NAMES
            and name in producer.CONTEXT
            and name in producer.vd.MODELS
            and type(pin) is str
            and producer.vd.PINS.fullmatch(pin)
            for name, pin in selected
        )
        and len({pin for _, pin in selected}) == len(selected),
        "ft58r_pins",
    )
    try:
        return _load(root, selected)
    except BAD:
        raise Invalid("ft58r_inputs") from None
