"""FT78-I. Recover complete synthetic COMMAND reads from the pinned FT69 run.

Keep both actual schedules for verification and both sets of scores for
replay. Only the returned lookup order is canonical. No model, verifier
binary, new transcription or change to the original delivery is needed.
"""

import os
from pathlib import Path

import delivery_phase as phase
import delivery_phase_run as ft69
import delivery_signal_runs as source
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_run as journey
import profile_stage as stage

TURBO = "ebb2fc8f587cc574996f75a72881d62869ca859b79c8d41614a14c907665cb5e"
PRODUCER = "a41059f2d5bfbacd03985f7eedddad0ca4d0ad93"
# sha(encode(code)) for the 17 files in delivery_phase_run._metadata at PRODUCER.
CODE = "573a4ce06905c86ba126530309aca15a092e71fdafcf6bcbb0cac6110f1e6509"


def _identity(files, jobs):
    raw = files[ft69.INDEX]
    index = source._load_pass(raw)
    origin, binary, service = (index[k] for k in ("source", "binary", "identity"))
    identity.source(origin)
    identity.binary(binary, ft69.TEST)
    identity.asr(service, origin)
    require(
        origin["git"] == binary["git"] == PRODUCER
        and sha(encode(index["code"])) == CODE
        and sha(encode(service)) == source.ENGINE,
        "ft78i_identity",
    )
    # Bind the historical identities to today's reconstructed FT69 inputs.
    # _stored already authenticates every output against the external pin.
    plan = dict(
        schema="ft69-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        pilot=False,
        source=origin,
        code=index["code"],
        binary=binary,
        assets=ft69.acquisition.ASSETS,
        identity=service,
        geometry=dict(preprocessor=ft69.PREPROCESSOR, extractor=ft69.EXTRACTOR),
        inputs=ft69.NATIVE,
        paired=ft69.PADDED,
        phases=ft69.PHASE,
        n=ft69.N,
        views=list(phase.NAMES),
        orders=list(ft69.ORDERS),
        schedule=sha(encode([(k, v) for k, v, _ in jobs])),
        stage="turbo",
        outputs=index["outputs"],
    )
    require(raw == encode(plan), "ft78i_plan")
    return service


def _passes(files, keys, jobs):
    service = _identity(files, jobs)
    passes, metrics = {}, {}
    for i, order in enumerate(ft69.ORDERS):
        sequence = jobs[::-1] if i else jobs
        record = source._load_pass(files[ft69.GPU[i]])
        readings, metrics[order] = phase.verify(sequence, record, service)
        require(
            readings.keys() == set(keys)
            and all(group.keys() == set(phase.NAMES) for group in readings.values()),
            "ft78i_grid",
        )
        passes[order] = {k: {v: readings[k][v] for v in phase.NAMES} for k in keys}
    require(encode(metrics) == files[ft69.GPU[-1]], "ft78i_metrics")
    return passes


def load(root: Path):
    """Return FT69 cases, ledger, baseline, items and two ordered Turbo grids.

    Each grid contains exactly the 312 original deliveries and four Turbo
    views. The returned reads include text and all three protobuf f32 scores.
    """
    with journey._evidence():
        require(isinstance(root, Path) and root.is_absolute(), "ft78i_root")
        node = stage.private(root, folder=True)
        folder = ft69._folder(root, "turbo")
        files = source._stored(folder, TURBO, False, names=ft69.GPU)
        data = phase.load(root)
        keys, jobs, _, _ = ft69._layout(data)
        items = data[3]
        require(
            len(data[0]) == 1204
            and len(keys) == 312
            and all(
                type(items[k]["reads"]) is list and len(items[k]["reads"]) == 1
                for k in keys
            ),
            "ft78i_deliveries",
        )
        passes = _passes(files, keys, jobs)
        require(
            source._stored(folder, TURBO, False, names=ft69.GPU) == files
            and os.path.samestat(node, stage.private(root, folder=True)),
            "ft78i_drift",
        )
        return *data[:4], passes
