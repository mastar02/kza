"""WLA7-I. Reopen WLA6 synthetic tokens without inference or routing.

Return both traversals in catalog order. A truncated (text, False) remains
in the inventory and must never supply a vote.
"""

from pathlib import Path

import experiment as exp
from experiment import Invalid, require
import hybrid_run
from hybrid_run import encode, sha
import profile_stage as stage
from voice_design_capture import BAD
import whisper_edges_cache as enc
import whisper_edges_decode as decoder
import whisper_edges_run as read
import whisper_edges_score as score

PRODUCER = "9a82d71c3f70af0d299e52e0be464ba04785b129"
SOURCE = "f87217bc6ad9af6a247b9624e9b817953d47a248d7b8e7aa82fdfe3818a22486"
READ = "7d4f8e2c4b9c12ed037c23644de2cae421e353f19e876ee47cf339d99134b591"
LEDGER = "c5ef461bd71bee6522a4e5abb281e0ce43ce51185d0491944a456afc8c8c6b09"
ENCODER = "f4b06add379ef31fdddfe7b088428f92d0f90e3818b11ab40ab18d1757ce8178"
SCORE = "29a726d8d28b33054b9479359c53bee31aaca55441e892db92b777b21d22db29"
EVALUATOR = "36bbdc8eef45bbec2b74a57896791d3a32e2522644773f277dfbdf33455f3653"


def _source(source):
    # Bind the full historical inventory. Only compare the replay dependencies
    # to today's files. The score evaluator had its own later, sealed revision.
    require(
        score._digest(source) == SOURCE
        and source["reader"]["reader"]["git"] == PRODUCER
        and exp.digest(exp.LAB / "WHISPER_EDGES.md") == enc.PLAN,
        "wla7_source",
    )
    for module in (
        exp,
        hybrid_run,
        stage,
        enc,
        enc.cache,
        enc.gpu,
        enc.project,
        enc.inputs,
        enc.inputs.native,
        enc.inputs.transfer,
        enc.inputs.design,
        read,
        read.prior,
        read.greedy,
        decoder,
        decoder.model,
        decoder.greedy,
        decoder.prior,
        score,
        score.words,
        score.route,
        score.route.router,
    ):
        name = module.__name__ + ".py"
        path = Path(module.__file__).resolve(strict=True)
        pin = EVALUATOR if module is score else source["files"][name]
        require(path == exp.LAB / name and exp.digest(path) == pin, "wla7_module")


def _snapshot(root):
    # Extend the encoder's in-flight stamp check across token decoding, without
    # hashing 13 GiB twice. The directory stamp also catches added files.
    folder = root / enc.ASSETS
    stage.private(folder, folder=True)
    paths = {i: folder / enc.cache._key(i) for i in range(enc.N)}
    return exp.stamps(dict(paths, folder=folder, index=folder / enc.cache.HEADER))


def _encoder(root, source, overlap):
    # Rebuild the historical package declaration from the pinned recipe. The
    # tokenizer process does not need the GPU environment of the encoder.
    expected = dict(
        schema="wla6-encoder-v1",
        **enc.project.POLICY,
        plan=enc.PLAN,
        order=enc.ORDER,
        layout=enc.LAYOUT,
        overlap=overlap,
        unique=enc.N,
        size=enc.cache.SIZE,
        shape=enc.cache.SHAPE,
        dtype="<f2",
        weights=enc.gpu.si.TURBO,
        packages=dict(versions=enc.gpu.VERSIONS, vad_sha256=enc.gpu.VAD),
        source=source,
    )
    enc._inspect(root / enc.ASSETS, ENCODER, expected, full=True)


def _open(root):
    raw, doc, tape = read.prior._open(root, read.TRIAL, READ, ledger=True)
    header = score._verify(root, SCORE)
    _source(doc["source"])
    load = read.prior._times(doc["load"])
    cost = read.prior._times(doc["resources"])
    expected = dict(
        schema="wla6-reads-v1",
        **enc.project.POLICY,
        source=doc["source"],
        plan=enc.PLAN,
        order=enc.ORDER,
        layout=enc.LAYOUT,
        overlap=enc.OVERLAP,
        encoder=ENCODER,
        training=doc["training"],
        recipe=decoder.RECIPE,
        config=read.prior.model.CONFIG,
        batch=1,
        load=load,
        resources=cost,
        metrics=doc["metrics"],
        ledger=LEDGER,
    )
    require(
        sha(raw) == READ
        and encode(expected) == raw
        and sha(tape) == LEDGER == doc["metrics"]["ledger"]
        and score._digest(doc["training"]) == read.RECEIPTS
        and load["peak_rss_kib"] <= cost["peak_rss_kib"]
        and score._digest(header) == SCORE
        and header["reads"] == READ
        and header["encoder"] == ENCODER
        and header["evaluator"] == EVALUATOR
        and encode(header["decoder"]) == encode(doc["metrics"]),
        "wla7_receipts",
    )
    return doc, tape, header


def _audit(header, source, metrics, materials):
    cases, layout, overlap, keys, passes = materials
    score.words._validate(passes, len(keys))
    require(
        tuple(passes) == ("forward", "reverse")
        and all(tuple(a) == ("base", "wla1", "wla2") for a in passes.values())
        and metrics["blocked_by"] == ["token_limit"]
        and not any(any(d.values()) for d in metrics["between_orders"].values()),
        "wla7_passes",
    )
    # The original score hashed a different tuple order from the return API.
    expected = dict(
        schema="wla6-comparison-v1",
        **enc.project.POLICY,
        repeats_are_independent=False,
        plan=enc.PLAN,
        source=source,
        evaluator=EVALUATOR,
        overlap=enc.OVERLAP,
        encoder=ENCODER,
        reads=READ,
        binary=score.BINARY,
        references=score.SCRIPTS,
        inputs=score._digest((keys, passes, cases, layout, overlap)),
        outcomes=header["outcomes"],
        distinct_texts=len(score.route._texts(keys, passes)),
        decoder=metrics,
        files=header["files"],
    )
    require(
        score._pin(header["outcomes"]) and encode(expected) == encode(header),
        "wla7_materials",
    )


def load(root: Path):
    """Return (cases, layout, overlap, keys, passes) for the sealed WLA6 run."""
    try:
        doc, tape, header = _open(root)
        pcm, layout, overlap = enc.inputs.load(root)
        keys = enc._catalog(pcm, layout, overlap)
        del pcm
        cases = score.words.cases(root)
        require(score._digest(cases) == score.SCRIPTS, "wla7_references")
        score.words.check_order(root, cases)
        require(score.words._catalog(cases, layout, overlap)[1] == keys, "wla7_order")
        before = _snapshot(root)
        _encoder(root, doc["source"], overlap)
        passes, metrics = decoder.decode(tape, keys, *read.greedy._lexicon(root))
        materials = cases, layout, overlap, keys, passes
        _audit(header, doc["source"], metrics, materials)
        require(
            _open(root) == (doc, tape, header) and _snapshot(root) == before,
            "wla7_changed",
        )
        return materials
    except (OSError, *BAD):
        raise Invalid("wla7_inputs") from None
