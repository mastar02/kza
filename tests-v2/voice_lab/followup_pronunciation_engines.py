"""Use OF6's fixed Turbo pair and OF6-C's CPU readers without model selection."""

import gc
import time

import followup_audio as of
import followup_aux as aux
from experiment import require
from followup_pronunciation_score import ORDERS
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

ENGINES = ("turbo", *aux.ENGINES)
READERS = (*aux.score.VIEWS, *aux.ENGINES)


def identity(root, engine):
    require(engine in ENGINES, "of8r_engine")
    if engine == "turbo":
        require(of.ep.br.PAD == 320, "of8r_padding")
        return of.ep.context("tune", {}), of.ep.br.si.weights(root)
    adapter = aux._engine(root, engine)
    model, stamps = aux.sm.models.verify(root / "assets/asr37", engine)
    require(model == adapter["model"], "of8r_model")
    return adapter, stamps


def _batch(descriptors, order):
    # EA13 accepts an arbitrary time-bounded interval. Do not pass a
    # fabricated wake event, acoustic score or the reference to the model.
    cases, events = {}, []
    sequence = descriptors if order == "forward" else reversed(descriptors)
    for d in sequence:
        case = {k: d[k] for k in ("id", "sha256", "samples")}
        cases[d["id"]] = case
        clip = {k: d[k] for k in ("start", "end", "interval", "pcm")}
        events.append(dict(id=d["id"], sha256=d["sha256"], clips=[clip]))
    return cases, {order: events}


def generate(root, bank, engine, adapter, payloads, descriptors):
    if engine != "turbo":
        return aux._generate(root, adapter, payloads, descriptors)
    columns, resources = {}, {}
    for order in ORDERS:
        if order == "reverse":
            # Finish releasing the previous instance before repeating the
            # ordinary GPU load/budget preflight. No changes to its limits.
            gc.collect()
            time.sleep(2)
        column, stats = of.ks._decode(root, bank, *_batch(descriptors, order))
        columns[order] = column[order]
        resources[order] = stats
    return columns, resources


def _turbo(bank, descriptors, order, data, stats):
    cases, events = _batch(descriptors, order)
    require(len(data.splitlines()) == len(descriptors), "of8r_turbo_rows")
    _, totals = of.ep.compare(cases, events, bank, inputs={order: data})
    require(
        totals == dict(signals=48, deliveries=48, unique_pairs=48)
        and stats["load"].keys() == {"before", "ready", "load_ms"}
        and of.ks.binder.timing(stats["load"]["load_ms"])
        and all(type(s[0]) is int for s in stats["samples"]),
        "of8r_turbo",
    )
    files = {order: sha(data)}
    of.ep.validate(encode(dict(**stats, files=files)), {}, totals, files)
    column = [parse(line) for line in data.splitlines()]
    if order == "reverse":
        column.reverse()
    require(
        all(
            len(read["text"].encode()) <= 16384
            for row in column
            for read in row["reads"]
        ),
        "of8r_text",
    )
    return {
        view: [row["reads"][i]["text"] for row in column]
        for i, view in enumerate(aux.score.VIEWS)
    }, stats


def decode_columns(bank, engine, descriptors, columns, resources):
    require(columns.keys() == resources.keys() == set(ORDERS), "of8r_orders")
    views = aux.score.VIEWS if engine == "turbo" else (engine,)
    texts, telemetry = {k: {} for k in views}, {}
    for order in ORDERS:
        data = columns[order]
        require(0 < len(data) <= 2**20, "of8r_column_size")
        if engine == "turbo":
            values, telemetry[order] = _turbo(
                bank, descriptors, order, data, resources[order]
            )
            for view in views:
                texts[view][order] = values[view]
        else:
            texts[engine][order], _ = aux.score._column(data, descriptors, order)
            telemetry[order] = aux.aux._telemetry(resources[order])
    return texts, telemetry
