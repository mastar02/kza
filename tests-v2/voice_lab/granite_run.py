"""GR5. Infer from sealed publications and verify both passes."""

import os

import addressed_run as acquisition
import re

import granite_cpu as cpu
import granite_inputs as inputs
import granite_score as score
import measure
import profile_stage as stage
import q17_tape as tape
from experiment import require
from hybrid_run import encode, sha

REPORT = "index.json"
ROWS = "readings.json"


def validate(bank, data, decoder):
    require(
        type(data) is dict
        and set(data) == {"load", "records"}
        and type(data["load"]) is dict
        and set(data["load"]) == set(tape.TIME)
        and type(data["records"]) is list
        and len(data["records"]) == 2 * len(bank.keys),
        "gr5_records",
    )
    peak = tape.timing(data["load"], 0)
    records = iter(data["records"])
    passes = {}
    for name in tape.PASSES:
        rows = {}
        for pos, i in enumerate(tape.ordering(len(bank.keys), name)):
            row = next(records)
            require(
                type(row) is dict
                and set(row)
                == {
                    "order",
                    "position",
                    "index",
                    "signal",
                    "samples",
                    "tokens",
                    "text",
                    "status",
                    *tape.TIME,
                }
                and row["order"] == name
                and row["signal"] == bank.keys[i]
                and all(
                    type(row[k]) is int and row[k] == expected
                    for k, expected in (
                        ("position", pos),
                        ("index", i),
                        ("samples", len(bank.pcm[i])),
                    )
                ),
                "gr5_schedule",
            )
            peak = tape.timing(row, peak)
            require(
                (row["status"] == "error" and row["tokens"] == [] and row["text"] == "")
                or (
                    row["status"] == "ok"
                    and cpu.decode(decoder, row["tokens"], row["samples"])
                    == row["text"]
                ),
                "gr5_replay",
            )
            rows[i] = row
        passes[name] = rows
    return passes


def costs(rows):
    return dict(
        latency_ms=measure.percentiles([r["wall_ns"] / 1e6 for r in rows.values()]),
        cpu_ms=measure.percentiles([r["cpu_ns"] / 1e6 for r in rows.values()]),
        peak_rss_kib=max(r["peak_rss_kib"] for r in rows.values()),
        errors=sum(r["status"] != "ok" for r in rows.values()),
        empty=sum(not r["text"] for r in rows.values()),
    )


def compare(bank, passes):
    first, second = (passes[name] for name in tape.PASSES)
    divergent = {
        field: sum(first[i][field] != second[i][field] for i in first)
        for field in ("status", "tokens", "text")
    }
    metrics = {name: costs(rows) for name, rows in passes.items()}
    summaries = {}
    for name, result in passes.items():
        text = {
            a: {k: result[i]["text"] for k, i in slots.items()}
            for a, slots in bank.slots.items()
        }
        report = score.summarize(*bank.batch, text)
        require(report["distinct_intervals"] == len(bank.keys), "gr5_index")
        summaries[name] = report
    # Never use the better pass. The forward pass is the primary, even
    # for a non-repeatable model or if failures occur in only one pass.
    reasons = set(bank.prior)
    if any(divergent.values()):
        reasons.add("different_passes")
    if any(m["errors"] for m in metrics.values()):
        reasons.add("inference_error")
    for report in summaries.values():
        for arm, groups in report["arms"].items():
            for group in ("requests", "off_literal"):
                exact = groups[group]["paired"]["delivered"]["exact"]
                if exact["lost"]:
                    reasons.add("lost_request")
                if arm == "current" and exact["gained"] <= exact["lost"]:
                    reasons.add("no_gain_" + group)
            risk = groups["controls"]["paired"]["delivered"]
            if any(
                risk[k]["gained"]
                for k in (
                    "initial_nexa_without_address",
                    "lexical_risk",
                    "lost_no",
                    "lost_cancela",
                    "lost_both",
                )
            ):
                reasons.add("new_control_exposure")
    return dict(
        divergent=divergent,
        costs=metrics,
        blockers=sorted(reasons),
        comparisons={k: sha(encode(v)) for k, v in summaries.items()},
        primary=summaries["forward"],
    )


def read(root, folder, pin):
    require(folder.parent == root, "gr5_parent")
    before = stage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {REPORT, ROWS}, "gr5_files")
    body = stage.locked(folder / REPORT, pin)
    raw = stage.locked(
        folder / ROWS, stage.record(body, "gr5_report")["readings_sha256"]
    )
    after = stage.private(folder, folder=True)
    require(
        os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns,
        "gr5_changed",
    )
    return body, raw


def execute(root, label, verify=None):
    require(re.fullmatch(r"gr5-[a-z0-9]{1,24}", label), "gr5_label")
    folder = root / label
    stage.private(root, folder=True)
    require(
        (verify is None and not os.path.lexists(folder))
        or (type(verify) is str and acquisition.HEX.fullmatch(verify)),
        "gr5_new",
    )
    source = inputs.source()
    model = root / "assets" / "gr5"
    config = cpu.contract(model)
    bank = inputs.inventory(root)
    if verify is None:
        before = tape.start()
        engine = cpu.Reader(model)
        data = dict(load=tape.elapsed(before), records=tape.collect(bank, engine))
        raw = encode(data)
        decoder = engine.processor
    else:
        _, raw = read(root, folder, verify)
        data = stage.record(raw, "gr5_data")
        require(encode(data) == raw, "gr5_format")
        decoder = cpu.processor(model)
    passes = validate(bank, data, decoder)
    body = encode(
        dict(
            schema="nexa-ctc-paired-readings-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            source=source,
            inputs=bank.identity(),
            config=config,
            load=data["load"],
            readings_sha256=sha(raw),
            **compare(bank, passes),
        )
    )
    require(
        cpu.contract(model) == config and inputs.source() == source,
        "gr5_source_changed",
    )
    pin = sha(body)
    if verify is None:
        require(
            inputs.inventory(root).identity() == bank.identity(), "gr5_inputs_changed"
        )
        stage.store_new(root, folder, {REPORT: body, ROWS: raw})
    else:
        require(pin == verify, "gr5_pin")
    require(read(root, folder, pin) == (body, raw), "gr5_written")
    return pin
