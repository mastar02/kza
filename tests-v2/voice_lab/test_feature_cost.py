"""CP225-V. Offline synthetic traversals with deliberately nonmonotone costs."""

import copy
import json

import numpy as np
import pytest

from experiment import Invalid
import feature_budget as budget
from feature_cost import report
from hybrid_run import encode, sha
from test_ct2_outcome import _row
import test_feature_budget as producer

lab, trial = producer.lab, producer.trial


def _source():
    fixture = budget.edge.fixture
    modules = {str(i): "1" * 64 for i in range(14)}
    modules["FEATURE_BUDGET.md"] = "2" * 64
    return dict(
        runner="0" * 40,
        modules=modules,
        protocol="2" * 64,
        grid=budget.edge.GRID,
        cpu_reference_runner=budget.CP216,
        cpu=dict(
            device="cpu",
            device_index=0,
            compute_type="int8_float32",
            cpu_threads=4,
            num_workers=1,
            local_files_only=True,
        ),
        gpu=budget.ct.ENGINE,
        ct2=dict(
            suite="vd54",
            baseline=fixture.BASELINES["vd54"],
            exported=fixture.EXPORTED,
            binaries=dict(
                base=budget.ct.export.STOCK["model.bin"], wla1="4" * 64, wla2="5" * 64
            ),
            source=dict(
                checkout=fixture.READER,
                options=budget.ct.reads._WORKER,
                engine=budget.ct.ENGINE,
                block=32,
            ),
        ),
    )


def test_eight_serialized_producer_receipts(lab, monkeypatch):
    root, calls, initial = lab
    pcm = budget.cap._eligible(*budget.bank.inventory(root))
    # The producer fixture replaces the original CP216 and CP223 scopes
    # with abbreviated doubles. Keep its CPU receipts and supply the
    # complete engine declarations on CP223's side of the boundary.
    reference = budget._reference
    monkeypatch.setattr(budget, "_scope", lambda path: (0, _source()))
    monkeypatch.setattr(
        budget, "_reference", lambda r, p, g, info, o: reference(r, p, g, initial, o)
    )
    docs = {}
    for mode in budget.MODES:
        for order in budget.cap.ORDERS:
            pin = budget.run(root, mode, order)
            raw = (root / f"cp223-{mode}-{order}" / "summary.json").read_bytes()
            assert sha(raw) == pin
            docs[mode, order] = json.loads(raw)
    result = report(pcm, docs)
    assert len(calls) == 8 and result["distinct_pcm"] == 22
    for mode in ("mixed", "cpu"):
        assert result["inversion"][mode]["candidate"]["words_changed"] == 2
        assert result["runs"]["forward"][mode]["pair_ns"] == dict(
            p50=20, p95=30, p99=31
        )


def _rows(pcm, order, mode, side):
    rev = int(order == "reverse")
    rows = []
    for i, key in enumerate(pcm):
        row = _row(key, pcm, "Nexa, síntesis")
        if mode == "base":
            t = 100 + i * 5 + rev
            if rev and i == 7:
                row["compression_ratio"] = 2.0
        elif mode == "wla2":
            t = 90 - rev
            if rev and i == 8:
                row["text"] = ""
        elif side == "primary":
            t = (60 if mode == "mixed" else 77) + 2 * rev
            if mode == "mixed" and i == 0:
                row["text"] = "NEXA SINTESIS!"
            if mode == "mixed" and i == 1:
                row["avg_logprob"] = -0.5
        else:
            t = (25 if mode == "mixed" else 22) + 4 * rev
            if i == 2 or (mode == "mixed" and rev and i == 4):
                row["text"] = ""
            if mode == "mixed" and i == 3:
                row["no_speech_prob"] = 0.75
        row["wall_ns"] = t
        rows.append(row)
    return rows[::-1] if rev else rows


@pytest.fixture(scope="module")
def fixture():
    pcm = {}
    for n in (5120, *range(5121, 5141), 64000):
        x = np.frombuffer(bytes(4 * n), dtype="<f4")
        pcm[sha(x)] = x
    docs = {}
    grid = dict(order=list(pcm))
    for order in budget.cap.ORDERS:
        ref = {m: _rows(pcm, order, m, "rows") for m in ("base", "wla2")}
        for mode in budget.MODES:
            if mode in ref:
                payload = dict(
                    rows=ref[mode],
                    telemetry=dict(
                        before=[6000, 40, 0],
                        load_ns=22,
                        process_maxrss_kib=111,
                        samples=[[3000, 40, 20], [3500, 45, 3]],
                    ),
                )
                readers = [f"{mode}:gpu"]
            else:
                mixed = mode == "mixed"
                rev = int(order == "reverse")
                timers = [
                    dict(
                        encode_ns=36,
                        transfer_ns=13,
                        pair_ns=(140 - 2 * i if mixed else 140 + i) + 8 * rev,
                    )
                    for i in range(22)
                ]
                payload = dict(
                    primary=_rows(pcm, order, mode, "primary"),
                    candidate=_rows(pcm, order, mode, "candidate"),
                    telemetry=dict(
                        before=[6000, 40, 0], ready=[3000, 40, 20], after=[3500, 45, 3]
                    )
                    if mixed
                    else None,
                    load_ns=19,
                    rss_kib=421,
                    timers=timers[::-1] if rev else timers,
                )
                readers = ["base:gpu" if mixed else "base:cpu", "wla2:cpu"]
            source = _source()
            source["grid"] = sha(encode(grid))
            docs[mode, order] = json.loads(
                encode(
                    dict(
                        schema="nexa-synthetic-cp223-v1",
                        **budget.FLAGS,
                        inventory=grid,
                        mode=mode,
                        order=order,
                        source=source,
                        references=budget.REFERENCE[order],
                        readers=readers,
                        payload=payload,
                        result=budget._score(payload, pcm, mode, order, ref),
                    )
                )
            )
    return pcm, docs


@pytest.fixture
def case(fixture, monkeypatch):
    pcm, docs = fixture
    monkeypatch.setattr(
        budget.edge, "GRID", sha(encode(docs["base", "forward"]["inventory"]))
    )
    return pcm.copy(), copy.deepcopy(docs)


def test_align_by_pcm_and_keep_signed_deltas(case):
    pcm, docs = case
    before = copy.deepcopy(docs)
    out = report(pcm, docs)
    assert out == report(pcm, dict(reversed(list(docs.items()))))
    assert docs == before and all(not x.flags.writeable for x in pcm.values())
    assert out["distinct_pcm"] == 22 and out["samples"] == sum(map(len, pcm.values()))
    assert out["synthetic_only"] is True
    for key in (
        "independent_validation",
        "independent_encoders",
        "production_authorized_by_report",
        "functional_success_measured",
    ):
        assert out[key] is False
    assert not any(k.encode() in encode(out) for k in (*pcm, "Nexa", "SINTESIS"))
    forward = out["runs"]["forward"]
    assert forward["base"]["single_ns"] == dict(p50=150, p95=200, p99=205)
    mixed = forward["mixed"]
    assert mixed["pair_ns"] == dict(p50=118, p95=138, p99=140)
    assert mixed["over_primary_ns"] == dict(p50=58, p95=78, p99=80)
    assert mixed["over_base_ns"] == dict(p50=-37, p95=33, p99=40)
    assert mixed["over_two_gpu_ns"] == dict(p50=-127, p95=-57, p99=-50)
    assert mixed["encode_ns"]["p99"] == 36 and mixed["transfer_ns"]["p99"] == 13
    first = out["comparisons"]["forward"]
    assert len(first) == 6 and all(row["n"] == 22 for row in first.values())
    primary = first["mixed_primary_vs_base"]
    assert primary["text_changed"] == 1 and primary["words_changed"] == 0
    assert primary["scores_changed"] == 1 and primary["any_changed"] == 2
    assert primary["score_changes"]["avg_logprob"] == 1
    second = first["mixed_candidate_vs_wla2"]
    assert (
        second["words_changed"] == 1 and second["score_changes"]["no_speech_prob"] == 1
    )
    assert first["cpu_primary_vs_base"]["any_changed"] == 0
    assert first["cpu_candidate_vs_wla2"]["words_changed"] == 1
    shared = first["mixed_candidate_vs_cpu_candidate"]
    assert shared["words_changed"] == 0 and shared["scores_changed"] == 1
    assert shared["wall_delta_ns"] == dict(p50=3, p95=3, p99=3)
    inv = out["inversion"]
    assert inv["base"]["single"]["score_changes"]["compression_ratio"] == 1
    assert inv["wla2"]["single"]["words_changed"] == 1
    assert inv["wla2"]["single"]["wall_delta_ns"]["p99"] == -1
    assert inv["cpu"]["candidate"]["words_changed"] == 0
    assert inv["mixed"]["candidate"]["words_changed"] == 1
    for mode in ("mixed", "cpu"):
        assert inv[mode]["pair_delta_ns"] == dict(p50=8, p95=8, p99=8)
        assert inv[mode]["primary"]["wall_delta_ns"] == dict(p50=2, p95=2, p99=2)


@pytest.mark.parametrize(
    "what",
    [
        "missing",
        "extra",
        "wrong_key",
        "exchange",
        "reverse",
        "short",
        "long",
        "writable",
        "forged",
    ],
)
def test_full_grid_and_program_order(case, what):
    pcm, docs = case
    if what == "missing":
        del docs["cpu", "forward"]
    elif what == "extra":
        docs["wla1", "forward"] = docs["wla2", "forward"]
    elif what == "wrong_key":
        docs["forward", "base"] = docs.pop(("base", "forward"))
    elif what == "exchange":
        a, b = ("cpu", "reverse"), ("mixed", "reverse")
        docs[a], docs[b] = docs[b], docs[a]
    elif what == "reverse":
        pcm = dict(reversed(list(pcm.items())))
    else:
        old, x = pcm.popitem()
        if what in ("short", "long"):
            x = np.frombuffer(
                bytes(4 * (5119 if what == "short" else 64001)), dtype="<f4"
            )
            pcm[sha(x)] = x
        elif what == "writable":
            pcm[old] = x.copy()
        else:
            pcm[old] = next(iter(pcm.values()))
    with pytest.raises(Invalid):
        report(pcm, docs)


@pytest.mark.parametrize(
    "mode,path,value",
    [
        ("mixed", "mode", "cpu"),
        ("cpu", "order", "forward"),
        ("base", "schema", "other"),
        ("base", "synthetic_only", 1),
        ("cpu", "production_authorized_by_report", 0),
        ("mixed", "independent_encoders", True),
        ("mixed", "readers", ["wla2:cpu", "base:gpu"]),
        ("wla2", "references.base", "0" * 64),
        ("base", "source.runner", "1" * 40),
        ("cpu", "source.modules.0", "a" * 64),
        ("mixed", "source.ct2.binaries.wla2", "2" * 64),
        ("wla2", "inventory.order", []),
        ("base", "payload.telemetry.before", [4095, 20, 2]),
        ("wla2", "payload.telemetry.samples", [[2000, 50, 1]]),
        ("mixed", "payload.telemetry.after", [2500, 79, 1]),
        ("cpu", "payload.telemetry", {}),
        ("mixed", "payload.load_ns", True),
        ("cpu", "payload.timers", []),
        ("cpu", "payload.timers.0.pair_ns", 98),
        ("mixed", "payload.timers.1.transfer_ns", 30),
        ("mixed", "payload.timers.0.encode_ns", 63),
        ("mixed", "payload.timers.0.pair_ns", 2**63),
        ("mixed", "payload.primary.0.text", "SYNTHETIC\0"),
        ("base", "payload.rows.1.wall_ns", False),
        ("mixed", "payload.primary.0.samples", 5120),
        ("cpu", "payload.candidate.1.no_speech_prob", 1.25),
        ("cpu", "payload.candidate.0.avg_logprob", float("nan")),
        ("wla2", "payload.rows.0.key", "1" * 64),
        ("cpu", "result.timed_ns.pair_ns.p50", 5),
        ("base", "result.standalone.n", True),
        ("mixed", "result.primary.wall_ns.total", 2),
        ("base", "result.vs_cpu.n", 21),
        ("mixed", "result.vs_cpu.primary.words_changed", 2),
        ("mixed", "result.vs_cpu.primary.score_changes.no_speech_prob", 4),
        ("cpu", "result.vs_cpu.candidate.any_changed", False),
        ("wla2", "result.vs_cpu.any_changed", 1),
    ],
)
def test_malformed_or_crossed_receipt(case, mode, path, value):
    pcm, docs = case
    row = docs[mode, "reverse"]
    *steps, leaf = path.split(".")
    for k in steps:
        row = row[int(k) if type(row) is list else k]
    assert leaf in row
    row[leaf] = value
    with pytest.raises(Invalid) as error:
        report(pcm, docs)
    assert "SYNTHETIC" not in str(error.value)


@pytest.mark.parametrize(
    "what",
    [
        "cpu_device",
        "gpu_compute",
        "reference",
        "grid",
        "duplicates",
        "order",
        "extra",
        "missing",
        "runner",
        "block",
    ],
)
def test_shared_declaration_and_exact_rows(case, what):
    pcm, docs = case
    for doc in docs.values():
        src = doc["source"]
        if what == "cpu_device":
            src["cpu"]["device_index"] = False
        elif what == "gpu_compute":
            src["gpu"]["compute_type"] = "int8_float32"
        elif what == "reference":
            src["cpu_reference_runner"] = "9" * 40
        elif what == "grid":
            doc["inventory"]["order"].reverse()
        elif what == "runner":
            src["runner"] = "unknown"
        elif what == "block":
            src["ct2"]["source"]["block"] = 32.0
        elif what == "extra":
            doc["outside"] = "SYNTHETIC"
        elif what == "missing":
            del doc["result"]
        elif doc["mode"] in ("cpu", "mixed"):
            rows = doc["payload"]["candidate"]
            if what == "duplicates":
                rows[0] = rows[1]
            else:
                rows.reverse()
    with pytest.raises(Invalid):
        report(pcm, docs)
