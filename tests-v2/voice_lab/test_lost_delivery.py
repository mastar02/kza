"""WK334-W. Synthetic FJ1 grid and inert FT63 transcripts, without I/O."""

from copy import deepcopy
import json
import math

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import journey_inputs
import lost_delivery as wk
import test_delivery_echo_receipts as rig
from test_transfer_score import FAKE

matrix = rig.matrix
F = 1280
ORDERS = ("forward", "reverse")
READERS = {
    "base": ("base",),
    "wla1": ("wla1",),
    "wla2": ("wla2",),
    "base_wla1": ("base", "wla1"),
    "base_wla2": ("base", "wla2"),
    "wla1_base": ("wla1", "base"),
    "wla2_base": ("wla2", "base"),
    "reference": ("base",),
}
FILES = tuple(f"{order}-{arm}.jsonl" for order in ORDERS for arm in READERS)


def _signal(i):
    units = np.arange((40 + i) * F) * 1379 % 65536 - 32768
    return np.frombuffer((units.astype("<f4") / np.float32(32768)).tobytes(), "<f4")


def _reading(order, arm, i):
    return dict(
        text=f"{order}/{arm}/{i}" if i or arm != "base" else "",
        avg_logprob=-0.125 * (i + 1),
        compression_ratio=1.25 if arm == "base" else 1.75,
        no_speech_prob=0.25 if order == "forward" else 0.5,
    )


@pytest.fixture(scope="module")
def grid(matrix):
    by_group = {
        g: [k for k, c in matrix.items() if c["cohort"] == g]
        for g in ("reference", "variant", "control")
    }
    off = [k for k in by_group["reference"] if matrix[k]["goal"] == "f02"]
    rest = [k for k in by_group["reference"] if k not in off]
    controls = by_group["control"]
    new = set(
        off[:2]
        + rest[:13]
        + rest[-10:]
        + by_group["variant"][-32:]
        + controls[:30]
        + controls[-30:]
    )
    ordinary = set()
    for g, count in (("reference", 44), ("variant", 88), ("control", 180)):
        ordinary.update([k for k in by_group[g] if k not in new][:count])
    cancelled = set(controls[-44:-30])
    pcm, entries = {}, []
    waves = [_signal(j) for j in range(7)]
    index = 0
    for split in ("tune", "guard", "holdout"):
        for key, c in matrix.items():
            if c["split"] != split:
                continue
            goal = c["goal"] if c["cohort"] == "reference" else None
            origin = (
                "ordinary"
                if key in ordinary
                else "new"
                if key in new
                else "unpublished"
            )
            outcome = "no_start"
            start = end = clip = None
            if key in new or key in cancelled:
                x = waves[index % len(waves)]
                index += 1
                clip = sha(x.tobytes())
                pcm[clip] = x
                start = 22 * F
                end = start + x.size
                outcome = "cancelled" if key in cancelled else "timely"
            entries.append(
                dict(
                    key=key,
                    split=split,
                    cohort="control"
                    if not c["request"]
                    else "action"
                    if c["action"]
                    else "query",
                    origin=origin,
                    goal=goal,
                    missed=goal is not None and key not in ordinary,
                    eligible=goal is not None and key in new,
                    outcome=outcome,
                    reference=c["text"],
                    wave=c["sha256"],
                    start=start,
                    end=end,
                    clip=clip,
                )
            )
    reads = {
        order: {
            arm: {
                pin: _reading(order, arm, i)
                for i, pin in enumerate(reversed(pcm) if order == "reverse" else pcm)
            }
            for arm in ("base", "wla1", "wla2")
        }
        for order in ORDERS
    }
    return matrix, entries, pcm, reads


@pytest.fixture
def inputs(grid, monkeypatch):
    monkeypatch.setattr(journey_inputs, "MATRIX", FAKE)
    cases, entries, pcm, reads = grid
    return deepcopy(cases), deepcopy(entries), pcm.copy(), deepcopy(reads)


@pytest.fixture(scope="module")
def archive(grid):
    cases, entries, pcm, reads = grid
    closed = [e for e in entries if e["clip"]]
    assert len(pcm) < len(closed) == 131
    keys = {e["key"] for e in closed}
    assert [e["key"] for e in closed] != [k for k in cases if k in keys]
    batches = {}
    schedule = [("forward", a) for a in READERS] + [
        ("reverse", a) for a in reversed(READERS)
    ]
    rms = {}
    for pin, x in pcm.items():
        s16 = (x * 32768).astype(np.int64)
        rms[pin] = float(np.float32(math.sqrt(int(s16 @ s16) / len(s16)) / 32768))
    assert any(rms[p] != np.sqrt((x * x).mean()) for p, x in pcm.items())

    def execute(batch):
        order, arm = schedule[len(batches)]
        batches[f"{order}-{arm}.jsonl"] = sha(batch)
        rows = []
        positions = closed if order == "forward" else reversed(closed)
        for e, line in zip(positions, batch.splitlines(), strict=True):
            c = cases[e["key"]]
            pin = e["clip"]
            script = [reads[order][reader][pin].copy() for reader in READERS[arm]]
            if arm == "reference":
                script[0]["text"] = c["text"]
            _, p, row = rig._attempt({0: c}, c["goal"], c["initial"])
            n = e["end"] - e["start"]
            p.update(
                score=float(np.float32(0.8)),
                rms=rms[pin],
                samples=n,
                shadow="",
                age_ms=240,
                bound_age_ms=240 + n // 16,
                reads=script,
            )
            if order == "reverse" and e is closed[0]:
                row.update(
                    reads_requested=2,
                    reads_used=len(script),
                    missing_read=len(script) == 1,
                )
            rig._seal(c, p, row)
            assert encode(p)[:-1] == line
            rows.append(encode(row))
        return b"".join(rows)

    original = encode([cases, entries, reads])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journey_inputs, "MATRIX", FAKE)
        result = wk.evaluate(*grid, execute)
    assert original == encode([cases, entries, reads])
    assert result[1] == batches and len(batches) == 16
    return result


def test_full_schedule_and_replay(inputs, archive):
    cases, entries, _, _ = inputs
    files, batches, scores = archive
    assert wk.ORDERS == tuple(scores) == ORDERS
    assert wk.ARMS == tuple(READERS)
    assert wk.RECEIPTS == tuple(files) == tuple(batches) == FILES
    expected = [e["key"] for e in entries if e["clip"]]
    cancelled = {e["key"] for e in entries if e["outcome"] == "cancelled"}
    assert len(cancelled) == 14 and all(not cases[k]["request"] for k in cancelled)
    for order, arms in scores.items():
        assert tuple(arms) == tuple(READERS)
        for arm, column in arms.items():
            assert list(column) == expected and cancelled <= column.keys()
            assert all(
                r["n"] == 1 and r["reads_provided"] == len(READERS[arm])
                for r in column.values()
            )
            assert column[expected[0]]["reads_requested"] == (
                2 if order == "reverse" else 1
            )
            assert column[expected[0]]["missing_read"] is (
                order == "reverse" and len(READERS[arm]) == 1
            )
            assert not column[expected[-1]]["missing_read"]
    assert (
        wk.evaluate(*inputs, pytest.fail, stored=dict(reversed(files.items())))
        == archive
    )


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("case", "ft57bs_cases"),
        ("initial", "ft57bs_matrix"),
        ("swap", "wk334w_identity"),
        ("reference", "wk334w_identity"),
        ("wave", "wk334w_identity"),
        ("cohort", "wk334w_identity"),
        ("missed", "wk334w_identity"),
        ("extent", "wk334w_closure"),
        ("unpublished", "wk334w_closure"),
        ("missing_cancelled", "wk334w_count"),
        ("duration", "wk314_clip"),
        ("writable", "wk314_clip"),
        ("pcm", "wk314_clip"),
        ("pcm_order", "wk314_order"),
        ("order", "wk334w_orders"),
        ("engine", "wk334w_columns"),
        ("missing", "wk334w_columns"),
        ("extra", "wk334w_columns"),
        ("read", "wk334w_read"),
        ("not_f32", "wk334w_read"),
        ("confidence", "ft63i_number"),
        ("probability", "ft63i_number"),
        ("text", "ft63i_text"),
    ],
)
def test_fail_before_any_execution_including_final_read(inputs, fault, code):
    cases, entries, pcm, reads = inputs
    e = next(x for x in entries if x["outcome"] == "cancelled")
    k, pin = e["key"], e["clip"]
    column = reads["reverse"]["wla2"]
    last = column[next(reversed(column))]
    if fault == "case":
        cases.pop(k)
    elif fault == "initial":
        cases[k]["initial"] = "off_off"
    elif fault == "swap":
        entries[-1], entries[-2] = entries[-2], entries[-1]
    elif fault in ("reference", "wave"):
        e[fault] = "changed"
    elif fault == "cohort":
        variant = next(
            r for r in entries if r["cohort"] == "action" and r["goal"] is None
        )
        variant["cohort"] = "query"
    elif fault == "missed":
        e["missed"] = 0
    elif fault == "extent":
        e["end"] = cases[k]["samples"] + F
    elif fault == "unpublished":
        e["outcome"] = "unpublished"
    elif fault == "missing_cancelled":
        e.update(clip=None, start=None, end=None, outcome="no_close")
    elif fault == "duration":
        e["end"] -= F
    elif fault == "writable":
        pcm[pin] = pcm[pin].copy()
    elif fault == "pcm":
        pcm[pin] = np.frombuffer(bytes(pcm[pin].nbytes), "<f4")
    elif fault == "pcm_order":
        first = next(iter(pcm))
        pcm[first] = pcm.pop(first)
    elif fault == "order":
        reads.pop("reverse")
    elif fault == "engine":
        reads["reverse"]["reference"] = column
    elif fault == "missing":
        column.pop(pin)
    elif fault == "extra":
        column["0" * 64] = last
    elif fault == "read":
        last["extra"] = True
    elif fault == "not_f32":
        last["compression_ratio"] = 1.1
    elif fault == "confidence":
        last["avg_logprob"] = False
    elif fault == "probability":
        last["no_speech_prob"] = 1.5
    else:
        last["text"] = "bad\0text"
    with pytest.raises(Invalid, match=f"^{code}$"):
        wk.evaluate(*inputs, pytest.fail)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("missing", "wk334w_source"),
        ("extra", "wk334w_source"),
        ("frame", "ft63_frame"),
        ("count", "ft63_count"),
        ("permutation", "ft63_row"),
        ("arm", "ft63_row"),
        ("reverse", "ft63_row"),
        ("input", "ft63_row"),
        ("evidence", "ft63j_evidence"),
        ("changed_read", "ft63_row"),
    ],
)
def test_replay_binds_files_rows_scripts_and_receipts(inputs, archive, fault, code):
    files = archive[0].copy()
    name = FILES[0]
    lines = files[name].splitlines(keepends=True)
    if fault == "missing":
        files.pop(FILES[-1])
    elif fault == "extra":
        files["spare"] = files[name]
    elif fault == "frame":
        files[name] = files[name][:-1]
    elif fault == "count":
        files[name] = b"".join(lines[:-1])
    elif fault == "permutation":
        files[name] = b"".join(reversed(lines))
    elif fault == "arm":
        files[name] = files[FILES[1]]
    elif fault == "reverse":
        files[name] = b"".join(
            reversed(files["reverse-base.jsonl"].splitlines(keepends=True))
        )
    elif fault == "changed_read":
        inputs[3]["forward"]["base"][next(iter(inputs[2]))]["no_speech_prob"] = 0.75
    else:
        last = json.loads(lines[-1])
        if fault == "input":
            last["input_sha256"] = "0" * 64
        else:
            last["reads_used"] = 2
        files[name] = b"".join(lines[:-1]) + encode(last)
    with pytest.raises(Invalid, match=f"^{code}$"):
        wk.evaluate(*inputs, pytest.fail, stored=files)


@pytest.mark.parametrize(
    ("fault", "code"), [("change", "wk334w_changed"), ("partial", "ft63_count")]
)
def test_final_execution_cannot_return_partial_or_changed_results(
    inputs, archive, fault, code
):
    # The last condition is reverse-base, not reverse-reference.
    calls = iter(FILES[:8] + FILES[8:][::-1])

    def execute(_):
        name = next(calls)
        if name == "reverse-base.jsonl":
            if fault == "partial":
                return b"".join(archive[0][name].splitlines(keepends=True)[:-1])
            inputs[1][-1]["reference"] = "changed"
        return archive[0][name]

    with pytest.raises(Invalid, match=f"^{code}$"):
        wk.evaluate(*inputs, execute)
    assert next(calls, None) is None


def test_last_ft63_batch_is_preflighted_before_first_execution(inputs, monkeypatch):
    count = 0
    batch = wk.echo._batch

    def limited(rows):
        nonlocal count
        count += 1
        if count == 16:
            raise Invalid("ft63_input_size")
        return batch(rows)

    monkeypatch.setattr(wk.echo, "_batch", limited)
    with pytest.raises(Invalid, match="^ft63_input_size$"):
        wk.evaluate(*inputs, pytest.fail)
    assert count == 16
