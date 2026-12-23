"""HX906. Synthetic signal schedules and the WT453 adapter with a fake CPU reader."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import sherpa_diagnostics
import temporal_reads_nano as nano
import test_switch_contrast_sherpa as doubles

root, sherpa, lab = doubles.root, doubles.sherpa, doubles.lab
BINDING = sha(b"synthetic occurrences")


def _cut(n, value=0):
    x = np.full(n, value, dtype="<f4")
    x.flags.writeable = False
    return {sha(x): x}


def _frames(n):
    # Different origins in a single invented ramp keep the full limit cheap.
    x = np.arange(n + 1280, dtype="<i2").astype("<f4") / np.float32(32768)
    x.flags.writeable = False
    cuts = (x[i : i + 1280] for i in range(n))
    return {sha(cut): cut for cut in cuts}


def test_batches_preserve_first_use_order_and_do_not_pad_the_remainder():
    skipped = _cut(1) | _cut(640) | _cut(112000)
    assert nano.batches({}) == nano.batches(skipped) == ()
    first = _frames(221)
    last = _cut(111360, -1) | _cut(1280, 32767 / 32768)
    full = first | skipped | last
    batches = nano.batches(full)
    assert type(batches) is tuple and list(map(len, batches)) == [222, 1]
    assert [k for batch in batches for k in batch] == list(first | last)
    assert all(x is full[k] for batch in batches for k, x in batch.items())
    assert next(iter(batches[1].values())).size == 1280
    assert [len(d) for d in nano.batches(_frames(4608))] == [222] * 20 + [168]
    with pytest.raises(Invalid, match="^hx906_inventory$"):
        nano.batches(_frames(4609))


@pytest.mark.parametrize(
    "bad",
    [
        "empty",
        "long",
        "digest",
        "mutable",
        "channels",
        "stride",
        "dtype",
        "metadata",
        "negative_zero",
        "fraction",
        "high",
        "low",
        "nan",
        "inf",
    ],
)
def test_even_a_skipped_last_cut_is_authenticated_before_the_first_batch(
    monkeypatch, tmp_path, bad
):
    pcm = _frames(222)
    x = np.zeros({"empty": 0, "long": 112001}.get(bad, 640), dtype="<f4")
    if bad == "channels":
        x = x.reshape(320, 2)
    elif bad == "stride":
        x = x[::2]
    elif bad == "dtype":
        x = x.astype(">f4")
    elif bad == "metadata":
        x = x.view(np.dtype("<f4", metadata={"synthetic": True}))
    elif bad not in ("empty", "long", "digest", "mutable"):
        x[-1] = dict(
            negative_zero=-0.0,
            fraction=0.5 / 32768,
            high=1,
            low=-2,
            nan=np.nan,
            inf=np.inf,
        )[bad]
    x.flags.writeable = bad == "mutable"
    pcm["0" * 64 if bad == "digest" else sha(x.tobytes())] = x
    monkeypatch.setattr(nano.vp, "acquire", doubles._forbidden)
    if bad in ("fraction", "negative_zero"):
        reason = "hx906_s16"
    elif bad in ("empty", "long", "digest", "metadata", "high"):
        reason = "hx906_pcm"
    else:
        reason = "vd54h_pcm"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        nano.acquire(tmp_path, pcm, BINDING, 0)


def test_last_batch_both_real_orders_preserve_disagreement_and_empty(lab, monkeypatch):
    pcm = _frames(224) | _cut(640)
    order = list(pcm)[222:224]
    engine = doubles._Reader(2, sherpa_diagnostics._FALLBACK)
    lab.factory.return_value = engine
    receipt = nano.acquire(lab.root, pcm, BINDING, 1)
    lab.factory.assert_called_once()
    assert engine.calls == [*order, *reversed(order)]
    assert receipt["payload"]["name"] == "nano" and receipt["index"] == 1
    assert receipt["binding"] == BINDING
    assert receipt["inventory_sha256"] == sha(
        encode([[k, x.size] for k, x in pcm.items()])
    )
    assert receipt["schedule_sha256"] == sha(encode([list(pcm)[:222], order]))
    assert receipt["synthetic_only"] is True
    assert receipt["production_authorized_by_report"] is False
    saved = encode(receipt)
    restored = json.loads(saved)
    lab.factory.side_effect = doubles._forbidden
    monkeypatch.setattr(nano.vp.vd, "_infer", doubles._forbidden)
    orders, metrics = nano.verify(lab.root, pcm, BINDING, 1, restored)
    assert list(orders) == ["forward", "reverse"]
    for d, rows in zip(orders, restored["payload"]["run"]["passes"], strict=True):
        assert list(orders[d]) == order
        for row in rows:
            assert orders[d][row["key"]] == dict(
                text=row["read"]["text"], latency_ms=row["wall_ns"] / 1_000_000
            )
    assert orders["forward"][order[0]]["text"] == "  "
    assert orders["reverse"][order[1]]["text"] == ""
    assert (
        metrics["divergent"] == 1 and metrics["diagnostics"]["non_eos_fallbacks"] == 1
    )
    assert metrics["load_ns"] > 0 and doubles.SENTINEL not in str(metrics)
    orders["reverse"].clear()
    metrics["diagnostics"].clear()
    assert encode(restored) == saved


@pytest.mark.parametrize(
    "binding,index",
    [
        (BINDING, True),
        (BINDING, 1.0),
        (BINDING, -1),
        (BINDING, 1),
        (BINDING.upper(), 0),
        ("a" * 63, 0),
        (None, 0),
    ],
)
def test_bad_selection_cannot_request_a_model(monkeypatch, tmp_path, binding, index):
    monkeypatch.setattr(nano.vp, "acquire", doubles._forbidden)
    with pytest.raises(Invalid, match="^hx906_(index|binding)$"):
        nano.acquire(tmp_path, _frames(222), binding, index)


@pytest.fixture
def stored(lab, monkeypatch):
    pcm = _frames(224) | _cut(640)
    monkeypatch.setattr(
        nano.vp.vd, "_infer", lambda root, name, part: doubles._run(part)
    )
    result = nano.acquire(lab.root, pcm, BINDING, 1)
    monkeypatch.setattr(nano.vp.vd, "_infer", doubles._forbidden)
    return lab.root, pcm, result


@pytest.mark.parametrize(
    "change",
    ["binding", "index", "skipped", "order", "source", "extra", "seal", "type"],
)
def test_batch_alone_cannot_attest_the_full_campaign(stored, change):
    path, pcm, receipt = stored
    binding, index = BINDING, 1
    if change == "binding":
        binding = sha(b"another inventory")
    elif change == "index":
        index = 0
    elif change == "skipped":
        pcm.popitem()
    elif change == "order":
        first, second, *rest = pcm
        pcm = {key: pcm[key] for key in (second, first, *rest)}
    elif change == "source":
        receipt["source"]["temporal_reads_nano.py"] = "1" * 64
    elif change == "extra":
        receipt["extra"] = False
    elif change == "seal":
        receipt["receipt_sha256"] = "0" * 64
    else:
        receipt["index"] = True
    if change in ("source", "extra", "type"):
        receipt.pop("receipt_sha256")
        receipt["receipt_sha256"] = sha(encode(receipt))
    with pytest.raises(Invalid, match="^hx906_receipt$"):
        nano.verify(path, pcm, binding, index, receipt)


def test_resealed_inner_run_still_needs_the_reverse_order(stored):
    path, pcm, receipt = stored
    inner = receipt["payload"]
    run = deepcopy(inner["run"])
    run["passes"][1].reverse()
    inner["run"] = run
    inner["run_sha256"] = sha(encode(run))
    inner.pop("binding_sha256")
    inner["binding_sha256"] = sha(encode(inner))
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = sha(encode(receipt))
    with pytest.raises(Invalid, match="^vd54i_order$"):
        nano.verify(path, pcm, BINDING, 1, receipt)


@pytest.mark.parametrize("change", ["source", "skipped", "other_batch"])
def test_postflight_detects_drift_outside_the_selected_batch(lab, monkeypatch, change):
    pcm = _frames(223) | _cut(17)
    digest = nano.exp.digest

    def infer(root, name, part):
        assert len(part) == 1 and name == "nano"
        if change == "source":
            monkeypatch.setattr(
                nano.exp,
                "digest",
                lambda p: "a" * 64 if p.name == "temporal_reads_nano.py" else digest(p),
            )
        elif change == "skipped":
            pcm.popitem()
        else:
            first, second, *rest = pcm
            changed = {key: pcm[key] for key in (second, first, *rest)}
            pcm.clear()
            pcm.update(changed)
        return doubles._run(part)

    monkeypatch.setattr(nano.vp.vd, "_infer", infer)
    with pytest.raises(Invalid, match="^hx906_changed$"):
        nano.acquire(lab.root, pcm, BINDING, 1)


def test_relabelled_receipt_is_not_a_read_of_the_first_batch(stored):
    path, pcm, receipt = stored
    receipt["index"] = 0
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = sha(encode(receipt))
    with pytest.raises(Invalid, match="^wt453q_payload$"):
        nano.verify(path, pcm, BINDING, 0, receipt)


@pytest.mark.parametrize(
    "name,reason",
    [("TEMPORAL_READS.md", "hx906_plan"), ("verifier_pass.py", "hx906_reader")],
)
def test_plan_and_wt453_must_match_before_loading(tmp_path, monkeypatch, name, reason):
    digest = nano.exp.digest
    monkeypatch.setattr(
        nano.exp, "digest", lambda p: "3" * 64 if p.name == name else digest(p)
    )
    monkeypatch.setattr(nano.vp, "acquire", doubles._forbidden)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        nano.acquire(tmp_path, _frames(1), BINDING, 0)


@pytest.mark.parametrize("missing", ["module", "plan"])
def test_missing_source_stops_before_the_reader(tmp_path, monkeypatch, missing):
    if missing == "module":
        monkeypatch.setattr(nano.vp, "__file__", None)
    else:
        monkeypatch.setattr(nano.exp, "LAB", tmp_path)
    monkeypatch.setattr(nano.vp, "acquire", doubles._forbidden)
    with pytest.raises(Invalid, match="^hx906_source$"):
        nano.acquire(tmp_path, _frames(1), BINDING, 0)


@pytest.mark.parametrize(
    "bad",
    [
        "none",
        "list",
        "missing",
        "payload",
        "key",
        "tuple",
        "bytes",
        "nan",
        "cycle",
        "integer",
    ],
)
def test_bad_envelope_rejected_before_wt453(stored, monkeypatch, bad):
    path, pcm, receipt = stored
    if bad == "none":
        receipt = None
    elif bad == "list":
        receipt = [receipt]
    elif bad == "missing":
        del receipt["payload"]
    elif bad == "payload":
        receipt["payload"] = []
    elif bad == "key":
        receipt["payload"][1] = "bad"
    elif bad == "tuple":
        # JSON encodes this as the original array, even with the original seal.
        run = receipt["payload"]["run"]
        run["passes"] = tuple(run["passes"])
    elif bad == "cycle":
        receipt["payload"]["self"] = receipt
    else:
        receipt["payload"]["bad"] = {
            "bytes": b"x",
            "nan": float("nan"),
            "integer": 10**5000,
        }[bad]
    monkeypatch.setattr(nano.vp, "verify", doubles._forbidden)
    with pytest.raises(Invalid, match="^hx906_receipt$"):
        nano.verify(path, pcm, BINDING, 1, receipt)


@pytest.mark.parametrize("change", ["inventory", "receipt", "source"])
def test_verify_rechecks_after_wt453(stored, monkeypatch, change):
    path, pcm, receipt = stored
    verify = nano.vp.verify
    digest = nano.exp.digest

    def drift(*args):
        result = verify(*args)
        if change == "inventory":
            pcm.popitem()  # Only the last, incompatible cut.
        elif change == "receipt":
            receipt["payload"]["run"]["passes"][0][0]["wall_ns"] += 1
        else:
            monkeypatch.setattr(
                nano.exp,
                "digest",
                lambda p: "a" * 64 if p.name == "temporal_reads_nano.py" else digest(p),
            )
        return result

    monkeypatch.setattr(nano.vp, "verify", drift)
    with pytest.raises(Invalid, match="^hx906_changed$"):
        nano.verify(path, pcm, BINDING, 1, receipt)


def test_reader_failure_is_not_an_envelope_error(stored, monkeypatch):
    path, pcm, receipt = stored

    def fail(*args):
        raise ValueError("synthetic reader failure")

    monkeypatch.setattr(nano.vp, "verify", fail)
    with pytest.raises(ValueError, match="^synthetic reader failure$"):
        nano.verify(path, pcm, BINDING, 1, receipt)
