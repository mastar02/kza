"""KS844. Synthetic pinned files. No model inference or acoustic inputs."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import ssl_temporal_run as run
import ssl_temporal_seals as seals
import test_ssl_transfer as baseline

corpus = baseline.corpus
fit = baseline.fit
CAMPAIGN = "ks840test"
PIN = sha(b"synthetic")


@pytest.fixture
def sample(tmp_path, monkeypatch, fit, corpus):
    root = tmp_path.resolve()
    fit["source"] = run.acq._source("mh")
    old = run.acq._write(root / f"{run._BASE}-forward.fit", fit)
    monkeypatch.setattr(run, "_FIT", old)
    source = run._source()
    reference = run._reference(root, corpus)
    receipt = dict(
        deepcopy(reference),
        schema=run.SCHEMA,
        source=deepcopy(source),
        labels=dict(classes=sha(b"classes"), parts=sha(b"parts")),
        steps=sha(b"steps"),
    )
    receipt["fitted"]["model_sha256"] = PIN
    return root, receipt, (source, corpus, reference)


def _write(root, receipt, *, inverse=None, change=None):
    pins = {}
    # Deliberately supply the pins out of traversal order.
    for d in ("inverse", "forward"):
        rev = d == "inverse"
        body = inverse if rev and inverse is not None else receipt
        fit_pin = run.acq._write(root / f"{CAMPAIGN}-{d}.fit", body)
        doc = dict(
            schema=run.SCHEMA,
            **run.acq.FLAGS,
            arm="mh",
            reverse=rev,
            fit=fit_pin,
            order={"ba1": sha(encode([rev]))},
            trace={"ba1": {"row": dict(tick=17, features=PIN, score=0.0)}},
            resources=dict(load_ns=1 + rev),
        )
        if rev and change:
            change(doc)
        path = root / f"{CAMPAIGN}-{d}.json"
        pins[d] = dict(json=run.acq._write(path, doc), fit=fit_pin)
    return pins


def test_both_original_documents_round_trip_even_below_internal_target(sample):
    root, receipt, args = sample
    pins = _write(root, receipt)
    before = {p: p.read_bytes() for p in root.iterdir()}
    original = deepcopy((pins, args))
    data, runs = seals.read(root, CAMPAIGN, pins, *args)
    assert (pins, args) == original
    assert before == {p: p.read_bytes() for p in root.iterdir()}
    assert encode(data) == encode(receipt)
    assert data["schema"] == run.SCHEMA != run.acq.SCHEMA
    assert not run.model.cuts.passes(data["fitted"])
    assert list(runs) == ["forward", "inverse"]
    for d, r in runs.items():
        assert encode(r) == before[root / f"{CAMPAIGN}-{d}.json"]
        assert r["fit"] == sha(encode(data)) == pins[d]["fit"]
    assert runs["forward"]["resources"] != runs["inverse"]["resources"]
    assert runs["forward"]["order"] != runs["inverse"]["order"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda f: f.update(schema=run.acq.SCHEMA), "ks844_header"),
        (lambda f: f.pop("steps"), "ks844_header"),
        (lambda f: f.update(extra=1), "ks844_header"),
        (lambda f: f.update(production_authorized_by_report=0), "ks844_header"),
        (lambda f: f.update(labels=[]), "ks844_targets"),
        (lambda f: f["labels"].pop("classes"), "ks844_targets"),
        (lambda f: f["labels"].update(extra=PIN), "ks844_targets"),
        (lambda f: f["labels"].update(classes=PIN.upper()), "ks844_targets"),
        (lambda f: f["labels"].update(parts=True), "ks844_targets"),
        (lambda f: f.update(steps=PIN[:-1]), "ks844_targets"),
        (lambda f: f["tones"].reverse(), "ks844_reference"),
        (lambda f: f.update(feature_order=PIN), "ks844_reference"),
        (lambda f: f.update(exposures=PIN), "ks844_reference"),
        (lambda f: f["source"]["reference"].update(fit=PIN), "ks825_fit"),
        (lambda f: f["fitted"].update(cut=1), "ks825_probe"),
        (lambda f: f["fitted"]["folds"][-1].update(voice=1), "ks825_folds"),
        (
            lambda f: f["fitted"]["by_role"]["quote"].update(strict=1),
            "ks825_calibration",
        ),
    ],
)
def test_even_two_identical_resealed_fits_must_pass_the_protocol(
    sample, change, reason
):
    root, receipt, args = sample
    change(receipt)
    pins = _write(root, receipt)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        seals.read(root, CAMPAIGN, pins, *args)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r.update(schema=run.acq.SCHEMA), "header"),
        (lambda r: r.update(synthetic_only=1), "header"),
        (lambda r: r.pop("resources"), "header"),
        (lambda r: r.update(steps=PIN), "header"),
        (lambda r: r.update(arm="dh"), "identity"),
        (lambda r: r.update(fit=PIN), "identity"),
        (lambda r: r.update(reverse=1), "identity"),
        (lambda r: r.update(reverse=False), "identity"),
        (lambda r: r.update(order=None), "identity"),
        (lambda r: r["trace"]["ba1"]["row"].update(score=0), "repeat"),
        (lambda r: r["trace"]["ba1"]["row"].update(features=sha(b"other")), "repeat"),
    ],
)
def test_run_identity_and_byte_parity_after_repinning(sample, change, reason):
    root, receipt, args = sample
    pins = _write(root, receipt, change=change)
    with pytest.raises(Invalid, match=f"^ks844_{reason}$"):
        seals.read(root, CAMPAIGN, pins, *args)


@pytest.mark.parametrize("key", ["classes", "parts", "steps"])
def test_reject_mixed_fits_even_with_matching_trace_and_local_pins(sample, key):
    root, receipt, args = sample
    other = deepcopy(receipt)
    (other if key == "steps" else other["labels"])[key] = PIN
    pins = _write(root, receipt, inverse=other)
    with pytest.raises(Invalid, match="^ks844_repeat$"):
        seals.read(root, CAMPAIGN, pins, *args)


def test_historical_fit_is_bound_beyond_shared_window_fields(sample):
    root, receipt, args = sample
    pins = _write(root, receipt)
    args[2]["fitted"]["model_sha256"] = PIN
    with pytest.raises(Invalid, match="^ks844_reference$"):
        seals.read(root, CAMPAIGN, pins, *args)


def test_external_pins_and_canonical_paths_are_mandatory(sample):
    root, receipt, args = sample
    pins = _write(root, receipt)
    for campaign, bad in (("../x", pins), (CAMPAIGN, {"inverse": pins["inverse"]})):
        with pytest.raises(Invalid, match="^ks825_pins$"):
            seals.read(root, campaign, bad, *args)
    path = root / f"{CAMPAIGN}-inverse.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(Invalid, match="^sc2_pin$"):
        seals.read(root, CAMPAIGN, pins, *args)
    pins["inverse"]["json"] = sha(path.read_bytes())
    with pytest.raises(Invalid, match="^sc2_json$"):
        seals.read(root, CAMPAIGN, pins, *args)
    path.write_bytes(b"{")
    pins["inverse"]["json"] = sha(path.read_bytes())
    with pytest.raises(Invalid, match="^ks844_file$"):
        seals.read(root, CAMPAIGN, pins, *args)
