"""KS825. Isolated receipt mutations and dual cold traversal gates."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import ssl_transfer as s

M = "a" * 64
N = "b" * 64
SOURCE = dict(model=dict(width=768))


@pytest.fixture
def corpus():
    ref = s.acq.ssl_probe.reference
    return (
        {M, N},
        [dict(voice=i // 3, family=i % 3) for i in range(9)],
        M,
        dict.fromkeys(ref._ROLES, 324),
    )


@pytest.fixture
def fit(corpus):
    return dict(
        schema=s.acq.SCHEMA,
        **s.acq.FLAGS,
        source=SOURCE,
        tones=[M, N],
        exposures=sha(encode([M, N])),
        feature_order=M,
        fitted=dict(
            n=2916,
            width=768,
            positives=1944,
            controls=972,
            cut=0.25,
            loose=0.1,
            by_role={k: dict(n=n, strict=0, loose=3) for k, n in corpus[3].items()},
            folds=[dict(**v, model_sha256=M) for v in corpus[1]],
            partitions_sha256=M,
            oof_sha256=N,
            model_sha256=M,
        ),
    )


@pytest.fixture
def learned(monkeypatch):
    ref = s.acq.ssl_probe.reference
    rows = [
        (e, (i + 1).to_bytes(4, "little"), []) for i, e in enumerate(ref._catalog())
    ]
    # One frame-aligned wave has just one identity, including after padding.
    e, raw, parts = rows[0]
    rows[0] = (e, raw.ljust(2560, b"\0"), parts)
    training = [row for row in rows if row[0].line.group not in ref.HOLD]
    exposures = {sha(x) for _, wave, _ in rows for x in (wave, wave.ljust(2560, b"\0"))}
    monkeypatch.setattr(s.banks, "_learn", lambda root: (training, exposures))
    return training, exposures


def test_frozen_fold_count_and_padded_exposure(learned):
    training, exposures = learned
    seen, folds, pin, sizes = s._corpus(None)
    assert seen == exposures and len(seen) == 6479
    assert len(folds) == 9 and len(pin) == 64
    assert sizes == dict.fromkeys(s.acq.ssl_probe.reference._ROLES, 324)
    raw = training[-1][1]
    for digest in (sha(raw), sha(raw.ljust(2560, b"\0"))):
        exposures.remove(digest)
        with pytest.raises(Invalid, match="^ks825_exposures$"):
            s._corpus(None)
        exposures.add(digest)


def test_training_only_does_not_cover_reserved_bank(learned):
    training, exposures = learned
    train_pins = {
        k
        for _, raw, _ in training
        for k in s.acq.ssl_probe.reference.dec.pairs._hashes(raw)
    }
    exposures.intersection_update(train_pins)
    with pytest.raises(Invalid, match="^ks825_count$"):
        s._corpus(None)


@pytest.mark.parametrize(
    "key",
    [
        "synthetic_only",
        "physical_actions_measured",
        "production_authorized_by_report",
        "independent_validation",
    ],
)
def test_scope_is_independent_of_mutable_producer(
    tmp_path, fit, corpus, monkeypatch, key
):
    changed = not fit[key]
    monkeypatch.setitem(s.acq.FLAGS, key, changed)
    with pytest.raises(Invalid, match="^ks825_header$"):
        s._fit(fit | {key: changed}, SOURCE, corpus)
    s._fit(fit, SOURCE, corpus)
    pins = _pair(tmp_path, fit)
    with pytest.raises(Invalid, match="^ks825_header$"):
        s._read(tmp_path, "rc824mh1", pins, "mh")


@pytest.mark.parametrize("change", ["unknown", "missing", "redistributed"])
def test_roles_bind_real_partition_even_if_counts_match_receipt(fit, corpus, change):
    sizes = corpus[3]
    if change == "unknown":
        sizes["unknown"] = sizes.pop("off")
    elif change == "missing":
        sizes["off"] -= 1
    else:
        sizes["off"] -= 1
        sizes["on"] += 1
    fit["fitted"]["by_role"] = {
        k: dict(n=n, strict=0, loose=3) for k, n in sizes.items()
    }
    with pytest.raises(Invalid, match="^ks825_roles$"):
        s._fit(fit, SOURCE, corpus)


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        (("independent_validation",), 0, "header"),
        (("physical_actions_measured",), True, "header"),
        (("extra",), 0, "header"),
        (("source",), {}, "fit"),
        (("tones",), [M, M], "fit"),
        (("tones",), [M, True], "fit"),
        (("exposures",), N, "fit"),
        (("feature_order",), M.upper(), "fit"),
        (("fitted", "width"), 768.0, "probe"),
        (("fitted", "n"), 2915, "probe"),
        (("fitted", "positives"), 1944.0, "probe"),
        (("fitted", "controls"), 971, "probe"),
        (("fitted", "loose"), False, "probe"),
        (("fitted", "loose"), 0.35, "probe"),
        (("fitted", "loose"), -0.1, "probe"),
        (("fitted", "cut"), float("inf"), "probe"),
        (("fitted", "cut"), 0, "probe"),
        (("fitted", "oof_sha256"), M[:-1], "probe"),
        (("fitted", "partitions_sha256"), N, "probe"),
        (("fitted", "folds"), [], "probe"),
        (("fitted", "folds", 0, "voice"), False, "folds"),
        (("fitted", "folds", 1, "family"), 2, "folds"),
        (("fitted", "folds", 2, "model_sha256"), N + "a", "folds"),
        (("fitted", "by_role"), {}, "roles"),
        (("fitted", "by_role", "quote", "strict"), False, "oof"),
        (("fitted", "by_role", "quote", "strict"), 4, "oof"),
        (("fitted", "by_role", "quote", "strict"), 1, "calibration"),
        (("fitted", "by_role", "bare", "loose"), 4, "calibration"),
        (("fitted", "loose"), 0.25, "calibration"),
    ],
)
def test_receipt_must_bind_plan_and_calibration(fit, corpus, path, value, reason):
    s._fit(fit, SOURCE, corpus)
    f = deepcopy(fit)
    row = f
    for k in path[:-1]:
        row = row[k]
    row[path[-1]] = value
    with pytest.raises(Invalid, match=f"^ks825_{reason}$"):
        s._fit(f, SOURCE, corpus)


def _pair(root, fit, mutation=None):
    pins = {}
    for i, d in enumerate(("forward", "inverse")):
        r = dict(
            schema=s.acq.SCHEMA,
            **s.acq.FLAGS,
            arm="mh",
            reverse=bool(i),
            fit=sha(encode(fit)),
            order={"a": i},
            trace={"tick": 13},
            resources={"cost": 1 + i},
        )
        f = deepcopy(fit)
        if i and mutation:
            mutation(r, f)
        pins[d] = {}
        for ext, obj in (("fit", f), ("json", r)):
            p = root / f"rc824mh1-{d}.{ext}"
            pins[d][ext] = s.acq._write(p, obj)
    return pins


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        (lambda r, f: r.update(arm="wb"), "identity"),
        (lambda r, f: r.update(reverse=1), "identity"),
        (lambda r, f: r.update(fit=N), "identity"),
        (lambda r, f: r.update(trace={"tick": 13.0}), "repeat"),
        (lambda r, f: r.update(schema="KS"), "header"),
        (lambda r, f: r.update(synthetic_only=1), "header"),
        (lambda r, f: r.update(extra=True), "header"),
        (
            lambda r, f: (f.update(feature_order=N), r.update(fit=sha(encode(f)))),
            "repeat",
        ),
    ],
)
def test_no_mixing_reruns(tmp_path, fit, mutation, reason):
    pins = _pair(tmp_path, fit, mutation)
    with pytest.raises(Invalid, match=f"^ks825_{reason}$"):
        s._read(tmp_path, "rc824mh1", pins, "mh")


def test_pinned_bytes_are_mandatory(tmp_path, fit):
    pins = _pair(tmp_path, fit)
    assert s._read(tmp_path, "rc824mh1", pins, "mh")[0] == fit
    for c in ("", "../x", "rc824mh1/", "a.log", "/a", "A1", None):
        with pytest.raises(Invalid, match="^ks825_pins$"):
            s._read(tmp_path, c, pins, "mh")
    with pytest.raises(Invalid, match="^ks825_pins$"):
        s._read(tmp_path, "rc824mh1", {"forward": pins["forward"]}, "mh")
    p = tmp_path / "rc824mh1-forward.json"
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(Invalid, match="^sc2_pin$"):
        s._read(tmp_path, "rc824mh1", pins, "mh")


def test_threshold_equality_and_no_window_abstain(monkeypatch):
    n = s.acq.BANKS
    rows = {
        "equal": dict(tick=13, score=0.25, p12=18, pcm=M),
        "positive": dict(tick=14, score=0.2501, p12=15, pcm=N),
        "absent": dict(tick=None, score=None, p12=None, pcm=M),
        "late": dict(tick=15, score=1.0, p12=13, pcm=N),
    }
    monkeypatch.setattr(s.banks.ba, "_summarize", lambda c, first, pins: first)
    monkeypatch.setattr(s.banks.grid, "_report", lambda name, c, first: first)
    monkeypatch.setattr(s.banks, "_boundaries", lambda *a: None)
    monkeypatch.setattr(s.ssl_guard, "report", lambda g, t, cut: dict(veto=["missed"]))
    monkeypatch.setattr(s.banks.policy, "blockers", lambda r: ["old"])
    ans = s._score(dict.fromkeys(n), dict.fromkeys(n, rows), 0.25, None)
    assert ans["veto"] == ["old", "gp_missed"]
    for panel in ans["reports"].values():
        assert [p["segmental"] for p in panel.values()] == [None, 14, None, 15]
        assert [p["union"] for p in panel.values()] == [18, 14, None, 13]


@pytest.mark.parametrize(
    "fault",
    [None, "flags", "repeat", "drift", "guard", "file_io", "guard_io", "raw", "padded"],
)
def test_both_traversals_and_only_strict_contributes(
    tmp_path, fit, learned, monkeypatch, fault
):
    training, exposures = learned
    _, folds, pin, _ = s._corpus(tmp_path)
    fit["fitted"].update(
        partitions_sha256=pin,
        folds=[dict(**item, model_sha256=M) for item in folds],
    )
    fit["exposures"] = sha(encode(sorted(exposures)))
    pins = _pair(tmp_path, fit)
    indices = []
    monkeypatch.setattr(s.acq, "_source", lambda arm: SOURCE)
    monkeypatch.setattr(s.acq.net, "inventory", lambda root, arm: None)

    monkeypatch.setattr(s.acq, "_targets", lambda root, exposures: {})
    guard_calls = []

    def guard(root):
        guard_calls.append(list(indices))
        if indices and fault == "guard_io":
            raise OSError("synthetic detail")
        final = b"changed" if indices and fault == "guard" else b"same"
        return s.ssl_guard._Prepared(
            (("tune", b"same"), ("guard", b"same"), ("holdout", final))
        )

    monkeypatch.setattr(s.ssl_guard, "prepare", guard)

    def validate(root, targets, trace, order, reverse):
        indices.append(reverse)
        assert order["a"] == int(reverse)
        return {}

    monkeypatch.setattr(s.ssl_traces, "validate", validate)

    def sample(cases, trace, cut, guard):
        if fault == "flags":
            monkeypatch.setitem(s.acq.FLAGS, "production_authorized_by_report", True)
        if indices[-1] and cut == 0.1:
            if fault == "file_io":
                (tmp_path / "rc824mh1-inverse.json").unlink()
            if fault in ("raw", "padded"):
                raw = training[-1][1]
                digest = sha(raw if fault == "raw" else raw.ljust(2560, b"\0"))
                monkeypatch.setattr(
                    s.banks, "_learn", lambda root: (training, exposures - {digest})
                )
        if fault == "drift":
            (tmp_path / "rc824mh1-inverse.json").write_bytes(b"{}")
        return dict(
            threshold=cut,
            drift=fault == "repeat" and indices[-1],
            veto=["strict_block"] if cut == 0.25 else ["loose_block"],
        )

    monkeypatch.setattr(s, "_score", sample)
    monkeypatch.setattr(
        s.ssl_timing,
        "report",
        lambda resources, trace: dict(
            veto=["ba1_all_p95"] if resources["cost"] == 2 else []
        ),
    )
    if fault not in (None, "flags"):
        reason = {"repeat": "panels", "raw": "exposures", "padded": "exposures"}.get(
            fault, "drift"
        )
        with pytest.raises(Invalid, match=f"^ks825_{reason}$") as caught:
            s.compare(tmp_path, "mh", "rc824mh1", pins)
        assert indices == [False, True]
        if fault.endswith("_io"):
            assert caught.value.__cause__ is None and caught.value.__suppress_context__
        return
    report = s.compare(tmp_path, "mh", "rc824mh1", pins)
    assert indices == [False, True]
    assert report["veto"] == ["strict_block", "inverse_ba1_all_p95"]
    assert report["diagnostic"]["veto"] == ["loose_block"]
    assert report["physical_actions_measured"] is False
    assert report["production_authorized_by_report"] is False
    assert guard_calls == [[], [False, True]]
