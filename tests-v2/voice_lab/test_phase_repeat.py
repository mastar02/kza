"""Synthetic-only repeatability fixtures. No local ML library or GPU is used."""

import copy
import json
import os
from collections import Counter
from itertools import pairwise

import contrast_names as plain
import experiment as exp
import nbest
import phase_repeat as lab
import phase_repeat_inputs as inputs
import phase_repeat_score as score
import pytest
import rate_views as rate
import recognize
import test_experiment as fake
import test_nbest
import test_rate_views as fixtures

np = pytest.importorskip("numpy")
cli, native_source, h90 = fixtures.cli, fixtures.native_source, fixtures.h90
control_bank, plain_controls = fixtures.control_bank, fixtures.plain_controls
OFF = "Nexa, apagá la luz"
ON = "Nexa, prendé la luz"


def read(text):
    return dict(read=test_nbest.transcript(text), latency_ms=10, cpu_ms=2)


def trial(
    expected=OFF, *, archive=OFF, a=OFF, b=OFF, short=OFF, long=OFF, clip=0, ref=None
):
    data = dict(
        id="tune-0-000-0",
        clip=clip,
        sha256="1" * 64,
        reference=ref
        or dict(text=expected, request=True, named=True, leading_speech_cut=False),
    )
    return dict(
        input=data,
        archive=read(archive),
        views={"A": read(a), "B": read(b), "pad5": read(short), "pad250": read(long)},
    )


def test_williams_balance_including_last_guard_block():
    assert len(lab.CYCLE) == 4
    for col in zip(*lab.CYCLE, strict=True):
        assert set(col) == {"A", "B", "pad5", "pad250"}
    carry = Counter(edge for row in lab.CYCLE for edge in pairwise(row))
    assert len(carry) == 12 and set(carry.values()) == {1}
    assert lab.order(184) == ["A", "pad5", "B", "pad250"]
    assert sum(inputs.COUNTS.values()) == 977


def test_drift_exposes_direction_negation_and_confidence_without_scoring_extras():
    rows = [
        trial(a=OFF, b=ON),
        trial(a="NEXA, APAGA LA LUZ", b=OFF),
        trial(a=OFF, b=ON, clip=1),
        trial(expected="No, Nexa, apagá la luz", a="No, Nexa, apagá la luz", b=OFF),
    ]
    rows[1]["views"]["B"]["read"]["avg_logprob"] = -0.9
    result = score.drift(rows, "A", "B")
    assert result["raw_text_changed"] == 4 and result["words_changed"] == 3
    assert result["scores_changed_same_words"] == 1
    assert result["scores_changed_same_text"] == 0
    assert result["direction_changed"] == 2
    assert result["negatives_changed"] == 1
    assert result["requests"]["exact_text"] == dict(
        n=3, base=3, hits=1, gained=0, lost=2, net=-2
    )
    assert result["requests_off"]["same_polarity"]["lost"] == 1
    assert result["reasons"]["lost_negative_before_name"] == 1
    assert result["reasons"]["new_opposite_neutral"] == 2


def test_separate_neutrals_no_synthesized_vote_or_cancelled_loss():
    rows = [
        trial(a=OFF, b=ON, short=ON, long=OFF),
        trial(a=ON, b=OFF, short=OFF, long=ON),
    ]
    data = score.contrasts(rows)
    for k in ("A", "B"):
        assert data[k][0]["ballot"]["flags"]["two_of_three"]["exact_text"] is (k == "A")
    paired = score.joint(data)["pad5"]
    assert paired["gained_both"] == 0 and paired["lost_either"] == 1
    # Even a correction of polarity is a conservative veto against the
    # opposite neutral. Each changed row here conflicts with one neutral.
    assert paired["veto_both"] == 0 and paired["veto_either"] == 2
    bad = trial(
        ref=dict(
            group="quote",
            view="partial",
            text=None,
            named=None,
            request=False,
            ending=0,
        ),
        a="",
        b="",
        short=ON,
    )
    data = score.contrasts([bad])
    assert "exact_text" not in data["A"][0]["ballot"]["flags"]["pad5"]
    assert "new_name_damaged" in score.vetoes(data["A"][0], "pad5")


def test_no_switching_references_or_policies_between_sets():
    evidence = {
        split: {
            base: {
                k: dict(
                    gained_exact=int(split in ("tune", "holdout")),
                    lost_exact=0,
                    blocked_rows=0,
                )
                for k in score.CANDIDATES
            }
            for base in score.BASES
        }
        for split in inputs.COUNTS
    }
    assert score.eligibility(evidence)["pad5"]["merits_further_testing"]
    evidence["controls"]["A"]["pad5"]["blocked_rows"] = 1
    evidence["holdout"]["B"]["pad250"]["gained_exact"] = 0
    evidence["tune"]["archive"]["two_of_three"].update(gained_exact=2, lost_exact=1)
    assert not any(
        v["merits_further_testing"] for v in score.eligibility(evidence).values()
    )
    evidence.pop("guard")
    with pytest.raises(exp.Invalid):
        score.eligibility(evidence)


@pytest.mark.parametrize(
    "raw",
    [
        '{"x":NaN}',
        '{"x":Infinity}',
        '{"a":[-Infinity]}',
        '{"x":1e999}',
        '{"x":1,"x":2}',
    ],
)
def test_reject_ambiguous_or_nonfinite_json_even_in_unscored_fields(raw):
    with pytest.raises(exp.Invalid):
        inputs.parse(raw)


def settings(assets):
    return {
        k: v
        for k, v in vars(plain.decoder_options(assets, "plain")).items()
        if k != "assets"
    }


@pytest.mark.parametrize("kind", ["valid", "changed_pin", "nonfinite", "omitted"])
def test_reuse_raw_h90_and_fail_before_model_load(h90, monkeypatch, kind):
    if kind == "nonfinite":
        src = exp.read_json(h90.native)
        src["unscored"] = float("nan")
        fake.write(h90.native, src)
    pin = exp.digest(h90.native)
    monkeypatch.setitem(inputs.PINS, "tune", pin)
    monkeypatch.setitem(inputs.COUNTS, "tune", 2 if kind == "omitted" else 1)
    args = (h90.bank, h90.native, pin if kind != "changed_pin" else "0" * 64)
    if kind == "valid":
        _, expected, info, _ = inputs.reference(
            "tune", args, inputs.source(), settings(h90.assets)
        )
        assert len(expected) == 1 and info["native"]["run_sha256"] == pin
    else:
        with pytest.raises(exp.Invalid):
            inputs.reference("tune", args, inputs.source(), settings(h90.assets))
    assert not h90.decodes


def test_authenticate_plain_and_reject_different_manifest(plain_controls, monkeypatch):
    s = plain_controls
    pin = exp.digest(s.archive)
    manifest = exp.digest(s.bank / "manifest.json")
    monkeypatch.setattr(inputs, "CONTROL_MANIFEST", manifest)
    monkeypatch.setitem(inputs.PINS, "controls", pin)
    monkeypatch.setitem(inputs.COUNTS, "controls", 44)
    params = (s.bank, s.archive, pin)
    _, expected, info, cases = inputs.reference(
        "controls", params, inputs.source(), settings(s.assets)
    )
    assert cases is None and len(expected) == 44 and info["run_sha256"] == pin
    monkeypatch.setattr(inputs, "CONTROL_MANIFEST", "e" * 64)
    with pytest.raises(exp.Invalid):
        inputs.reference("controls", params, inputs.source(), settings(s.assets))
    assert not s.calls


def data(key, pcm, control=False):
    ref = dict(request=not control, named=True, text=OFF, leading_speech_cut=False)
    if control:
        ref.update(group="Nexa", view="whole", ending=1)
    return dict(
        id=key,
        clip=0,
        samples=len(pcm),
        sha256="a" * 64,
        pcm_f32le_sha256=recognize.pcm_digest(pcm),
        reference=ref,
        neutral=read(OFF),
        original_row_sha256="b" * 64,
    )


@pytest.fixture
def grid(tmp_path, monkeypatch):
    from types import SimpleNamespace

    assets = fake.assets(tmp_path / "assets")
    out = tmp_path / "results"
    args = [out, "--assets", assets]
    for k, sha in inputs.PINS.items():
        args.extend(
            ["--" + k, tmp_path / k, tmp_path / (k + "-prior") / "run.json", sha]
        )
    s = SimpleNamespace(
        args=list(map(str, args)),
        out=out,
        assets=assets,
        loads=[],
        calls=[],
        checked=[],
        fault=None,
    )
    monkeypatch.setattr(inputs, "COUNTS", dict.fromkeys(inputs.COUNTS, 4))
    monkeypatch.setattr(rate, "version", lambda k: nbest.PINS.get(k, "2.0"))
    monkeypatch.setattr(recognize, "gpu_mib", lambda: 512)
    monkeypatch.setattr(
        exp, "version", lambda cmd: "e" * 40 if "rev-parse" in cmd else ""
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("NEXA_LAB_UNEXPECTED", "on")
    model = exp.fingerprint(
        exp.artifact_files(plain.decoder_options(assets, "plain"), {})
    )[nbest.MODEL]

    def reference(split, params, src, options):
        assert params[2] == inputs.PINS[split]
        s.checked.append(split)
        if s.fault == "final" and len(s.checked) == 8:
            raise ValueError("private synthetic marker")
        pcm = np.array([-32768, 0, 1, 32767], dtype=np.float32) / 32768
        rows = [data(split + f"-{i}", pcm, split == "controls") for i in range(4)]
        if split == "guard":
            for r in rows:
                r["reference"]["request"] = False
        cases = (
            None
            if split == "controls"
            else {r["id"]: dict(r["reference"], sha256=r["sha256"]) for r in rows}
        )

        def entries():
            if s.fault == "partial" and split == "controls":
                return iter([])
            return ((copy.deepcopy(r), pcm.copy()) for r in rows)

        return (
            entries,
            rows,
            dict(model=model, rows=len(rows), inputs_sha256=nbest.fingerprint(rows)),
            cases,
        )

    def decoder(opts):
        assert s.checked == list(inputs.COUNTS)
        assert not any(k.startswith("NEXA_") for k in os.environ)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert (
            not opts.vad
            and opts.vocabulary is None
            and opts.prompt is None
            and not opts.hints
        )
        s.loads.append(opts)

        def decode(pcm):
            s.calls.append(pcm.copy())
            if len(s.calls) == 5:
                if s.fault == "throw":
                    raise RuntimeError("private synthetic marker")
                if s.fault == "nonfinite":
                    return test_nbest.transcript() | {"latency_ms": float("inf")}
                if s.fault == "mutate":
                    pcm[-1] = 0
                if s.fault == "weight":
                    (s.assets / "models" / nbest.MODEL / "model.bin").write_bytes(
                        b"changed"
                    )
            return test_nbest.transcript(OFF)

        return decode

    monkeypatch.setattr(inputs, "reference", reference)
    monkeypatch.setattr(plain, "decoder", decoder)
    return s


def test_full_cli_preflights_all_splits_then_one_serial_hot_decoder(grid):
    before = os.environ.copy()
    assert lab.main(grid.args) == 0
    assert os.environ == before
    assert len(grid.loads) == 1 and grid.checked == list(inputs.COUNTS) * 2
    assert len(grid.calls) == 2 + 4 * 16
    assert [len(x) for x in grid.calls[:2]] == [16000, 48000]
    assert not any(x.any() for x in grid.calls[:2])
    report = exp.read_json(grid.out / "run.json")
    assert (
        report["state"] == "complete" and not report["production_authorized_by_report"]
    )
    assert report["protocol_sha256"] == nbest.fingerprint(report["protocol"])
    assert not any(
        info["merits_further_testing"] for info in report["eligibility"].values()
    )
    assert not any(p.stat().st_mode & 0o077 for p in grid.out.iterdir())
    assert not grid.out.stat().st_mode & 0o077
    assert OFF not in json.dumps(report, ensure_ascii=False)
    expected = np.array([-32768, 0, 1, 32767], dtype=np.float32) / 32768
    calls = iter(grid.calls[2:])
    for split in inputs.COUNTS:
        r = report["splits"][split]
        path = grid.out / (split + ".jsonl")
        assert exp.digest(path) == r["views_sha256"]
        assert r["drift"]["A_to_B"]["words_changed"] == 0
        assert r["timing"]["A"]["decode_ms"]["n"] == 4
        assert r["gpu_sample_max_mib"] == 512
        for i, line in enumerate(path.read_text().splitlines()):
            row = inputs.parse(line)
            assert row.pop("row_sha256") == nbest.fingerprint(row)
            assert row["order"] == lab.order(i)
            for name in lab.order(i):
                pcm = next(calls)
                assert pcm.tobytes() == bytes(4 * lab.PREFIX[name]) + expected.tobytes()
                assert row["views"][name]["pcm_f32le_sha256"] == recognize.pcm_digest(
                    pcm
                )
    assert lab.main(grid.args) == 2 and len(grid.loads) == 1


@pytest.mark.parametrize(
    "fault", ["throw", "nonfinite", "mutate", "weight", "partial", "final", "gpu"]
)
def test_no_partial_publication_or_private_exception(grid, fault, monkeypatch, capsys):
    grid.fault = fault
    if fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    before = os.environ.copy()
    assert lab.main(grid.args) == 2
    assert os.environ == before
    assert [p.name for p in grid.out.iterdir()] == ["run.json"]
    report = exp.read_json(grid.out / "run.json")
    assert report["state"] == "error" and "splits" not in report
    assert "private synthetic" not in (str(report) + str(capsys.readouterr()))
    if fault == "gpu":
        assert not grid.loads


@pytest.mark.parametrize(
    "damage", ["score", "order", "pcm", "extra", "row", "protocol", "veto"]
)
def test_swapped_row_lost_pcm_or_changed_archived_score(damage):
    pcm = np.array([1, -1], dtype=np.float32) / 32768
    item = data("tune-0-001-0", pcm)
    row = lab.evaluate(
        "tune", 2, copy.deepcopy(item), pcm, lambda _: test_nbest.transcript(), "sha"
    )
    lab.verify(row, "tune", 2, item, "sha")
    if damage == "score":
        row["archive"]["read"]["avg_logprob"] = -0.9
    elif damage == "order":
        row["order"].reverse()
    elif damage == "pcm":
        row["views"]["B"]["pcm_f32le_sha256"] = "0" * 64
    elif damage == "extra":
        row["views"]["extra"] = row["views"]["A"]
    elif damage == "veto":
        row["vetoes"]["A"]["pad5"] = ["fake"]
    elif damage == "protocol":
        row["protocol_sha256"] = "other"
    else:
        row["index"] = 2.0
    with pytest.raises(exp.Invalid):
        lab.verify(row, "tune", 2, item, "sha")


def test_real_reader_and_scoring_with_one_h90_marker(h90, monkeypatch):
    s = h90
    pin = exp.digest(s.native)
    monkeypatch.setitem(inputs.PINS, "tune", pin)
    monkeypatch.setitem(inputs.COUNTS, "tune", 1)
    source = inputs.reference(
        "tune", (s.bank, s.native, pin), inputs.source(), settings(s.assets)
    )
    for key in tuple(os.environ):
        if key.startswith("NEXA_"):
            monkeypatch.delenv(key)
    marker = plain.decoder(plain.decoder_options(s.assets, "plain"))
    split = lab.measure_split(s.out, "tune", source, marker, "test")
    assert s.decodes == [12800, 12880, 12800, 16800]
    assert split["rows"] == 1 and split["against"]["B"]["requests"]["cases"] == 1
    assert split["against"]["A"]["asr"]["neutral"]["wer_pct"] == 0


@pytest.mark.parametrize("fault", ["missing", "wrong_pin", "duplicate_path"])
def test_rejected_inventory_before_any_gpu_call(grid, fault):
    pos = grid.args.index("--guard")
    if fault == "missing":
        del grid.args[pos : pos + 4]
        with pytest.raises(SystemExit):
            lab.main(grid.args)
    else:
        if fault == "wrong_pin":
            grid.args[pos + 3] = inputs.PINS["tune"]
        else:
            grid.args[pos + 1] = grid.args[grid.args.index("--tune") + 1]
        assert lab.main(grid.args) == 2
    assert not grid.loads and not grid.out.exists()


def test_reference_holdout_gain_does_not_compensate_for_lost_first_off():
    rows = [
        trial(a=OFF, b=OFF, short=ON),
        trial(a=ON, b=ON, short=OFF),
        trial(a=ON, b=ON, short=OFF),
    ]
    data = score.contrasts(rows)
    criterion = score.origin.criterion(data["A"])["pad5"]
    assert criterion["gained_exact"] == 2 and criterion["lost_exact"] == 1
    assert criterion["reasons"]["lost_exact_verb"] == 1
    assert criterion["reasons"]["lost_same_polarity"] == 1
    assert score.joint(data)["pad5"]["lost_either"] == 1


def test_unregistered_bank_rejected_before_opening_any_file(tmp_path):
    root = tmp_path / "blind"
    with pytest.raises(exp.Invalid, match="unexpected_inventory"):
        inputs.reference("tune", (root, root / "run.json", inputs.PINS["tune"]), {}, {})
