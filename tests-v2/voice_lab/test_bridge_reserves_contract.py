"""BA9-R. Exercise the historical adapters with generated noise and mock receipts."""

from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import bridge_reserves as ba
import bridge_reserves_score as score
import test_bridge_reserves as toy
from experiment import Invalid
from fresh_bank import publish
from hybrid_run import encode, sha
from test_rearm_proof import bits, compact
from test_transition_report import seal
from test_transition_score import trial

F = score.proof.FRAME
SUITES = [("ks2", toy.ks, ba.ks, "ks1"), ("lq1", toy.lq, ba.lq, "lq1")]
MARKER = "synthetic-contract-canary"


def _capture(root, patch, writer, reader, *, full=False):
    # test_modal_reads.setup temporarily assigns LQ1's manifest to KS2's
    # shared recorder. Check the actual key after leaving that context.
    with patch.context() as build:
        build.setattr(
            ba.ks,
            "_key",
            lambda: ba.ks._cache_key(ba.ks.MANIFEST) | {"adapter": ba.ADAPTERS},
        )
        sample = writer.setup(root, patch, full=full)
    cache = json.loads((sample.folder / reader.SCORES).read_bytes())
    assert (
        cache["bank"]["key"]["manifest"]
        == reader.MANIFEST
        == sha((sample.bank / "manifest.jsonl").read_bytes())
    )
    if reader is ba.lq:
        assert reader.MANIFEST != ba.ks.MANIFEST
    return sample


def _stream(sample, native, arm, change):
    path = sample.folder / f"{arm}-{native}.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    change(rows)
    data = b"".join(map(encode, rows))
    path.write_bytes(data)
    link = path.with_name(path.name + ".cache.json")
    meta = json.loads(link.read_bytes())
    link.write_bytes(encode(meta | dict(capture_sha256=sha(data))))
    return rows


def _pair(*_):
    # A deterministic read pair only. endpoint_reads.compare still derives
    # all delivery metadata and checks both views of the same interval.
    return dict(
        reads=[
            dict(
                text=MARKER,
                model_id=ba.ks.binder.MODEL,
                avg_logprob=-0.1,
                compression_ratio=0.75,
                no_speech_prob=0.0,
                latency_ms=2,
            )
            for _ in range(2)
        ],
        latency_ms=3,
        cpu_ms=1.5,
        reread_ms=2,
        reread_padding_ms=320,
    )


def _full_fixture(root, patch, suite, writer, reader, native):
    sample = _capture(root, patch, writer, reader, full=True)
    cases = {row["id"]: row for row in sample.rows}
    key, empty = [
        k
        for k, c in cases.items()
        if c["request"] and c["expected"] == "off" and c["end"] <= 64 * F
    ][:2]

    def ordinary(rows):
        for event in rows:
            event.update(clips=[], selected=0, detected=1, no_speech=1)
            if event["id"] == key:
                toy.ks.clip(event)

    def extra_drop(rows):
        ordinary(rows)
        for event in rows:
            if event["id"] in (key, empty):
                event["selected"] += 1
                event["detected"] += 1
                event["dropped"] = 1
                if event["clips"]:
                    event["clips"][0]["shadow_ms"] = 13

    streams = {
        "cur": _stream(sample, native, "cur", ordinary),
        "h90": _stream(sample, native, "h90", extra_drop),
    }
    capture = writer.repin(sample.folder)
    _, meta = reader._capture(root, capture)
    columns, counts = ba.sv.tr.reads.compare(cases, streams, sample.bank, infer=_pair)
    assert counts == dict(signals=len(cases), deliveries=2, unique_pairs=1)
    fixture = ba.sv.tr._ks2() if suite == "ks2" else ba.sv.modal.FIXTURE
    output = root / fixture.reader
    output.mkdir(mode=0o700)
    for arm, column in columns.items():
        publish(output / (arm + ".jsonl"), column)
    record = encode(
        dict(
            schema=f"nexa-{suite}-reads-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=dict(git=fixture.producer),
            manifest=reader.MANIFEST,
            capture=meta,
            files=ba.sv._hashes(columns),
            **counts,
        )
    )
    publish(output / ba.ks.REPORT, record)
    if suite == "ks2":
        patch.setattr(ba.sv.tr, "SEAL", sha(record))
        patch.setattr(ba.sv.tr, "CAPTURE", capture)
    else:
        patch.setattr(
            ba.sv.modal,
            "FIXTURE",
            replace(
                fixture, seal=sha(record), manifest=reader.MANIFEST, capture=capture
            ),
        )

    house = root / ba.sv.BASE[suite][0]
    house.mkdir()
    (house / "commit").write_text(ba.sv.BRAIN + "\n")
    (house / "input").write_text(sha(record) + "\n")
    for initial in ba.sv.score.INITIALS:
        template = toy.bank() if suite == "ks2" else toy.modal_bank()
        receipt = trial(template, key, initial, start=16 * F, end=64 * F)
        for arm, column in columns.items():
            for mode, suggestion in ba.sv.proof.MODES.items():
                row = receipt | dict(
                    suggestion=suggestion, input_sha256=list(bytes.fromhex(sha(column)))
                )
                (house / f"{initial}-{arm}-{mode}.jsonl").write_bytes(encode(row))
    patch.setitem(ba.sv.BASE, suite, (house.name, seal(house)))
    return sample, key


@pytest.mark.parametrize("suite,writer,reader,native", SUITES)
def test_real_frozen_adapter_rebuilds_every_cell_from_synthetic_files(
    tmp_path, monkeypatch, suite, writer, reader, native
):
    with TemporaryDirectory(dir=tmp_path) as directory:
        root = Path(directory).resolve()
        sample, key = _full_fixture(root, monkeypatch, suite, writer, reader, native)
        monkeypatch.setattr(ba.ks, "_decode", toy.ks.must_not_run)
        result = ba.suite_report(root, suite)
    assert not sample.calls
    body = encode(result)
    assert MARKER.encode() not in body and key.encode() not in body
    count = 108 if suite == "ks2" else 144
    coverage = result["coverage"]["requests"]
    assert coverage["status"] == {"empty": count - 1, "identical": 1}
    assert coverage["diagnostics"]["unchanged_delivery_counter_drift"] == 2
    assert coverage["cur"]["dropped"] == 0
    assert coverage["h90"]["dropped"] == coverage["h90"]["selection_gaps"] == 2
    # Drops do not mint a delivery or a receipt, even next to an unchanged
    # ordinary clip. Only this actual first publication can earn credit.
    assert coverage["ba7"]["published"] == coverage["ba7"]["publications"] == 1
    assert result["blocked_by"] == []
    for initial in ba.sv.score.INITIALS:
        for mode in ba.sv.proof.MODES:
            group = result["states"][initial][mode]["requests"]
            assert group["n"] == count and group["abstained"] == 0
            for arm in ("cur", "h90", "ba7"):
                assert group[arm]["waves"]["first_full_hit"] == 1
                assert group[arm]["totals"]["publications"] == 1


@pytest.mark.parametrize("suite,writer,reader,native", SUITES)
@pytest.mark.parametrize(
    "issue,error",
    [
        ("frame", "frame_digest"),
        ("all_pcm", "pcm_digest"),
        ("primary", "cache_trace"),
        ("probe", "ks2_probe_trace"),
    ],
)
def test_even_resealed_native_frame_corruption_fails(
    tmp_path, monkeypatch, suite, writer, reader, native, issue, error
):
    t = _capture(tmp_path.resolve(), monkeypatch, writer, reader)
    scores = t.folder / reader.SCORES
    bank = json.loads(scores.read_bytes())["bank"]
    wave = bank["waves"][1]
    if issue == "frame":
        wave["signal"]["frames"][0] = "1" * 64
    elif issue == "all_pcm":
        wave["signal"]["pcm"] = "2" * 64
    elif issue == "primary":
        wave["scores"][31]["primary"] ^= 1
    else:
        wave["scores"][38]["probe"] = bits(0.89)
    raw = compact(dict(sha256=sha(compact(bank)), bank=bank))
    assert ba.ks.native.archive_sha(bank["key"], bank["waves"]) == sha(raw)
    scores.write_bytes(raw)
    for arm in ba.sv.tr.ARMS:
        path = t.folder / f"{arm}-{native}.jsonl.cache.json"
        path.write_bytes(
            encode(json.loads(path.read_bytes()) | dict(cache_sha256=sha(raw)))
        )
    binding = writer.repin(t.folder)
    with pytest.raises(Invalid, match=f"^{error}$"):
        ba.historical_inputs(t.root, binding, suite=suite)
    assert not t.calls


@pytest.mark.parametrize(
    "issue,error",
    [
        ("dropped", "ea1_balance"),
        ("no_speech", "ea1_balance"),
        ("selected", "bad_capture"),
        ("detected", "bad_capture"),
        ("guard", "bad_capture"),
        ("start", "bad_clip"),
        ("shadow_ms", "bad_clip"),
        ("too_long", "ea1_duration"),
    ],
)
def test_bad_event_cannot_reach_screen_even_with_refreshed_capture_seals(
    tmp_path, monkeypatch, issue, error
):
    t = _capture(tmp_path.resolve(), monkeypatch, toy.ks, ba.ks)

    def break_contract(rows):
        row = rows[0]
        clip = row["clips"][0]
        if issue == "dropped":
            row.update(selected=2, detected=2, dropped=0)
        elif issue == "no_speech":
            row["no_speech"] = 1
        elif issue in ("selected", "detected"):
            row[issue] = 0
        elif issue == "guard":
            row["guard"] = True
        elif issue == "shadow_ms":
            clip.pop("shadow_ms")
        elif issue == "too_long":
            clip.update(start=F, end=89 * F)
        else:
            clip["start"] += 1

    _stream(t, "ks1", "h90", break_contract)
    with pytest.raises(Invalid, match=f"^{error}$"):
        ba.historical_inputs(t.root, toy.ks.repin(t.folder), suite="ks2")


@pytest.mark.parametrize("suite,writer,reader,native", SUITES)
def test_both_readers_bind_shadow_time_and_shared_reads_before_continuity(
    tmp_path, monkeypatch, suite, writer, reader, native
):
    t = _capture(tmp_path.resolve(), monkeypatch, writer, reader)
    get_inputs = partial(ba.historical_inputs, suite=suite)
    bank, cases, events, metadata = get_inputs(t.root, t.binding)
    columns, counts = ba.sv.tr.reads.compare(cases, events, bank, infer=_pair)
    assert counts == dict(deliveries=5, signals=2, unique_pairs=3)
    spec = ba.sv.tr._ks2() if suite == "ks2" else ba.sv.modal.FIXTURE
    path = t.root / spec.reader
    path.mkdir(mode=0o700)
    for arm in ba.sv.tr.ARMS:
        for field in ("shadow_ms", "reads"):
            bad = list(map(json.loads, columns[arm].splitlines()))
            if field == "shadow_ms":
                bad[0].pop(field)
            else:
                bad[0][field][1]["text"] += " changed"
            broken = columns | {arm: b"".join(map(encode, bad))}
            for name, data in broken.items():
                f = path / f"{name}.jsonl"
                f.write_bytes(data)
                f.chmod(0o600)
            context = encode(
                dict(
                    schema=f"nexa-{suite}-reads-v1",
                    synthetic_only=True,
                    production_authorized_by_report=False,
                    source=dict(git=spec.producer),
                    manifest=reader.MANIFEST,
                    capture=metadata,
                    files=ba.sv._hashes(broken),
                    **counts,
                )
            )
            report = path / ba.ks.REPORT
            report.write_bytes(context)
            report.chmod(0o600)
            fixture = replace(
                spec,
                capture=t.binding,
                seal=sha(context),
                manifest=reader.MANIFEST,
                inputs=get_inputs,
            )
            with pytest.raises(Invalid, match="^ep_binding$"):
                ba.sv.tr._frozen(t.root, fixture)
    assert not t.calls


@pytest.mark.parametrize("suite", ba.SUITES)
def test_every_route_key_is_mandatory_before_continuity(tmp_path, monkeypatch, suite):
    root = tmp_path.resolve()
    cases, streams, columns = toy.setup(root, suite, monkeypatch)
    events, reads = ba.bind(cases, streams, columns)
    spec = ba.sv.tr._ks2() if suite == "ks2" else ba.sv.modal.FIXTURE
    bodies = ba.sv._homes(root, ba.sv.BASE[suite], spec.seal)
    error = "invalid_tr1_evidence" if suite == "ks2" else "invalid_lq1_evidence"
    for field in score.ROUTE:
        name = "off_off-cur-silent.jsonl"
        rows = list(map(json.loads, bodies[name].splitlines()))
        rows[0].pop(field)
        with pytest.raises(ValueError, match=f"^{error}$"):
            next(
                ba.matrix(
                    suite,
                    cases,
                    events,
                    columns,
                    reads,
                    bodies | {name: b"".join(map(encode, rows))},
                )
            )


@pytest.mark.parametrize(
    "post,expected",
    [
        (0, "unanchored_probe"),
        (-F, "unanchored_probe"),
        (F, None),
        (62 * F, None),
        (62 * F + 1, "unbounded_probe"),
        (80000, "unbounded_probe"),
        (63 * F, "unbounded_probe"),
    ],
)
def test_exact_anchor_and_bounds(post, expected):
    old, new = toy.isolated()
    for event in (old, new):
        event["trace"].extend([[0.0, 0.0, 0.1]] * 16)
        event["frames"] = len(event["trace"])
    clip = new["clips"][0]
    clip["end"] = clip["start"] + (score.proof.PREROLL + 1) * F + post
    plan = score.screen(old, new)
    assert plan.abstention == expected
    assert plan.arm == ("h90" if expected is None else None)
    if post == F:
        for arm, reason in ((old, "current_activity"), (new, "h90_veto")):
            arm["dropped"] = 1
            assert score.screen(old, new).abstention == reason
            arm["dropped"] = 0


def _challenged_grid():
    """In-memory scorer grid with four states and three proposals."""
    streams, columns, bodies = {}, {}, {}
    cases = toy.bank()[0]
    drift, multiple, partial, unsafe = list(cases)[:4]
    control = next(k for k, r in cases.items() if not r["request"])
    for arm in ba.sv.tr.ARMS:
        for initial in ba.sv.score.INITIALS:
            batch = toy.bank()
            for key in cases:
                if key in (drift, multiple):
                    trial(batch, key, initial)
                    trial(batch, key, initial, "none")
                elif key == control:
                    trial(batch, key, initial, "off")
                elif arm == "h90" and key in (partial, unsafe):
                    short = key == partial
                    trial(
                        batch,
                        key,
                        initial,
                        "none" if short else "off",
                        secondary=True,
                        start=10 * F,
                        end=(46 if short else 53) * F,
                    )
                    event = batch[1][key]
                    event["trace"][30] = event["trace"][33]
                    text = "Nexa, prendé la luz" if short else "Nexa, apagá la luz"
                    event["clips"][0]["shadow"] = batch[2][key, 0]["shadow"] = text
                    if not short:
                        batch[3][key, 0]["multi_rate_gate"] = "missing_verifier"
            streams[arm] = list(batch[1].values())
            column = columns[arm] = b"".join(map(encode, batch[2].values()))
            for mode, suggestion in ba.sv.proof.MODES.items():
                rows = {
                    slot: row
                    | dict(
                        suggestion=suggestion,
                        input_sha256=list(bytes.fromhex(sha(column))),
                    )
                    for slot, row in batch[3].items()
                }
                if arm == "h90":
                    if mode == "silent":
                        rows[drift, 0]["reply"] = MARKER
                    if (initial, mode) == ("on_off", "turn_off"):
                        rows[drift, 0]["reply"] = MARKER
                        rows[drift, 1]["reason"] = MARKER
                bodies[f"{initial}-{arm}-{mode}.jsonl"] = b"".join(
                    map(encode, rows.values())
                )
    events, reads = ba.bind(cases, streams, columns)
    plans = {k: score.screen(events["cur"][k], events["h90"][k]) for k in cases}
    # The BA7 projection can choose H90 only when cur has no receipt at all.
    # A ba7_vs_cur full-hit loss therefore requires an invalid plan or score.
    assert all(
        p.arm != "h90" or not events["cur"][k]["clips"] for k, p in plans.items()
    )
    return ba.aggregate("ks2", cases, events, columns, reads, bodies, plans)


def test_all_grids_keep_risks_and_route_drift_wins_over_receipt_drift():
    report = _challenged_grid()
    blockers = set(report["blocked_by"])
    assert {
        "unresolved",
        "semantic_drift",
        "category_mismatch",
        "incomplete_kept",
    } <= blockers
    assert {
        arm + "_" + risk
        for arm in ("cur", "h90", "ba7")
        for risk in ("multiple", "control", "risk")
    } <= blockers
    assert MARKER.encode() not in encode(report)
    coverage = report["coverage"]["requests"]
    assert coverage["abstentions"] == {"route_drift": 1}
    assert coverage["diagnostics"]["isolated_category_mismatch"] == 1
    assert coverage["diagnostics"]["isolated_kept_partial"] == 1
    assert coverage["diagnostics"]["isolated_kept_complete"] == 1
    for initial in ba.sv.score.INITIALS:
        for mode in ba.sv.proof.MODES:
            result = report["states"][initial][mode]["requests"]
            expected = {"receipt_drift": 1} if mode == "silent" else {}
            if (initial, mode) == ("on_off", "turn_off"):
                expected = {"route_drift": 1}
            assert result["cell_drift"] == expected
            assert result["abstained"] == 1
            assert result["ba7_vs_cur"]["lost"]["first_full_hit"] == 0
            for arm in ("h90", "ba7"):
                wave = result[arm]["waves"]
                assert wave["unverified_contact"] == wave["admission_without_gate"] == 1
                assert "admission_without_gate" in ba.sv.score.RISKS


@pytest.fixture
def source_checkout(monkeypatch):
    # Only the external Git commands need a stand-in in a dirty checkout.
    def version(argv):
        assert argv[0] == "git" and argv[1] in ("rev-parse", "status")
        return "e" * 40 if argv[1] == "rev-parse" else ""

    monkeypatch.setattr(ba.exp, "version", version)


def test_source_has_disjoint_pins_and_only_relative_paths_and_digests(
    source_checkout, monkeypatch
):
    local = {
        "aux_states.py",
        "transition_report.py",
        "modal_report.py",
        "name_cover.py",
        "bridge_continuous.py",
        "bridge_continuous_inputs.py",
        "bridge_proof.py",
        "bridge_proof_inputs.py",
    }
    inherited = score.alignment.inputs.FROZEN
    assert local.isdisjoint(inherited) and ba.FROZEN.keys() == local | inherited.keys()
    assert not {"frozen", "diagnostic"}.intersection(ba.sv.source())
    origin = ba.source()
    assert origin.pop("git") == "e" * 40 and origin.pop("dirty") is False
    assert (
        origin["frozen"]["bridge_courtesy.py"]
        == "4e46a7267694da9784a252c2e41178a9541019762a8cb8e9d0de4e3c9f4ba359"
    )
    for group, names in {
        "diagnostic": [
            "bridge_reserves.py",
            "bridge_reserves_score.py",
            "BRIDGE_RESERVES.md",
        ],
        "sv2": [
            "aux_states_pairs.py",
            "ablate_transcript.py",
            "rebind_reads.py",
            "fresh_bank.py",
        ],
        "speaker": ["speaker_reads.py"],
        "modal": ["modal_reads.py"],
        "bridge": ["boundary_audit.py"],
    }.items():
        for name in names:
            assert origin[group][name] == ba.exp.digest(ba.exp.LAB / name)
    for section in origin.values():
        for name, pin in section.items():
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
            assert ba.sv.tr.PIN.fullmatch(pin)
    digest = ba.exp.digest
    for target in ("bridge_courtesy.py", "name_cover.py"):
        monkeypatch.setattr(
            ba.exp,
            "digest",
            lambda path, target=target: "0" * 64
            if path.name == target
            else digest(path),
        )
        with pytest.raises(Invalid, match="^ba9_frozen$"):
            ba.source()


def test_cli_rebuilds_closed_report_and_refuses_bad_outputs(
    tmp_path, monkeypatch, capsys, source_checkout
):
    root = tmp_path.resolve()
    out = root / "ba9r-case.json"
    calls = []

    def report(folder, suite):
        assert folder == root
        calls.append(suite)
        return dict(published=1)

    monkeypatch.setattr(ba, "suite_report", report)

    def invoke(expected, *extra, path=out):
        status = ba.main([str(root), str(path), *extra])
        stdout, stderr = capsys.readouterr()
        assert not stderr and MARKER not in stdout and str(root) not in stdout
        if expected:
            assert status == 2 and stdout == expected + "\n"
        else:
            assert status == 0 and stdout == sha(out.read_bytes()) + "\n"

    invoke("ba9_target", path=root / "other.json")
    invoke("ba9_target", path=root / "subdir" / out.name)
    invoke("ea2_input", "--verify", "0" * 64)
    assert calls == []
    invoke(None)
    assert out.stat().st_mode & 0o777 == 0o600
    raw = out.read_bytes()
    pin = sha(raw)
    body = json.loads(raw)
    assert (
        body["synthetic_only"] is True
        and body["production_authorized_by_report"] is False
    )
    assert (
        body["independent_validation"] is False and body["inference_executed"] is False
    )
    assert body["source"] == ba.source()
    invoke(None, "--verify", pin)
    assert calls == list(ba.SUITES) * 4
    invoke("ba9_exists")
    invoke("ba9_pin", "--verify", "0" * 64)
    invoke("ba9_pin", "--verify", "not-a-pin")

    def changed(*_):
        calls.append("unstable")
        return dict(published=len(calls))

    monkeypatch.setattr(ba, "suite_report", changed)
    invoke("ba9_drift", "--verify", pin)
    monkeypatch.setattr(ba, "suite_report", lambda *_: dict(published=0))
    invoke("ba9_output", "--verify", pin)
    assert out.read_bytes() == raw

    def stop(*_):
        raise KeyError(MARKER)

    monkeypatch.setattr(ba, "suite_report", stop)
    other = root / "ba9r-fail.json"
    invoke("ba9_failed", path=other)
    assert not other.exists()


@pytest.mark.parametrize(
    "post,risk", [(True, "unsupported_effect"), (False, "history_only")]
)
def test_unverified_attempt_without_admission_still_has_a_tr1_veto(post, risk):
    batch = toy.bank()
    key = next(iter(batch[0]))
    row = trial(batch, key, "on_on", "off", secondary=True, start=10 * F)
    row.update(
        admitted=False,
        path="PATH_TYPE_REJECTED",
        reason="unverified_multi_rate_wake",
        multi_rate_gate="missing_verifier",
        confirmed=False,
    )
    if post:
        row["receipts"] = []
    else:
        row["posts"] = []
        row["receipts"][0]["effects"] = []
        row["transition"]["after"] = row["transition"]["before"].copy()
    report = ba.sv.score.summarize(*batch, initial="on_on", profile=(4, None))
    marks, totals = score.observe(
        batch[0][key], batch[1][key], batch[3], report["cases"][key]
    )
    assert totals["unverified_contact"] == 1 and "admission_without_gate" not in marks
    assert risk in marks.intersection(ba.sv.score.RISKS)
