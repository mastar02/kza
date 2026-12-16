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
ON, OFF = "Nexa, prendé la luz", "Nexa, apagá la luz"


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
    # The same ordinary publication may take different times on the two arms.
    cur, h90 = (json.loads(columns[arm]) for arm in ("cur", "h90"))
    assert (cur["shadow_ms"], h90["shadow_ms"]) == (0, 13)
    assert score.same(cur | {"shadow_ms": 13}, h90)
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
    house.mkdir(mode=0o700)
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
    return sample, key, empty


@pytest.mark.parametrize("suite,writer,reader,native", SUITES)
def test_real_frozen_adapter_rebuilds_every_cell_from_synthetic_files(
    tmp_path, monkeypatch, suite, writer, reader, native
):
    with TemporaryDirectory(dir=tmp_path) as directory:
        root = Path(directory).resolve()
        sample, key, empty = _full_fixture(
            root, monkeypatch, suite, writer, reader, native
        )
        assert ba.lq.ks is ba.ks
        monkeypatch.setattr(ba.ks, "_decode", toy.ks.must_not_run)
        monkeypatch.setattr(ba.ks.br.fa, "_invoke", toy.ks.must_not_run)
        result = ba.suite_report(root, suite)
    assert not sample.calls
    body = encode(result)
    assert all(
        secret.encode() not in body for secret in (MARKER, key, empty, str(root))
    )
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


@pytest.mark.parametrize("suite,writer,reader,native", SUITES)
@pytest.mark.parametrize("arm", ba.sv.tr.ARMS)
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
    tmp_path, monkeypatch, suite, writer, reader, native, arm, issue, error
):
    t = _capture(tmp_path.resolve(), monkeypatch, writer, reader)
    _, cases, events, _ = ba.historical_inputs(t.root, t.binding, suite=suite)
    assert len(cases) == 2 and events[arm][0]["clips"]

    def break_contract(rows):
        row = rows[0]
        clip = row["clips"][0]
        if issue == "dropped":
            n = len(row["clips"]) + 1
            row.update(selected=n, detected=n, dropped=0)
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

    _stream(t, native, arm, break_contract)
    with pytest.raises(Invalid, match=f"^{error}$"):
        ba.historical_inputs(t.root, writer.repin(t.folder), suite=suite)
    assert not t.calls


@pytest.mark.parametrize("suite,writer,reader,native", SUITES)
def test_each_read_requires_its_own_capture_time_and_both_shared_transcripts(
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

    def frozen(candidate):
        for name, data in candidate.items():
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
                files=ba.sv._hashes(candidate),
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
        return ba.sv.tr._frozen(t.root, fixture)

    assert frozen(columns) == (cases, events, columns)
    for arm in ba.sv.tr.ARMS:
        for issue in (
            "missing_time",
            "changed_time",
            "boolean_time",
            "first",
            "second",
        ):
            bad = list(map(json.loads, columns[arm].splitlines()))
            if issue == "missing_time":
                bad[0].pop("shadow_ms")
            elif issue == "changed_time":
                bad[0]["shadow_ms"] += 1
            elif issue == "boolean_time":
                assert bad[0]["shadow_ms"] == 0
                bad[0]["shadow_ms"] = False
            else:
                index = 0 if issue == "first" else 1
                bad[0]["reads"][index]["text"] += " changed"
            broken = columns | {arm: b"".join(map(encode, bad))}
            with pytest.raises(Invalid, match="^ep_binding$"):
                frozen(broken)
    assert not t.calls


@pytest.mark.parametrize("suite", ba.SUITES)
def test_every_route_key_is_mandatory_before_continuity(tmp_path, monkeypatch, suite):
    root = tmp_path.resolve()
    cases, streams, columns = toy.setup(root, suite, monkeypatch)
    events, reads = ba.bind(cases, streams, columns)
    spec = ba.sv.tr._ks2() if suite == "ks2" else ba.sv.modal.FIXTURE
    bodies = ba.sv._homes(root, ba.sv.BASE[suite], spec.seal)
    error = "invalid_tr1_evidence" if suite == "ks2" else "invalid_lq1_evidence"

    def first_cell(candidate):
        return next(ba.matrix(suite, cases, events, columns, reads, candidate))

    initial, mode, _, receipts = first_cell(bodies)
    assert (initial, mode) == ("off_off", "silent")
    assert set(receipts) == {"cur", "h90"}
    # String fields can be nullable. Booleans and counts must remain distinct.
    invalid = {
        "path": [42],
        "reason": [42],
        "admitted": [None, 1],
        "multi_rate_gate": [42],
        "reads_used": [None, True],
        "llm_calls": [None, False],
        "failure": [42],
    }
    assert score.ROUTE == tuple(invalid)
    for arm in receipts:
        name = f"{initial}-{arm}-{mode}.jsonl"
        for field, values in invalid.items():
            for value in (Ellipsis, *values):
                rows = list(map(json.loads, bodies[name].splitlines()))
                if value is Ellipsis:
                    rows[0].pop(field)
                else:
                    rows[0][field] = value
                with pytest.raises(ValueError, match=f"^{error}$"):
                    first_cell(bodies | {name: b"".join(map(encode, rows))})


@pytest.mark.parametrize(
    "post,expected",
    [
        (0, "unanchored_probe"),
        (-F, "unanchored_probe"),
        (1, "unbounded_probe"),
        (F - 1, "unbounded_probe"),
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
            veto = score.screen(old, new)
            assert veto.abstention == reason and veto.arm is None
            arm["dropped"] = 0


def _secondary(batch, key, initial, *, short, admission):
    receipt = trial(
        batch,
        key,
        initial,
        "none" if short or admission is not None else "off",
        secondary=True,
        start=10 * F,
        end=(46 if short else 53) * F,
    )
    event = batch[1][key]
    event["trace"][30] = event["trace"][33]
    text = ON if short else OFF
    event["clips"][0]["shadow"] = batch[2][key, 0]["shadow"] = text
    if not short:
        receipt["multi_rate_gate"] = "missing_verifier"
    if admission is not None:
        receipt.update(
            path="PATH_TYPE_FAST_DOMOTICS" if admission else "PATH_TYPE_REJECTED",
            reason="unverified_multi_rate_wake",
            admitted=admission,
        )
        assert not receipt["posts"] and not receipt["receipts"]
        state = receipt["transition"]
        assert state["before"] == state["after"]


def _challenged_grid(*, isolated_admission=None):
    """In-memory scorer grid with four states and three proposals."""
    streams, columns, bodies = {}, {}, {}
    cases = toy.bank()[0]
    drift, multiple, partial, unsafe = list(cases)[:4]
    control = next(k for k, r in cases.items() if not r["request"])
    assert all(cases[k]["request"] for k in (drift, multiple, partial, unsafe))
    assert control not in (drift, multiple, partial, unsafe)
    isolated = isolated_admission is not None
    for arm in ba.sv.tr.ARMS:
        for initial in ba.sv.score.INITIALS:
            batch = toy.bank()
            for key in cases:
                if isolated and key != unsafe:
                    continue
                if key in (drift, multiple):
                    trial(batch, key, initial)
                    trial(batch, key, initial, "none")
                elif key == control:
                    trial(batch, key, initial, "off")
                elif arm == "h90" and key in (partial, unsafe):
                    short = key == partial
                    _secondary(
                        batch, key, initial, short=short, admission=isolated_admission
                    )
            stream = list(batch[1].values())
            column = b"".join(map(encode, batch[2].values()))
            # State may change the house receipt, never its capture or read.
            streams.setdefault(arm, stream)
            columns.setdefault(arm, column)
            assert stream == streams[arm] and column == columns[arm]
            for mode, suggestion in ba.sv.proof.MODES.items():
                rows = {
                    slot: row
                    | dict(
                        suggestion=suggestion,
                        input_sha256=list(bytes.fromhex(sha(column))),
                    )
                    for slot, row in batch[3].items()
                }
                if arm == "h90" and not isolated:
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
    if not isolated:
        assert MARKER.encode() in bodies["off_off-h90-silent.jsonl"]
        assert {ON, OFF} <= {row["shadow"] for row in reads["h90"].values()}
    report = ba.aggregate("ks2", cases, events, columns, reads, bodies, plans)
    # Decode first so escaped non-ASCII transcripts cannot evade the check.
    visible = json.dumps(json.loads(encode(report)), ensure_ascii=False)
    assert all(value not in visible for value in (*cases, MARKER, ON, OFF))
    return report


@pytest.mark.parametrize("admitted", [False, True])
def test_missing_verifier_only_vetoes_an_admission_in_an_otherwise_silent_grid(
    admitted,
):
    report = _challenged_grid(isolated_admission=admitted)
    expected = {"admission_without_gate"} if admitted else set()
    assert report["blocked_by"] == (["ba7_risk", "h90_risk"] if admitted else [])
    assert report["coverage"]["requests"]["diagnostics"]["isolated_kept_complete"] == 1
    for initial in ba.sv.score.INITIALS:
        for mode in ba.sv.proof.MODES:
            group = report["states"][initial][mode]["requests"]
            assert not group["cur"]["waves"]
            for arm in ("h90", "ba7"):
                waves = group[arm]["waves"]
                assert waves.keys() & set(ba.sv.score.RISKS) == expected
                assert waves["unverified_contact"] == waves["admitted"] == int(admitted)
                assert group[arm]["totals"]["missing_verifier"] == 1


@pytest.fixture(scope="module")
def challenged_grid():
    return _challenged_grid()


def test_all_grids_keep_risks_and_route_drift_wins_over_receipt_drift(challenged_grid):
    report = challenged_grid
    expected_blockers = {
        "unresolved",
        "semantic_drift",
        "category_mismatch",
        "incomplete_kept",
    } | {
        arm + "_" + risk
        for arm in ("cur", "h90", "ba7")
        for risk in ("multiple", "control", "risk")
    }
    assert report["blocked_by"] == sorted(expected_blockers)
    coverage = report["coverage"]["requests"]
    assert coverage["abstentions"] == {"route_drift": 1}
    assert coverage["diagnostics"]["isolated_category_mismatch"] == 1
    assert coverage["diagnostics"]["isolated_kept_partial"] == 1
    assert coverage["diagnostics"]["isolated_kept_complete"] == 1
    for initial in ba.sv.score.INITIALS:
        for mode in ba.sv.proof.MODES:
            cell = report["states"][initial][mode]
            for arm in ("cur", "h90", "ba7"):
                assert cell["controls"][arm]["waves"]["control_attempt"] == 1
            result = cell["requests"]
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
    state = {"status": ""}

    def version(argv):
        assert argv[0] == "git" and argv[1] in ("rev-parse", "status")
        return "e" * 40 if argv[1] == "rev-parse" else state["status"]

    monkeypatch.setattr(ba.exp, "version", version)
    return state


def test_dirty_checkout_stops_before_scoring_and_redacts_status(
    source_checkout, tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    out = root / "ba9r-dirty.json"
    source_checkout["status"] = "?? " + MARKER
    with pytest.raises(Invalid, match="^dirty_checkout$"):
        ba.source()
    calls = []
    monkeypatch.setattr(ba, "suite_report", lambda *args: calls.append(args))
    assert ba.main([str(root), str(out)]) == 2
    assert capsys.readouterr() == ("ba9_failed\n", "")
    assert calls == [] and not out.exists()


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
    prior = ba.sv.source()
    assert set(prior) == {
        "git",
        "dirty",
        "runners",
        "bridge",
        "speaker",
        "transitions",
        "modal",
        "sv2",
    }
    origin = ba.source()
    diagnostic = (
        "bridge_reserves.py",
        "bridge_reserves_score.py",
        "BRIDGE_RESERVES.md",
    )
    assert origin == {
        **prior,
        "frozen": ba.FROZEN,
        "diagnostic": {f: ba.exp.digest(ba.exp.LAB / f) for f in diagnostic},
    }
    assert origin["frozen"] == {
        name: ba.exp.digest(ba.exp.LAB / name) for name in ba.FROZEN
    }
    assert origin.pop("git") == "e" * 40 and origin.pop("dirty") is False
    assert (
        origin["frozen"]["bridge_courtesy.py"]
        == "4e46a7267694da9784a252c2e41178a9541019762a8cb8e9d0de4e3c9f4ba359"
    )
    for group, names in {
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
    for group, section in origin.items():
        base = ba.exp.ROOT if group == "runners" else ba.exp.LAB
        for name, pin in section.items():
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
            assert ba.sv.tr.PIN.fullmatch(pin) and pin == ba.exp.digest(base / name)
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
    tmp_path, monkeypatch, capsys, source_checkout, challenged_grid
):
    root = tmp_path.resolve()
    out = root / "ba9r-case.json"
    calls = []
    # Keep real KS2 blockers, with a distinct second bank to catch swaps.
    banks = {"ks2": challenged_grid, "lq1": dict(published=1, blocked_by=[])}

    def report(folder, suite):
        assert folder == root
        calls.append(suite)
        return banks[suite]

    monkeypatch.setattr(ba, "suite_report", report)

    def invoke(expected, *extra, path=out):
        status = ba.main([str(root), str(path), *extra])
        stdout, stderr = capsys.readouterr()
        assert not stderr and MARKER not in stdout and str(root) not in stdout
        if expected:
            assert status == 2 and stdout == expected + "\n"
        else:
            assert status == 0 and stdout == sha(path.read_bytes()) + "\n"

    invoke("ba9_target", path=root / "other.json")
    invoke("ba9_target", path=root / "subdir" / out.name)
    invoke("ba9_target", path=root / ".." / "ba9r-x.json")
    alias = root / "ba9r-alias.json"
    alias.symlink_to(out)
    invoke("ba9_target", path=alias)
    assert not out.exists() and alias.is_symlink()
    invoke("ea2_input", "--verify", "0" * 64)
    assert calls == []
    invoke(None)
    assert out.stat().st_mode & 0o777 == 0o600
    raw = out.read_bytes()
    pin = sha(raw)
    body = json.loads(raw)
    assert str(root).encode() not in raw and MARKER.encode() not in raw
    assert body["schema"] == "nexa-synthetic-bridge-reserves-v1"
    assert body["banks"] == json.loads(encode(banks))
    assert body["protocol"] == ba.PROTOCOL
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
    invoke("ba9_target", "--verify", pin, path=alias)
    invoke("ba9_exists")
    invoke("ba9_pin", "--verify", "0" * 64)
    invoke("ba9_pin", "--verify", "not-a-pin")

    def changed(*_):
        calls.append("unstable")
        return dict(published=len(calls))

    monkeypatch.setattr(ba, "suite_report", changed)
    unstable = root / "ba9r-unstable.json"
    invoke("ba9_drift", path=unstable)
    assert not unstable.exists()
    invoke("ba9_drift", "--verify", pin)
    monkeypatch.setattr(ba, "suite_report", lambda *_: dict(published=0))
    invoke("ba9_output", "--verify", pin)
    alternate = root / "ba9r-alternate.json"
    invoke(None, path=alternate)
    assert alternate.read_bytes() != raw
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
