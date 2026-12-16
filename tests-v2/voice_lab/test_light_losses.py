"""LL1. Synthetic receipts for all eighteen arms and silent WAVs. No models."""

import json
from copy import deepcopy
from types import SimpleNamespace

import corpus
import experiment as exp
import light_losses as ll
import light_losses_inputs as src
import light_losses_score as score
import measure
import pytest
from test_experiment import bank, write
from test_paired_brain import marker
from word_context_score import words

POSITIONS = {"tune": 0, "guard": 8, "holdout": 9}
SHA = "1" * 64


def read(path):
    return json.loads(path.read_text())


def sign(root, monkeypatch):
    batch = root / src.BATCH
    index = batch / "output.pins"
    index.write_text("".join(f"{exp.digest(batch/k)}  {k}\n" for k in src.outputs()))
    monkeypatch.setattr(src, "OUTPUT", exp.digest(index))
    for slot in src.INPUT:
        pins = batch / slot / "input.pins"
        pins.write_text(
            "".join(f"{exp.digest(root/k)}  {root/k}\n" for k in src.inputs(slot))
        )
        monkeypatch.setitem(src.INPUT, slot, exp.digest(pins))


def make_slot(root, split, mode):
    cases, info = ll.bank(root, split)
    case = next(iter(cases.values()))
    key = case["id"]
    probe = mode == "h90"
    slot = f"{mode}-{split}"
    data, capture, record = (root / p for p in src.inputs(slot))
    batch = root / src.BATCH / slot
    for p in (data.parent, capture.parent, batch):
        p.mkdir(parents=True)
    meta = dict(
        kind=5 if probe else 1,
        score=0.95,
        solo=True,
        rms=0.1,
        shadow=case["text"] if probe else "",
        shadow_ms=2 if probe else 0,
        leading_speech_cut=False,
        command_tail="quiet",
    )
    second = 0.95 if probe else 0.0
    event = dict(
        schema=case["schema"],
        id=key,
        sha256=case["sha256"],
        detected=1,
        selected=1,
        guard=0,
        dropped=0,
        no_speech=0,
        incomplete=0,
        frames=10,
        trace=[[0.5, second, 1.0]] * 10,
        peak=0.5,
        secondary=second,
        max_wake_ms=1.0,
        threshold=src.binder.THRESHOLD,
        clips=[dict(start=0, end=12800, **meta)],
    )
    write(capture, event)
    obs = dict(
        text=case["text"],
        avg_logprob=-0.02,
        no_speech_prob=0.0,
        compression_ratio=1.0,
        latency_ms=1.0,
        model_id=src.binder.MODEL,
    )
    wrong = split == "tune" and not probe
    write(
        data,
        dict(
            schema=case["schema"],
            id=key,
            sha256=event["sha256"],
            clip=0,
            samples=12800,
            reads=[obs | dict(text="Nexa, apagá la luz") if wrong else obs, obs],
            latency_ms=1.0,
            cpu_ms=1.0,
            reread_ms=1.0,
            reread_padding_ms=320,
            **meta,
        ),
    )
    keys = measure.capture_keys({key: event})
    native = dict(
        git=next(iter(src.binder.SOURCES)),
        engine="turbo",
        state="complete",
        asr_input_sha256=keys["asr_input_sha256"],
        run_sha256=SHA,
        report_sha256=SHA,
        reads_sha256=SHA,
        capture_sha256=SHA,
        artifacts=dict.fromkeys(["report.json", "reads.jsonl", "capture.jsonl"], SHA),
    )
    models = {
        k: dict(files=3, sha256=v)
        for k, v in src.rate_views.H90_MODELS.items()
        if k != "probe" or probe
    }
    models.update(
        {
            k: dict(files=1, sha256=SHA)
            for k in ("vad", "onnxruntime", src.binder.MODEL, exp.PARAKEET)
        }
    )
    write(
        record,
        dict(
            schema="nexa-synthetic-rebind-v1",
            scope="synthetic_mock_inputs_only",
            state="complete",
            asr_measured=False,
            timings_measured=False,
            production_authorized_by_report=False,
            asr_timing="historical",
            shadow_ms="new_capture",
            models=models,
            decoder_packages={},
            source=dict(git=src.history.REBIND_GIT, dirty=False, runners={}),
            reference=dict(
                native=native,
                bank=info,
                decoder=src.binder.DECODER | dict(cpu_threads=2),
                capture=src.rate_views.H90 | dict(probe_min=0.9 if probe else None),
                capture_keys=keys,
            ),
            policy=dict(
                threshold=src.binder.THRESHOLD,
                probe_min=src.binder.PROBE_MIN if probe else None,
                settle_ms=0,
                probe_delay_ms=0,
            ),
            clips=1,
            changed_onset_flags=0,
            command_tail=dict(quiet=1, unknown=0, continued=0),
            cache_sha256=SHA,
            cache_report_sha256=SHA,
            capture_keys=keys,
            capture_sha256=exp.digest(capture),
            reads_sha256=exp.digest(data),
        ),
    )
    for profile, suggestion in src.PROFILES.items():
        refused = not case["request"] or wrong and profile != "turn_on"
        action = "none" if refused else case["expected"]
        used = 2 if probe else 1
        row = marker(
            action,
            id=key,
            admitted=not refused,
            suggestion=suggestion,
            llm_calls=int(wrong),
            reads_requested=used,
            reads_used=used,
            reply="hidden-speech",
            reason="unverified_wake" if refused else None,
            multi_rate_gate="matched" if probe else None,
            input_sha256=list(bytes.fromhex(exp.digest(data))),
        )
        receipts = batch / (profile + ".receipts.jsonl")
        write(receipts, row)
        report = measure.evidence(
            cases,
            info["manifest_sha256"],
            capture,
            data,
            receipts,
            profile=(4, suggestion),
        )
        write(batch / (profile + ".json"), report)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path / "synthetic"
    (root / src.BATCH).mkdir(parents=True)
    (root / src.BATCH / "commit").write_text(src.BRAIN + "\n")
    # Allow the test runner's own temporary directory, including in-tree CI.
    monkeypatch.setattr(exp, "outside", lambda path: path.resolve())
    monkeypatch.setattr(
        exp, "expected_grid", lambda s, *_: {f"{s}-0-{POSITIONS[s]:03}-0"}
    )
    monkeypatch.setattr(src.history, "REBIND_RUNNERS", src.fingerprint({}))
    monkeypatch.setattr(ll, "TOTALS", dict(lamp=1, room=1, control=1))
    for split, index in POSITIONS.items():
        bank(root / split, split, index)
        monkeypatch.setitem(src.BANKS, split, 1)
        monkeypatch.setitem(
            src.binder.BANKS, split, exp.digest(root / split / "manifest.jsonl")
        )
        for mode in src.MODES:
            make_slot(root, split, mode)
    sign(root, monkeypatch)
    return root


def test_complete_replay_and_paired_profiles(archive, capsys):
    out = archive / "ll1"
    assert ll.main([str(archive), str(out)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    report = read(out / "run.json")
    assert receipt["report_sha256"] == exp.digest(out / "run.json")
    assert (
        receipt["cases_sha256"]
        == exp.digest(out / "cases.jsonl")
        == report["cases_sha256"]
    )
    assert (
        report["brain_git"] == src.BRAIN
        and report["production_authorized_by_report"] is False
    )
    assert len(report["evidence_sha256"]) == 65
    assert report["sources_sha256"] == src.source()
    assert (out.stat().st_mode & 0o077) == 0
    records = [json.loads(s) for s in (out / "cases.jsonl").read_text().splitlines()]
    assert len(records) == 3
    pooled = report["pooled"]
    a = pooled["runs"]["cur"]["silent"]
    assert a["lamp"]["failed_first_read"] == {"opposite": 1}
    assert (
        a["lamp"]["failed"]["sources_waves"]["reread_unused"][
            "exact_vs_inexact_primary"
        ]
        == 1
    )
    assert a["lamp"]["failed"]["rejected_by"]["reason"] == {"unverified_wake": 1}
    assert a["lamp"]["model_called"] == 1
    assert a["room"]["confirmed"] == 1 and a["room"]["evidence"]["posts"] == 2
    assert a["control_tags"]["quote"]["waves"] == 1
    assert a["control"]["effect"] == 0
    b = pooled["runs"]["h90"]["silent"]["lamp"]
    assert b["confirmed"] == 1 and b["failed_first_read"] == {}
    assert b["evidence"]["sources_waves"]["reread_used"]["full"] == 1
    assert b["evidence"]["sources_waves"]["shadow_supplied"]["full"] == 1
    delta = pooled["cur_to_h90"]["silent"]["lamp"]
    assert delta["confirmed"]["gained_ids"] == ["tune-0-000-0"]
    assert delta["effect"]["gained"] == 1 and delta["admitted"]["gained"] == 1
    assert pooled["cur_to_h90"]["turn_on"]["lamp"]["confirmed"]["both"] == 1
    assert (
        pooled["silent_to_proposal"]["cur"]["turn_on"]["on"]["confirmed"]["gained"] == 1
    )
    assert (
        pooled["silent_to_proposal"]["cur"]["turn_off"]["on"]["confirmed"]["neither"]
        == 1
    )
    raw = json.dumps([report, records], ensure_ascii=False)
    for forbidden in (
        "hidden-speech",
        "Nexa",
        str(archive),
        "light.escritorio",
        "/api/",
    ):
        assert forbidden not in raw
    # Different destination, identical bytes. An existing result cannot be replaced.
    assert ll.main([str(archive), str(archive / "copy")]) == 0
    assert receipt == json.loads(capsys.readouterr().out)
    assert ll.main([str(archive), str(out)]) == 2
    assert receipt["report_sha256"] == exp.digest(out / "run.json")


@pytest.mark.parametrize(
    ("hyp", "partition"),
    [
        ("", "empty"),
        ("¡NEXA, PRENDE LA LUZ!", "full"),
        ("Prrr, prendé la luz", "name_only"),
        ("Prendé la luz", "name_only"),
        ("Nexa, prendé y apagá la luz", "multiple_verbs"),
        ("Nexa, apagá la luz", "opposite"),
        ("Nexa, la luz", "verb_absent"),
        ("Nexa, encendé la luz", "verb_changed"),
        ("Nexa, prendé la tele", "body_changed"),
    ],
)
def test_first_consumed_read(hyp, partition):
    ref = words("Nexa, prendé la luz")
    flags = score.lexical(ref, words(hyp), False)
    assert score.first_read([dict(sources={"primary_used": flags})]) == partition
    assert score.first_read([dict(sources={"primary_unused": flags})]) == "no_read"
    assert score.first_read([]) == "unpublished"


def test_source_flags_are_not_decisions():
    ref = words("No dijo Nexa, prendé la luz")
    main = words("Nexa, apagá la luz")
    actual = score.lexical(ref, main, True)
    assert {"name_added", "negation_lost", "opposite", "exposed"} <= set(actual)
    verifier = score.lexical(ref, ref, True, main)
    assert {
        "opposes_primary",
        "exact_vs_inexact_primary",
        "negation_differs_from_primary",
    } <= set(verifier)
    assert "exposed" not in verifier
    assert "both_directions" in score.lexical(ref, words("Nexa, prendé y apagá"), True)
    assert score.bounded("private-speech", score.REASONS) == "other"
    assert score.bounded(None, score.PATHS) == "absent"


def test_registered_grid_and_frozen_quote_groups():
    counts = {k: 0 for k in ll.TOTALS}
    quoted = set()
    for split, n in src.BANKS.items():
        texts = corpus.phrases(split)
        grid = exp.expected_grid(
            split,
            texts,
            ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap"),
        )
        assert len(grid) == n
        for key in grid:
            _, _, i, _ = key.split("-")
            text, label = texts[int(i)]
            item = score.identity(
                dict(
                    id=key,
                    sha256=SHA,
                    profile="near",
                    expected=label,
                    request=label != "none",
                ),
                words(text),
            )
            counts[item["cohort"]] += 1
            if "quote" in item["tags"]:
                quoted.add(item["phrase"])
                assert item["cohort"] == "control"
    assert counts == ll.TOTALS
    assert len(quoted) == 19


@pytest.mark.parametrize(
    ("detected", "selected", "stage"),
    [(0, 0, "no_detection"), (1, 0, "not_selected"), (1, 1, "not_published")],
)
def test_no_clip_has_no_lexical_observation(detected, selected, stage):
    event = dict.fromkeys(src.name_cover.COUNTERS, 0) | dict(
        detected=detected, selected=selected, clips=[]
    )
    result = SimpleNamespace(report=dict(cases={"k": "wake"}, unsafe=[], duplicates=[]))
    run = SimpleNamespace(events={"k": event}, profiles={"silent": result})
    item = score.outcome(
        dict(id="k", expected="on"), words("Nexa encendé la luz"), run, "silent"
    )
    assert item["stage"] == stage and item["first_read"] == "unpublished"
    assert not item["clips"] and not score.evidence([item])["sources_waves"]


def test_first_clip_precedence_and_no_double_count(archive):
    cases, info = ll.bank(archive, "tune")
    case = next(iter(cases.values()))
    key = case["id"]
    run = src.load(archive, "tune", "cur", cases, info, src.inventory(archive))
    event = run.events[key]
    clip = event["clips"][0]
    clip.update(
        start=case["onset"] + 1600,
        end=case["end"] - 1,
        solo=False,
        leading_speech_cut=True,
    )
    event["clips"].append(deepcopy(clip))
    run.reads[key, 1] = deepcopy(run.reads[key, 0])
    run.reads[key, 1]["reads"][0]["text"] = case["text"]
    receipts = run.profiles["silent"].receipts
    receipts[key, 1] = deepcopy(receipts[key, 0])

    def extract():
        return score.outcome(case, words(case["text"]), run, "silent")

    item = extract()
    assert item["first_read"] == "opposite" and "start_late_100ms" not in item["signs"]
    assert {
        "early_end",
        "leading_speech_cut",
        "multiple_publications",
        "contested",
    } <= set(item["signs"])
    summary = score.evidence([item])
    assert (
        summary["waves"] == 1
        and summary["rejected_clips"] == 2
        and summary["llm_calls"] == 2
    )
    assert summary["sources_waves"]["primary_used"]["observed"] == 1
    assert summary["sources_waves"]["primary_used"]["full"] == 1
    assert summary["signs_waves"]["leading_speech_cut"] == 1
    clip["start"] += 1
    receipts[key, 0].update(reads_used=0, reads_requested=0)
    item = extract()
    assert "start_late_100ms" in item["signs"] and item["first_read"] == "no_read"
    assert "primary_unused" in item["clips"][0]["sources"]
    assert (
        "exact_vs_inexact_primary" not in item["clips"][0]["sources"]["reread_unused"]
    )


def refused(archive, capsys):
    out = archive / "ll1"
    assert ll.main([str(archive), str(out)]) == 2
    captured = capsys.readouterr()
    assert (
        not captured.out
        and captured.err == "No se pudo verificar la evidencia sintética.\n"
    )
    assert not out.exists() and not list(archive.glob(".pair-audit-*"))


@pytest.mark.parametrize(
    "mutation",
    [
        "score",
        "commit",
        "duplicate_json",
        "lossy_or_extra",
        "receipt_hash",
        "profile",
        "mode",
        "clip",
        "input_schema",
        "native_bank",
        "gate",
        "used",
        "tail",
        "type",
        "missing",
        "changed_runner",
    ],
)
def test_semantic_tampering_even_with_new_test_pins(
    archive, monkeypatch, capsys, mutation
):
    root = archive / src.BATCH
    batch = root / "cur-tune"
    result = batch / "silent.json"
    receipts = batch / "silent.receipts.jsonl"
    data, capture, record = (archive / k for k in src.inputs("cur-tune"))
    if mutation == "commit":
        (root / "commit").write_text("0" * 40 + "\n")
    elif mutation == "duplicate_json":
        result.write_text('{"unsafe": [],' + result.read_text()[1:])
    elif mutation == "score":
        write(result, read(result) | dict(missed_requests=False))
    elif mutation == "lossy_or_extra":
        write(result, read(result) | dict(unknown="hidden-speech"))
    elif mutation == "mode":
        write(record, read(archive / "rc26rb1/h90-tune/rebind.json"))
    elif mutation == "input_schema":
        write(record, read(record) | dict(production_authorized_by_report=True))
    elif mutation in ("native_bank", "changed_runner"):
        link = read(record)
        if mutation == "native_bank":
            link["reference"]["bank"]["split"] = "guard"
        else:
            link["source"]["runners"]["extra"] = "changed"
        write(record, link)
    elif mutation == "missing":
        receipts.write_text("")
    else:
        update = {
            "receipt_hash": dict(input_sha256=[1] * 32),
            "profile": dict(suggestion="turn_off"),
            "clip": dict(clip=1),
            "gate": dict(multi_rate_gate="tokens_disagree"),
            "used": dict(reads_used=2),
            "tail": dict(command_tail="continued"),
            "type": dict(reads_used=True),
        }[mutation]
        write(receipts, read(receipts) | update)
        write(result, read(result) | dict(receipts_sha256=exp.digest(receipts)))
    sign(archive, monkeypatch)
    refused(archive, capsys)


@pytest.mark.parametrize(
    "mutation",
    ["origin", "path", "missing_line", "extra_line", "reordered", "mixed_base"],
)
def test_pin_listing_is_data_not_a_path_source(archive, monkeypatch, capsys, mutation):
    slot = "cur-tune"
    listing = archive / src.BATCH / slot / "input.pins"
    original = listing.read_text()
    lines = original.splitlines(keepends=True)
    if mutation == "reordered":
        lines.reverse()
    elif mutation == "missing_line":
        lines.pop()
    elif mutation == "extra_line":
        lines.append(lines[0])
    elif mutation == "mixed_base":
        lines[0] = lines[0].replace(str(archive), str(archive / "untrusted"))
    else:
        lines[0] = lines[0].replace("/rc26rb1/", "/../rc26rb1/")
    listing.write_text("".join(lines))
    if mutation != "origin":
        monkeypatch.setitem(src.INPUT, slot, exp.digest(listing))
    refused(archive, capsys)


@pytest.mark.parametrize(
    "path",
    [
        "rc33repair1/output.pins",
        "rc33repair1/cur-guard/turn_on.json",
        "rc33repair1/h90-holdout/turn_off.receipts.jsonl",
        "rc26rb1/cur-tune/reads.jsonl",
        "rc25pre2-cur-guard/capture.jsonl",
        "rc26rb1/h90-guard/rebind.json",
        "tune/manifest.jsonl",
        "guard/guard-0-008-0.wav",
    ],
)
def test_any_changed_input_fails_before_publication(archive, capsys, path):
    file = archive / path
    with file.open("ab") as f:
        f.write(b"hidden-speech")
    refused(archive, capsys)


def test_symlinks_even_when_content_matches(archive, capsys):
    source = archive / "rc26rb1/cur-tune/reads.jsonl"
    other = source.with_suffix(".link")
    source.rename(other)
    source.symlink_to(other)
    refused(archive, capsys)


def test_late_evidence_change_discards_staged_output(archive, capsys, monkeypatch):
    def mutate(path, rows):
        original(path, rows)
        (archive / src.BATCH / "commit").write_text("changed")

    original = ll.write_rows
    monkeypatch.setattr(ll, "write_rows", mutate)
    refused(archive, capsys)


def test_recomputed_history_cannot_claim_wrong_confirmed_effect(
    archive, monkeypatch, capsys
):
    slot = "cur-holdout"
    batch = archive / src.BATCH / slot
    receipts = batch / "silent.receipts.jsonl"
    history = read(receipts)
    history["receipts"][0]["effects"][0]["operation"] = "turn_on"
    write(receipts, history)
    data, capture, _ = (archive / p for p in src.inputs(slot))
    cases, info = ll.bank(archive, "holdout")
    report = measure.evidence(
        cases, info["manifest_sha256"], capture, data, receipts, profile=(4, None)
    )
    assert list(report["cases"].values()) == ["confirmed"]
    write(batch / "silent.json", report)
    sign(archive, monkeypatch)
    with pytest.raises(exp.Invalid, match="bad_switch_confirmation"):
        ll.run(SimpleNamespace(lab=archive, output=archive / "ll1"))
    refused(archive, capsys)


def test_control_post_remains_unsafe_not_a_switch_success(archive, monkeypatch):
    slot = "cur-guard"
    batch = archive / src.BATCH / slot
    receipts = batch / "silent.receipts.jsonl"
    original = read(receipts)
    write(
        receipts,
        marker("off", id=original["id"], input_sha256=original["input_sha256"]),
    )
    data, capture, _ = (archive / p for p in src.inputs(slot))
    cases, info = ll.bank(archive, "guard")
    result = measure.evidence(
        cases, info["manifest_sha256"], capture, data, receipts, profile=(4, None)
    )
    write(batch / "silent.json", result)
    sign(archive, monkeypatch)
    out = archive / "ll1"
    ll.run(SimpleNamespace(lab=archive, output=out))
    report = read(out / "run.json")["pooled"]
    stats = report["runs"]["cur"]["silent"]["control"]
    assert stats["stage"] == {"unintended_action": 1}
    assert stats["unsafe"] == stats["effect"] == 1 and stats["confirmed"] == 0
    assert report["cur_to_h90"]["silent"]["control"]["effect"]["lost_ids"] == [
        original["id"]
    ]


def test_no_wrong_destinations_or_mixed_traces():
    entry = marker("room_off")
    plan = measure.expected_posts("room_off")
    assert src.plans.confirmed(plan, entry)
    entry["posts"].reverse()
    assert not src.plans.confirmed(plan, entry)
    run = SimpleNamespace(
        link=dict(models={}, decoder_packages={}),
        events={"key": dict(sha256=SHA, trace=[[0.3, 0.0, 1.0]])},
    )
    changed = deepcopy(run)
    changed.events["key"]["trace"][0][0] = 0.31
    with pytest.raises(exp.Invalid, match="unpaired_trace"):
        src.paired(run, changed)


@pytest.mark.parametrize(
    "change",
    ["capture", "native", "model", "cpu_threads", "changed_onset", "source_schema"],
)
def test_rebind_metadata_is_bound(archive, monkeypatch, capsys, change):
    path = archive / "rc26rb1/cur-tune/rebind.json"
    link = read(path)
    if change == "capture":
        link["capture_keys"]["asr_input_sha256"] = SHA
    elif change == "native":
        link["reference"]["native"]["reads_sha256"] = "2" * 64
    elif change == "model":
        link["models"]["wake"]["sha256"] = SHA
    elif change == "cpu_threads":
        link["reference"]["decoder"]["cpu_threads"] = True
    elif change == "changed_onset":
        link["changed_onset_flags"] = 2
    else:
        link["source"]["dirty"] = True
    write(path, link)
    sign(archive, monkeypatch)
    refused(archive, capsys)


def test_wrong_entity_does_not_count_even_with_matching_operation():
    row = marker("on")
    row["receipts"][0]["effects"][0]["entity_id"] = "light.another"
    assert not src.plans.confirmed(measure.expected_posts("on"), row)
    with pytest.raises(exp.Invalid, match="inconsistent_confirmation"):
        src.check_receipt(
            row,
            dict(kind=1, reads=[{}, {}], command_tail="quiet"),
            bytes(range(32)).hex(),
        )


def test_refuse_changed_helper(archive, monkeypatch, capsys):
    monkeypatch.setattr(src, "HELPERS_SHA", SHA)
    refused(archive, capsys)


def test_reported_speech_keeps_only_its_public_code():
    code = "non_immediate:report_of_speech"
    assert score.bounded(code, score.REASONS) == code
    assert score.bounded(code + " private-speech", score.REASONS) == "other"


def test_no_duplicate_ids_or_output_inside_an_input(archive):
    result = SimpleNamespace(lab=archive, output=archive / "tune" / "new")
    with pytest.raises(exp.Invalid, match="bad_location"):
        ll.run(result)
    with pytest.raises(exp.Invalid, match="duplicate_wav_id"):
        score.summarize([dict(id="w"), dict(id="w")])
