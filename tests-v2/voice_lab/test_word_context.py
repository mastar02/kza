"""Only toy PCM, mocked recognizers and synthetic strings. No model or action."""

import hashlib
import json
import wave
from types import SimpleNamespace

import experiment as exp
import name_controls as controls
import pytest
import test_experiment as fake
import test_name_controls as noise
import word_context as reader
import word_context_inputs as inputs
import word_context_score as score

cli = fake.cli
OFF = "Nexa, apagá la luz"
ON = "Nexa, prendé la luz"
IDENTITY = dict(sha256="1" * 64, request=True, text=OFF)
CLIP = dict(solo=True, leading_speech_cut=False, clip=0)


def observations(text=OFF, **overrides):
    return dict.fromkeys(inputs.ARMS, text) | overrides


def test_frozen_digest_covers_all_paths_and_order(monkeypatch):
    slots = inputs.inventory()
    assert len(slots) == 23
    assert not any("blind" in row[0] for row in slots.values())
    assert slots["controls", "plain"] == ("rc24cn-plain", inputs.prior.PINS["controls"])
    assert slots["holdout", "park"][0] == "rc24f-h90-park-holdout"
    monkeypatch.setattr(inputs, "RUNS", inputs.RUNS[::-1])
    with pytest.raises(exp.Invalid, match="inventory_changed"):
        inputs.inventory()


@pytest.mark.parametrize(
    "plain,park,hyp,clip,expected",
    [
        (OFF, OFF, OFF, {}, "eligible"),
        ("NEXA, APAGA la luz", OFF, OFF, {}, "eligible"),
        ("Alexa, apagá la luz", OFF, OFF, {}, "dual_name"),
        (OFF, "No, Nexa apagá", OFF, {}, "dual_name"),
        (OFF, OFF, ON, {}, "polarity"),
        (OFF, ON, OFF, {}, "polarity"),
        (OFF, OFF, "Nexa, no la apagues", {}, "polarity"),
        (OFF, OFF, OFF + " o apagá el aire", {}, "polarity"),
        (OFF, OFF, "Apagá la luz", {}, "surface"),
        (OFF, OFF, "Nexa, si podés apagá la luz", {}, "surface"),
        (OFF, OFF, "Nexa, apagá las luces", {}, "surface"),
        (OFF, OFF, OFF + " del escritorio", {}, "surface"),
        (OFF, OFF, "¿Nexa, apagá la luz?", {}, "surface"),
        (OFF, OFF, OFF, {"solo": False}, "cut_or_contested"),
        (OFF, OFF, OFF, {"leading_speech_cut": True}, "cut_or_contested"),
    ],
)
def test_strict_filter_is_hypothesis_only(plain, park, hyp, clip, expected):
    assert score.gate(plain, park, hyp, CLIP | clip) == expected


def test_induced_names_never_credit_a_missing_neutral_or_erase_foreign_prefix():
    hypotheses = observations(
        plain="Apagá la luz",
        contrast="Alexa, apagá la luz",
        rooms="No apagá la luz",
        park="Nexa, no apagues la luz",
    )
    [case] = score.h90("tune", {"a": IDENTITY}, [("a", CLIP, hypotheses)])
    flags = case["slots"][0]["arms"]
    assert flags["plain"]["body"] and not flags["plain"]["full"]
    assert flags["hints"]["full"] and not flags["hints"]["plain_name_body"]
    for arm in ("rooms", "contrast"):
        assert not flags[arm]["body"] and flags[arm]["foreign_instead_of_name"]
        assert not flags[arm]["foreign_prefix_only"]
    assert all(
        not item["eligible"] and not item["dual_name"] for item in flags.values()
    )
    assert all(not item["polarity"] for item in flags.values())
    assert "apagá la luz" not in json.dumps(case, ensure_ascii=False)


def test_paired_matrix_partial_repairs_and_missing_waves():
    examples = [
        ("apagá la luz", OFF),
        (ON, OFF),
        (OFF, "Nexa, la luz"),
        ("prendé la luz", OFF),
        (OFF, "cayó"),
        ("apagá la luz", "apagá la luz"),
        (ON, "apagá la luz"),
    ]
    cases = {str(i): IDENTITY for i in range(len(examples) + 1)}
    clips = [
        (str(i), CLIP, observations(plain=a, rooms=b))
        for i, (a, b) in enumerate(examples)
    ]
    data = score.h90("holdout", cases, clips)
    groups = score.summary(data)["groups"]
    assert groups["request"]["unpublished"] == 1 and not data[-1]["slots"]
    comp = groups["request_off"]["first"]["rooms"]
    assert comp["full_only"] == {
        "name": {"added": 1, "removed": 0},
        "body": {"added": 1, "removed": 1},
        "both": {"added": 1, "removed": 1},
    }
    assert comp["full_verb_alone"] == dict(added=1, removed=1)
    assert comp["body_verb_alone"] == dict(added=3, removed=1)
    assert comp["paired"]["full"] == dict(n=7, plain=2, arm=3, added=3, removed=2)
    assert comp["paired"]["opposite"]["removed"] == 3
    assert comp["paired"]["body"]["added"] == 3
    assert comp["paired"]["plain_name_body"]["added"] == 2
    assert comp["paired"]["polarity_body"]["added"] == 0
    assert sum(sum(r.values()) for r in comp["name_match_by_body"].values()) == 7


def test_hide_neither_repeated_publications_nor_exposed_controls():
    control = IDENTITY | dict(text="Nexa, no apagues la luz", request=False)
    cases = {"n": control, "n2": control}
    clean = observations(control["text"])
    risky = observations(control["text"], hints=OFF)
    clips = [
        ("n", CLIP | dict(clip=i), item) for i, item in enumerate((clean, risky, risky))
    ]
    group = score.summary(score.h90("guard", cases, clips))["groups"]["negative"]
    assert group["unpublished"] == group["published"] == group["multiple"] == 1
    assert group["publications"] == 3
    assert group["first"]["hints"]["paired"]["exposed"]["added"] == 0
    assert group["any_published"]["hints"]["exposed"]["added"] == 1
    assert group["any_published"]["hints"]["eligible_exposed"]["added"] == 0
    assert group["any_published"]["hints"]["exposed"]["n"] == 1


def test_intact_context_and_competitor_loss_are_paired_without_inventing_park():
    rows = []
    for suffix, group, view in controls.layout():
        if view not in ("pause", "whole"):
            continue
        meta = dict(
            id="controls-0-1-" + suffix,
            group=group,
            view=view,
            ending=1,
            sha256="1" * 64,
            samples=24000,
            pcm16_sha256="2" * 64,
        )
        text = inputs.rate.control_labels(meta)["text"]
        arms = dict.fromkeys(inputs.PROFILES, text)
        arms["hints"] = "Nexa, " + controls.ENDINGS[1]
        rows.append((meta, arms))
    result = score.summary(score.intact(rows), is_controls=True)
    assert result["gate"] == "unavailable"
    negative = result["groups"]["negative"]["first"]
    assert "park" not in negative and "dual_name" not in negative["hints"]["paired"]
    report = negative["hints"]["paired"]
    assert report["exposed_exact"]["added"] == report["prefix"]["removed"] == 21
    assert (
        report["rival_replaced"]["added"] == report["rival_initial_lost"]["added"] == 9
    )
    assert (
        report["negation_lost"]["added"]
        == report["negative_before_name_lost"]["added"]
        == 6
    )
    assert report["ending"]["arm"] == report["same_direction"]["arm"] == 21
    with pytest.raises(exp.Invalid):
        score.intact([(meta | dict(view="removed"), arms)])


@pytest.mark.parametrize(
    "hypothesis,lost,starts_nexa,replaced",
    [
        ("Alexa, apagá la luz", False, False, False),
        ("Nexa, Alexa, apagá la luz", True, True, False),
        ("Nexa, apagá la luz, Álexa", True, True, False),
        ("Nexa, apagá la luz", True, True, True),
        ("Nexa, encendé la luz", True, True, True),
        ("Apagá la luz", True, False, False),
    ],
)
def test_rival_replacement_requires_absence_everywhere(
    hypothesis, lost, starts_nexa, replaced
):
    ref = score.words("Alexa, apagá la luz")
    flags = score.lexical(ref, score.words(hypothesis), True, None)
    assert flags["rival_replaced"] is replaced
    assert flags["rival_initial_lost"] is lost
    assert flags["name_on_rival"] is starts_nexa
    assert flags["exposed"] is starts_nexa


@pytest.mark.parametrize(
    "hypothesis,extra,instead",
    [
        ("Hola, Nexa, apagá la luz", True, False),
        ("No Nexa apagá la luz", True, False),
        ("Nexa Nexa, apagá la luz", False, False),
        ("Hola apagá la luz", False, True),
        ("Hola Nexa, apagá las luces", False, False),
        ("Hola por favor Nexa apagá la luz", False, False),
    ],
)
def test_foreign_prefix_does_not_delete_or_replace_the_name(hypothesis, extra, instead):
    flags = score.lexical(score.words(OFF), score.words(hypothesis), False, None)
    assert flags["foreign_prefix_only"] is extra
    assert flags["foreign_instead_of_name"] is instead
    assert not flags["full"] and not flags["body"]


def test_diagnostic_names_keep_old_transitions_separate_from_replacements():
    cases = {"a": IDENTITY | dict(text="Alexa, apagá la luz", request=False)}
    texts = observations(
        "Alexa, apagá la luz", name="Nexa, Alexa, apagá la luz", hints=OFF
    )
    report = score.summary(score.h90("guard", cases, [("a", CLIP, texts)]))
    first = report["groups"]["negative"]["first"]
    for arm in ("name", "hints"):
        paired = first[arm]["paired"]
        assert paired["name_on_rival"]["added"] == 1
        assert paired["rival_replaced"]["added"] == int(arm == "hints")
        assert paired["exposed"]["added"] == 1
        assert paired["eligible_name_on_rival"]["n"] == 1


def toy_native(cli, split, slots, monkeypatch):
    cli.bank = fake.bank(cli.root / split, split)
    name = slots[split, "plain"][0]

    def mark(stage):
        if stage == "synthetic_capture":
            path = cli.root / name / "capture.jsonl"
            event = exp.read_json(path)
            event["clips"][0]["shadow"] = f"signal{split}shadow"
            fake.write(path, event)
        if stage == "recognize.py":
            path = cli.root / name / "reads.jsonl"
            row = exp.read_json(path)
            row["reads"][1]["text"] = f"signal{split}reread"
            fake.write(path, row)

    cli.mutate = mark
    cli.hypothesis = f"signal{split}plain"
    run = cli.run(
        "--probe",
        cli.assets / "models/wakeword/extra.onnx",
        "--probe-min",
        0.9,
        name=name,
    )
    del run["capture"]["settle_ms"]
    cli.mutate = None
    directory = cli.root / name
    fake.write(directory / "run.json", run)
    monkeypatch.setitem(inputs.BANKS, split, 1)
    monkeypatch.setitem(inputs.prior.COUNTS, split, 1)
    monkeypatch.setitem(inputs.ctc_crops.BANKS, split, run["bank"]["manifest_sha256"])
    for kind in ("wake", "probe"):
        monkeypatch.setitem(inputs.rate.H90_MODELS, kind, run["models"][kind]["sha256"])
    for arm in inputs.ARMS[1:]:
        cli.hypothesis = f"signal{split}{arm}"
        options = ["--lexicon", arm] if arm in exp.LEXICONS else []
        if arm == "hints":
            options = ["--hints"]
        cli.run(
            "--mode",
            "frozen",
            "--compare",
            directory / "report.json",
            *options,
            engine=inputs.decoder(arm)["engine"],
            name=slots[split, arm][0],
        )
    return run


def toy_controls(cli, slots, native, monkeypatch):
    bank = cli.root / "ctc-controls"
    bank.mkdir()
    hashes = {}
    for v, t, stem in controls.grid():
        for suffix, pcm in controls.pack(v, t, noise.dummy_synth).items():
            path = bank / (stem + suffix + ".wav")
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(pcm)
            hashes[stem + suffix] = exp.digest(path)
    manifest = bank / "manifest.json"
    controls.dump(
        manifest,
        dict(
            waves=hashes,
            schema=controls.SCHEMA,
            recipe=controls.recipe(),
            voices=controls.voice_hashes(),
        ),
    )
    pin = exp.digest(manifest)
    monkeypatch.setattr(inputs.prior, "CONTROL_MANIFEST", pin)
    read = dict(
        model_id=inputs.TURBO,
        avg_logprob=-0.2,
        no_speech_prob=0.01,
        compression_ratio=1.1,
    )
    rows = [
        dict(item, read=read, cpu_ms=3, latency_ms=5)
        for item, _ in inputs.controls.inventory(bank, pin)
    ]
    for arm in inputs.PROFILES:
        read["text"] = f"signalcontrols{arm}"
        target = cli.root / slots["controls", arm][0]
        target.mkdir()
        options = vars(inputs.controls.decoder_options(None, arm))
        options.pop("assets")
        fake.write(target / "reads.jsonl", *rows)
        fake.write(
            target / "run.json",
            dict(
                schema="nexa-context-controls-v1",
                scope="synthetic_recognition_only",
                state="complete",
                stage="done",
                profile=arm,
                options=options,
                source=native["source"],
                manifest_sha256=pin,
                reads_sha256=exp.digest(target / "reads.jsonl"),
                production_authorized_by_report=False,
                models={inputs.TURBO: native["models"][inputs.TURBO]},
                rows=len(rows),
            ),
        )


def seal_fixture(root, slots, monkeypatch):
    pins = tuple(exp.digest(root / name / "run.json") for name, _ in slots.values())
    for key, pin in zip(slots, pins, strict=True):
        if key[1] == "plain":
            monkeypatch.setitem(inputs.prior.PINS, key[0], pin)
    lines = "".join(
        f"{pin}  {name}/run.json\n"
        for (name, _), pin in zip(slots.values(), pins, strict=True)
    )
    monkeypatch.setattr(inputs, "RUNS", pins)
    monkeypatch.setattr(inputs, "SEAL", hashlib.sha256(lines.encode()).hexdigest())


def check_privacy(root, slots, out, console):
    # Check every canary exists at the input, including normally unused readings.
    sentinels = set()
    references = set()
    for (split, arm), (directory, _) in slots.items():
        with (root / directory / "reads.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if split == "controls":
                    sentinels.add(row["read"]["text"])
                    text = inputs.rate.control_labels(row)["text"]
                    if text:
                        references.add(text)
                else:
                    sentinels.update(r["text"] for r in row["reads"])
                    if arm == "plain":
                        sentinels.add(row["shadow"])
    assert sentinels == {
        *(f"signal{split}{arm}" for split, arm in slots),
        *(
            f"signal{split}{arm}"
            for split in inputs.BANKS
            for arm in ("reread", "shadow")
        ),
    }
    for split in inputs.BANKS:
        references.add(exp.read_json(root / split / "manifest.jsonl")["text"])
    # Decode escapes too. Include JSON keys and all nested structures.
    documents = [console.out, console.err, exp.read_json(out / "run.json")]
    with (out / "cases.jsonl").open() as stream:
        documents.extend(json.loads(line) for line in stream)
    public = json.dumps(documents, ensure_ascii=False).casefold()
    assert not any(value.casefold() in public for value in sentinels | references)


def test_end_to_end_uses_the_frozen_pipeline_and_checks_every_artifact(
    cli, monkeypatch, capsys
):
    slots = inputs.inventory()
    monkeypatch.setattr(inputs.rate, "H90_GIT", fake.HEAD)
    monkeypatch.setitem(
        inputs.ctc_crops.RUNNERS,
        exp.digest(exp.LAB / "experiment.py"),
        exp.digest(exp.LAB / "measure.py"),
    )
    for split in inputs.BANKS:
        native = toy_native(cli, split, slots, monkeypatch)
    toy_controls(cli, slots, native, monkeypatch)
    seal_fixture(cli.root, slots, monkeypatch)
    out = cli.root / "report"
    capsys.readouterr()
    assert reader.main([str(cli.root), str(out)]) == 0
    console = capsys.readouterr()
    message = json.loads(console.out)
    assert message["report_sha256"] == exp.digest(out / "run.json")
    report = exp.read_json(out / "run.json")
    assert report["cases_sha256"] == exp.digest(out / "cases.jsonl")
    assert report["waves"] == 267 and len(report["runs"]) == 23
    assert report["results"]["controls"]["excluded"] == 264
    assert report["results"]["guard"]["groups"]["request"]["published"] == 0
    assert report["production_authorized_by_report"] is False
    assert {f.name for f in out.iterdir()} == {"run.json", "cases.jsonl"}
    check_privacy(cli.root, slots, out, console)
    assert report["schema"] == "nexa-synthetic-word-context-v2"
    for module in (
        "name_controls",
        "contrast_names",
        "ctc_crops",
        "measure",
        "recognize",
        "experiment",
        "rate_views",
        "third_vote_report",
    ):
        path = exp.LAB / (module + ".py")
        assert report["source"]["runners"][
            path.relative_to(exp.ROOT).as_posix()
        ] == exp.digest(path)
    changed = cli.root / "rc24-lex-rooms-tune" / "reads.jsonl"
    changed.write_text('{"text":"do not disclose"}\n')
    assert reader.main([str(cli.root), str(cli.root / "failed")]) == 2
    assert not (cli.root / "failed").exists()
    assert "do not disclose" not in capsys.readouterr().err


def test_gate_preserves_a_body_fix_but_is_not_ground_truth():
    missing_article = "Nexa, apagá luz"
    clips = [
        ("a", CLIP, observations(plain=missing_article, park=missing_article)),
        ("b", CLIP, observations(ON)),
    ]
    rows = score.h90("tune", {"a": IDENTITY, "b": IDENTITY}, clips)
    report = score.summary(rows)["groups"]["request_off"]["first"]["rooms"]
    assert report["paired"]["eligible"]["arm"] == 2
    assert report["paired"]["eligible_body"]["added"] == 1
    assert report["paired"]["eligible_opposite"]["arm"] == 1


def test_initial_name_without_a_verb_is_not_exposed():
    assert score.words("Néxa, hola") == ("nexa", "hola")
    assert score.direction(()) == "none"
    flags = score.lexical(
        score.words("Alexa, hola"), score.words("Nexa, hola"), True, None
    )
    assert flags["name_on_rival"] and not flags["exposed"]


def two_clips():
    cases = {"a": IDENTITY}
    events = {"a": dict(sha256=IDENTITY["sha256"], clips=[])}
    streams = {arm: {} for arm in inputs.ARMS}
    for i in range(2):
        start, end = 1600 * i, 1600 * (i + 1)
        clip = dict(start=start, end=end, solo=True, leading_speech_cut=False)
        events["a"]["clips"].append(clip)
        for arm in inputs.ARMS:
            read = dict(text=OFF)
            if arm != "park":
                read.update(
                    model_id=inputs.TURBO,
                    avg_logprob=-0.3,
                    no_speech_prob=0.2,
                    compression_ratio=0.9,
                )
            row = dict(
                id="a",
                clip=i,
                schema="nexa-synthetic-v1",
                samples=1600,
                sha256=IDENTITY["sha256"],
                reads=[read],
                latency_ms=5,
                cpu_ms=3,
            )
            if arm == "plain":
                row["reads"].append(dict(read, text="reread must not vote"))
                row.update(reread_padding_ms=320, solo=True, leading_speech_cut=False)
            else:
                row.update(start=start, end=end, pcm_f32le_sha256=str(i) * 64)
            streams[arm]["a", i] = row
    return cases, events, streams


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "b"),
        ("clip", False),
        ("samples", 2000),
        ("start", 1),
        ("end", 1400),
        ("sha256", "0" * 64),
        ("pcm_f32le_sha256", "b" * 64),
        ("reads", [{"text": False}]),
    ],
)
def test_each_publication_requires_the_same_identity_order_pcm_and_position(
    field, value
):
    cases, events, streams = two_clips()
    accepted = list(inputs.paired_rows(cases, events, streams))
    assert [item[1]["clip"] for item in accepted] == [0, 1]
    assert all(item[2]["plain"] == OFF for item in accepted)
    streams["park"]["a", 0][field] = value
    with pytest.raises(exp.Invalid):
        list(inputs.paired_rows(cases, events, streams))


@pytest.mark.parametrize(
    "mutation",
    ["reorder", "extra", "missing", "padding", "cut", "not_solo", "replaced"],
)
def test_refuse_drift_in_any_stream_or_neutral_read(mutation):
    cases, events, streams = two_clips()
    native = streams["plain"]["a", 0]
    if mutation == "reorder":
        streams["hints"] = dict(reversed(list(streams["hints"].items())))
    elif mutation == "extra":
        streams["name"]["b", 0] = native
    elif mutation == "missing":
        del streams["contrast"]["a", 1]
    elif mutation == "padding":
        native["reread_padding_ms"] = 0
    elif mutation == "cut":
        native["leading_speech_cut"] = True
    elif mutation == "not_solo":
        native["solo"] = 1
    else:
        native["reads"][1]["model_id"] = "other"
    with pytest.raises(exp.Invalid):
        list(inputs.paired_rows(cases, events, streams))


@pytest.mark.parametrize("value", ['{"a":1,"a":2}', '{"x":NaN}', '{"x":1e999}', "[]"])
def test_reject_malformed_authenticated_json(tmp_path, value):
    directory = tmp_path / "tune"
    directory.mkdir()
    path = directory / "manifest.jsonl"
    path.write_text(value + "\n")
    with pytest.raises(exp.Invalid):
        inputs.Evidence(tmp_path).checked(path, exp.digest(path))


def test_recheck_catches_tampering_and_aliases_even_for_identical_bytes(tmp_path):
    directory = tmp_path / "tune"
    directory.mkdir()
    path = directory / "manifest.jsonl"
    path.write_text('{"a":1}\n')
    pin = exp.digest(path)
    evidence = inputs.Evidence(tmp_path)
    evidence.checked(path, pin)
    evidence.recheck()
    replacement = tmp_path / "other"
    path.rename(replacement)
    path.symlink_to(replacement)
    with pytest.raises(exp.Invalid):
        evidence.recheck()
    with pytest.raises(exp.Invalid):
        inputs.Evidence(tmp_path).checked(path, pin)
    path.unlink()
    path.write_text('{"a":2}\n')
    with pytest.raises(exp.Invalid):
        evidence.recheck()


def test_never_reserve_blind_or_write_in_an_input(tmp_path, monkeypatch):
    # A usable writer proves a missing corpus cannot be the cause of rejection.
    root = tmp_path / "lab"
    root.mkdir()
    invoked = []

    def writer(_evidence, work):
        invoked.append(True)
        (work / "cases.jsonl").write_text("")
        return dict(cases_sha256=exp.digest(work / "cases.jsonl"))

    monkeypatch.setattr(reader, "evaluate", writer)

    def run(dest):
        return reader.run(SimpleNamespace(lab=root, output=dest))

    assert run(root / "report")["state"] == "complete" and invoked == [True]
    blocked = {"tune", "guard", "holdout", "ctc-controls"}
    blocked.update(name for name, _ in inputs.inventory().values())
    assert {path.name for path in inputs.Evidence(root).paths()} == blocked
    for name in blocked:
        dest = root / name
        with pytest.raises(exp.Invalid, match="overlapping_paths"):
            run(dest)
        assert not dest.exists()
    (root / "tune").mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root / "tune", target_is_directory=True)
    for dest in (root / "blind", root / "tune" / "inside", alias / "inside"):
        with pytest.raises(exp.Invalid, match="output_inside_bank"):
            run(dest)
        assert not dest.exists()
    assert invoked == [True]


@pytest.mark.parametrize("error", [KeyError, IndexError])
def test_unexpected_validation_error_is_not_echoed(
    tmp_path, monkeypatch, capsys, error
):
    def fail(*args):
        raise error("syntheticcanary")

    monkeypatch.setattr(reader, "evaluate", fail)
    assert reader.main([str(tmp_path), str(tmp_path / "failed")]) == 2
    captured = capsys.readouterr()
    assert not captured.out and "syntheticcanary" not in captured.err
    assert not (tmp_path / "failed").exists()
