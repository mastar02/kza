"""WT136-P. Synthetic PJ87 receipts and a local double for the adapted reader."""

import json
import sys
from types import SimpleNamespace

import pytest

import adapted_pair as lab
from experiment import Invalid
from hybrid_run import encode, sha
import journey_crops
import test_prompt_pair as demo

series = demo.series


@pytest.fixture
def trial(series, monkeypatch, tmp_path):
    root, cases, specs = series
    wt = tmp_path.resolve()
    relative = "target/release/deps/voice_lab-" + "0" * 16
    binary = wt / relative
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"inert")
    target = dict(
        git=demo.QUIET_GIT, sha256=demo.QUIET_PIN, test=lab.inputs.TEST, path=relative
    )
    trace = []

    def check_target(tree, path, git, pin):
        assert (tree, path, git, pin) == (wt, binary, demo.QUIET_GIT, demo.QUIET_PIN)
        return dict(target)

    monkeypatch.setattr(lab.inputs, "target", check_target)

    def verified(folder_root, folder, pin, tree, path, engine, arm, order, batch):
        assert (folder_root, tree, path) == (root, wt, binary)
        trace.append((engine, arm, order, batch))
        data = lab.storage.locked(folder / "index.json", pin)
        index = json.loads(data)
        raw, reads = [
            lab.storage.locked(folder / k, index["files"][k])
            for k in lab.run.OUTPUTS[:2]
        ]
        rows = lab.inputs.rows(
            raw, lab.inputs.schedule(cases, index["journey"]["options"])
        )
        return cases, rows, json.loads(reads), index

    reader = SimpleNamespace(verified=verified)
    monkeypatch.setitem(sys.modules, "adapted_journey", reader)
    sequence = 0

    def batches(source):
        if source != "controls":
            for path, pin in lab.pj._inputs(root, specs[source]):
                _, rows, calls, old = lab.run.verified(root, path, pin, cases)
                yield rows, calls, old["options"], old["native"]
            return
        _, _, template = demo._loaded(series)
        for n in range(lab.pair.BATCHES["control"]):
            opts = dict(lab.inputs.DEFAULTS, arm="control", batch=n)
            rows = [
                demo._batch((cases, {}), c["id"], kind=None)[0][0]
                for c in lab.inputs.schedule(cases, opts)
            ]
            yield rows, demo.server(), opts, template["native"]

    def acquire(engine="base", source="lp134", mutate=None):
        nonlocal sequence
        result = []
        for rows, calls, options, native in batches(source):
            service = dict(
                model_id=calls["identity"]["model_id"], device="cpu", engine=engine
            )
            calls["identity"] = service.copy()
            index = dict(
                schema="nexa-synthetic-wt136-acquisition-v1",
                journey=lab.inputs.identity(
                    lab.run.source(),
                    target.copy(),
                    options,
                    lab.inputs.schedule(cases, options),
                ),
                engine=engine,
                service=service,
                code={"adapted_command.py": "1" * 64},
                plan=lab.PLAN,
                native=native,
                preflight=sha(encode([engine, options])),
            )
            if mutate:
                mutate(rows, calls, index)
            files = {
                "receipts.jsonl": b"".join(map(encode, rows)),
                "asr.json": encode(calls),
            }
            files["index.json"] = encode(
                dict(index, files={k: sha(v) for k, v in files.items()})
            )
            sequence += 1
            label = f"trial-{sha(encode(wt.name))[:16]}-{sequence}"
            lab.storage.store_new(root, root / ("wt136-" + label), files)
            result.append(label + "=" + sha(files["index.json"]))
        return result

    def options(**changes):
        return dict(
            dict(
                wt=wt,
                binary=binary,
                arm="reference",
                left="original",
                right="base",
                order="forward",
                before=specs["lp134"],
            ),
            **changes,
        )

    return SimpleNamespace(
        root=root,
        cases=cases,
        specs=specs,
        acquire=acquire,
        options=options,
        reader=reader,
        trace=trace,
        binary=binary,
    )


def _cli(options):
    argv = []
    for key, value in options.items():
        argv.append("--" + key.replace("_", "-"))
        argv.extend(value if type(value) is list else [str(value)])
    return argv


@pytest.mark.parametrize(
    ("left", "right", "order", "other"),
    [
        ("original", "base", "forward", "forward"),
        ("base", "wla1", "forward", "forward"),
        ("wla1", "wla2", "reverse", "reverse"),
        ("wla2", "wla2", "forward", "reverse"),
    ],
)
def test_cli_rebuild_independent_complete_series(
    trial, left, right, order, other, capsys
):
    name = "score-" + left + "-" + right
    root = trial.root
    head = "lp134-reverse" if order == "reverse" else "lp134"
    tail = "lp134-reverse" if other == "reverse" else "lp134"
    before = trial.specs[head] if left == "original" else trial.acquire(left, head)
    opts = trial.options(
        left=left,
        right=right,
        order=order,
        before=before,
        after=trial.acquire(right, tail),
    )
    if order != other:
        opts["after_order"] = other
    args = _cli(opts)
    assert lab.main([*args, str(root), name]) == 0
    pin, err = capsys.readouterr()
    assert not err and lab.identity.digest(pin.strip())
    output = root / ("wt136-score-" + name) / "comparison.json"
    raw = lab.storage.locked(output, pin.strip())
    report = json.loads(raw)
    assert raw == encode(report)
    assert report["schema"] == "nexa-synthetic-wt136-pair-v1"
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert report["repetition"] is report["order_changed"] is (left == right)
    assert report["delta"]["n"] == report["routes"]["total"]["n"] == 80
    assert report["delta"]["changed"] == report["routes"]["changed"] == 0
    assert not report["discard"]
    for side, engine in (("before", left), ("after", right)):
        meta = report[side]
        assert (meta["binary"], meta["sha256"], meta["engine"]) == (
            demo.QUIET_GIT,
            demo.QUIET_PIN,
            engine,
        )
        assert meta["driver"] == (
            lab.identity.PRODUCER if engine == "original" else lab.run.source()["git"]
        )
        assert meta["counts"]["by_kind"]["clarification"]["bits"]["success"] == 16
        (record,) = meta["acquisitions"]
        assert record["pin"] == opts[side][0].split("=")[1]
        assert record["native"]["wall_ns"] == 10 and record["calls"]["ok"] == 80
    assert all(
        s not in json.dumps(report, ensure_ascii=False) for s in demo.NEW.values()
    )
    expected = ([] if left == "original" else [(left, "reference", order, 0)]) + [
        (right, "reference", other, 0)
    ]
    assert trial.trace == expected
    assert lab.main([str(root), name, *args, "--verify", pin.strip()]) == 0
    assert capsys.readouterr() == (pin, "")
    assert trial.trace == expected * 2
    assert lab.main([str(root), name, *args]) == 2
    assert capsys.readouterr() == ("", "wt136_pair_failure\n")
    assert output.read_bytes() == raw


def test_variant_two_pages_and_mixed_series(trial):
    a = trial.acquire("base", "variant134")
    b = trial.acquire("wla1", "variant134")
    opts = trial.options(arm="variant", left="base", right="wla1", before=a, after=b)
    data = json.loads(lab.build(trial.root, **opts))
    assert data["delta"]["n"] == 142
    assert [r["calls"]["ok"] for r in data["after"]["acquisitions"]] == [80, 62]
    assert trial.trace == [
        (k, "variant", "forward", i) for k in ("base", "wla1") for i in range(2)
    ]
    other = trial.acquire("wla2", "variant134")
    reverse = trial.acquire("wla1", "variant134-reverse")
    for wrong in (b[:1], b[::-1], [b[0], other[1]], [b[0], reverse[1]], [b[0], b[0]]):
        with pytest.raises(Invalid):
            lab.build(trial.root, **dict(opts, after=wrong))


def test_cuts_and_unconfirmed_tails_keep_observed_effects_but_lose_credit(trial):
    damaged = []

    def change(rows, calls, index):
        actions = [r for r in rows if r["house"]["posts"]]
        first, second = actions[:2]
        next(e for e in first["events"] if e["event"] == "publication")["body"][
            "leading_speech_cut"
        ] = True
        next(e for e in second["events"] if e["event"] == "tail_end")["body"][
            "state"
        ] = 0
        damaged.extend(r["case"]["id"] for r in (first, second))

    data = json.loads(
        lab.build(trial.root, **trial.options(after=trial.acquire(mutate=change)))
    )
    assert not data["repetition"] and data["discard"]
    assert {"lost_success", "risky"} <= set(data["blockers"])
    assert "repeat_divergence" not in data["blockers"]
    assert data["delta"]["bits"]["success"]["lost"] == 2
    results = {r["id"]: r["after"] for r in data["routes"]["waves"]}
    for key, stage in zip(damaged, ("crop", "tail"), strict=True):
        answer = results[key]
        assert answer["labels"]["first"] == stage
        bits = answer["bits"]
        assert bits["effect"] and bits["risky"] and not bits["success"]
    assert results[damaged[1]]["labels"]["tail"] == "unknown"


def test_same_engine_repeat_preserves_hidden_correction_veto(trial):
    def tag(reason):
        def change(rows, calls, index):
            matches = [r for r in rows if r["speech"] == [demo.NEW["ask_scene"]]]
            row = min(matches, key=lambda r: r["case"]["id"])
            row["speech"] = []
            row["chunks"] = []
            row["events"] = [
                e for e in row["events"] if e["event"] not in ("tts", "play_end")
            ]
            lab.pj._turns(row)[0].update(admitted=False, reason=reason)

        return change

    opts = trial.options(
        left="base",
        after_order="reverse",
        before=trial.acquire(mutate=tag("incomplete_light_correction")),
        after=trial.acquire("base", "lp134-reverse", tag("unseen")),
    )
    data = json.loads(lab.build(trial.root, **opts))
    assert data["delta"]["changed"] == data["routes"]["changed"] == 0
    assert (
        data["repetition"] and data["repeat_correction_divergence"] and data["discard"]
    )
    assert "repeat_divergence" in data["blockers"]
    assert "unseen" not in json.dumps(data)


@pytest.mark.parametrize("key", ["candidate", "lp134-reverse"])
def test_original_must_be_lp134_in_the_requested_order(trial, key):
    with pytest.raises(Invalid, match="^wt136_original$"):
        lab.build(
            trial.root, **trial.options(before=trial.specs[key], after=trial.acquire())
        )
    assert not trial.trace


def test_seals_and_scenarios_cannot_be_reassigned(trial):
    b = trial.acquire()
    defaults = trial.options(after=b)
    for change in (
        dict(arm="wiring"),
        dict(arm="variant"),
        dict(arm="control"),
        dict(left="base"),
        dict(right="original"),
        dict(right="wla9"),
        dict(after_order="reverse"),
        dict(order="slow"),
        dict(after=[]),
        dict(after=[b[0], b[0]]),
        dict(after=["../" + b[0]]),
        dict(before=b),
        dict(after=[b[0][:-64] + "a" * 64]),
    ):
        with pytest.raises(Invalid):
            lab.build(trial.root, **dict(defaults, **change))
    assert not trial.trace


@pytest.mark.parametrize(
    "issue",
    [
        "schema",
        "binary",
        "journey",
        "plan",
        "engine",
        "preflight",
        "service",
        "code",
        "native",
        "calls",
    ],
)
def test_resealed_inputs_cannot_change_contract_or_meter(trial, issue):
    def change(rows, calls, index):
        if issue == "schema":
            index["schema"] = "other"
        elif issue == "binary":
            index["journey"]["binary"].update(git=demo.NEW_GIT, sha256=demo.NEW_PIN)
        elif issue == "journey":
            index["journey"]["synthetic_only"] = 1
        elif issue == "plan":
            index["plan"] = "0" * 64
        elif issue == "engine":
            assert index["engine"] == "wla1"
            index["engine"] = "wla2"
        elif issue == "preflight":
            index["preflight"] = None
        elif issue == "service":
            index["service"]["device"] = "other"
        elif issue == "code":
            index["code"] = None
        elif issue == "native":
            index["native"]["wall_ns"] = False
        else:
            calls["counts"]["ok"] += 1

    opts = trial.options(
        left="wla1", before=trial.acquire("wla1", mutate=change), after=trial.acquire()
    )
    with pytest.raises(Invalid):
        lab.build(trial.root, **opts)


@pytest.mark.parametrize("issue", ["matrix", "row", "calls", "meter", "late", "binary"])
def test_changed_return_or_late_replacement_is_not_published(trial, issue, monkeypatch):
    orig = trial.reader.verified

    def altered(*args):
        inventory, rows, calls, index = orig(*args)
        if issue == "matrix":
            inventory = dict(reversed(inventory.items()))
        elif issue == "row":
            rows[0]["speech"] = ["substitution"]
        elif issue == "calls":
            calls["load_ns"] += 1
        elif issue == "meter":
            index["native"]["wall_ns"] += 1
        else:
            path = args[1] / "asr.json" if issue == "late" else trial.binary
            replacement = path.with_suffix(".new")
            replacement.write_bytes(path.read_bytes())
            replacement.chmod(0o600)
            replacement.replace(path)
        return inventory, rows, calls, index

    monkeypatch.setattr(trial.reader, "verified", altered)
    opts = trial.options(
        left="wla1", before=trial.acquire("wla1"), after=trial.acquire()
    )
    with pytest.raises(Invalid, match="^wt136_(acquisition|changed)$"):
        lab.publish(trial.root, "changed", **opts)
    assert not (trial.root / "wt136-score-changed").exists()


def test_cli_does_not_echo_or_accept_overrides(trial, capsys):
    args = [str(trial.root), "invalid", *_cli(trial.options(after=trial.acquire()))]
    for extra in (
        ["--wt", "/sensitive"],
        ["--left", "wla2"],
        ["--order", "reverse"],
        ["--after", "secret"],
        ["--verify", "0" * 64, "--verify", "1" * 64],
        ["--unexpected"],
    ):
        assert lab.main([*args, *extra]) == 2
        out, err = capsys.readouterr()
        assert not out and err.endswith("wt136_pair_failure\n")
        assert (
            "sensitive" not in err
            and "secret" not in err
            and str(trial.root) not in err
        )
    assert not trial.trace and not (trial.root / "wt136-score-invalid").exists()


def test_all_control_batches_count_one_new_exposure_in_last_slot(trial, monkeypatch):
    # No simulated capture or ASR on these 982 controls.
    monkeypatch.setattr(journey_crops, "_tracks", lambda *args: {})

    def expose(rows, calls, index):
        if index["journey"]["options"]["batch"] == 12:
            rows[-1]["speech"] = ["control-canary"]

    opts = trial.options(
        left="base",
        right="wla2",
        arm="control",
        before=trial.acquire("base", "controls"),
        after=trial.acquire("wla2", "controls", expose),
    )
    raw = lab.build(trial.root, **opts)
    assert b"control-canary" not in raw
    data = json.loads(raw)
    assert data["delta"]["n"] == data["routes"]["total"]["n"] == 982
    assert data["delta"]["bits"]["exposure"]["gained"] == 1
    assert data["delta"]["bits"]["success"]["after"] == 0
    assert data["discard"] and "new_control_exposure" in data["blockers"]
    assert len(trial.trace) == 26 and trial.trace[-1][-1] == 12


@pytest.mark.parametrize("issue", ["service", "code"])
def test_repeat_requires_identical_service_and_driver(trial, issue):
    def change(rows, calls, index):
        if issue == "service":
            index["service"]["threads"] = calls["identity"]["threads"] = 9
        else:
            index["code"]["adapted_command.py"] = "d" * 64

    opts = trial.options(
        left="base",
        before=trial.acquire(),
        after_order="reverse",
        after=trial.acquire("base", "lp134-reverse", change),
    )
    with pytest.raises(Invalid, match="^wt136_engines$"):
        lab.build(trial.root, **opts)


def test_resealed_report_does_not_replace_measured_native_meter(trial):
    opts = trial.options(after=trial.acquire())
    name = "reseal"
    pin = lab.publish(trial.root, name, **opts)
    out = trial.root / ("wt136-score-" + name) / "comparison.json"
    data = json.loads(lab.storage.locked(out, pin))
    data["after"]["acquisitions"][0]["native"]["wall_ns"] += 1
    modified = encode(data)
    out.write_bytes(modified)
    with pytest.raises(Invalid, match="^wt136_result$"):
        lab.publish(trial.root, name, verify=sha(modified), **opts)
    assert out.read_bytes() == modified
