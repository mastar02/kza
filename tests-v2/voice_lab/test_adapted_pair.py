"""WT136-P / WT190. Real replay and PJ87 scoring with synthetic assets."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import adapted_journey as reader
import adapted_pair as lab
from experiment import Invalid
from hybrid_run import encode, sha
import journey_crops
import test_prompt_pair as demo

series = demo.series
PJ68_GIT, PJ68_PIN = demo.REFERENCES["pj68"]


@pytest.fixture
def trial(series, monkeypatch, tmp_path, request):
    root, cases, specs = series
    wt = tmp_path.resolve()
    relative = "target/release/deps/voice_lab-" + "0" * 16
    binary = wt / relative
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"inert")
    native = getattr(request, "param", "lp134")
    revision, digest = {
        "lp134": (demo.QUIET_GIT, demo.QUIET_PIN),
        "pj68": (PJ68_GIT, PJ68_PIN),
        "pj81": (reader.PJ81, reader.PJ81_BINARY),
    }[native]
    target = dict(git=revision, sha256=digest, test=lab.inputs.TEST, path=relative)
    trace = []

    def head(tree, *args):
        assert (tree, args) == (wt, ("rev-parse", "HEAD"))
        return revision

    def check_target(tree, path, git, pin):
        assert (tree, path, git, pin) == (wt, binary, revision, digest)
        return dict(target)

    monkeypatch.setattr(lab.inputs, "git", head)
    monkeypatch.setattr(lab.inputs, "target", check_target)

    def attest(folder_root, engine):
        assert folder_root == root
        service = dict(
            model_id=reader.wire.MODEL,
            device="cpu",
            arm=engine,
            export=reader.EXPORT,
            weights={"model.bin": sha(encode(engine))},
        )
        return service, ()

    monkeypatch.setattr(reader.command, "attest", attest)
    monkeypatch.setattr(lab.inputs, "native_assets", lambda _: lab.inputs.ASSETS)
    freeze = reader._freeze

    def observed(folder_root, tree, path, engine, options):
        assert (folder_root, tree, path) == (root, wt, binary)
        trace.append((engine, options["arm"], options["order"], options["batch"]))
        return freeze(folder_root, tree, path, engine, options)

    monkeypatch.setattr(reader, "_freeze", observed)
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

    def acquire(engine="base", source=native, mutate=None):
        nonlocal sequence
        result = []
        for rows, calls, options, native in batches(source):
            _, _, fixed, _ = freeze(root, wt, binary, engine, options)
            calls["identity"] = fixed["service"].copy()
            index = dict(fixed, native=native, preflight=sha(encode(fixed)))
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
                before=specs["pj68" if native == "pj81" else native],
            ),
            **changes,
        )

    return SimpleNamespace(
        root=root,
        cases=cases,
        specs=specs,
        acquire=acquire,
        options=options,
        trace=trace,
        binary=binary,
    )


def _cli(options):
    argv = []
    for key, value in options.items():
        argv.append("--" + key.replace("_", "-"))
        argv.extend(value if type(value) is list else [str(value)])
    return argv


def _bracket(rows, calls, index):
    for row in rows:
        end = (row["end_ms"] - row["origin_ms"]) * 1000
        row["events"].append(
            dict(
                event="feed_end", us=end, body=dict(end_before_us=end, end_after_us=end)
            )
        )


@pytest.mark.parametrize("trial", ["pj81"], indirect=True)
@pytest.mark.parametrize("order", ("forward", "reverse"))
def test_wt307_projects_two_authenticated_clocks(trial, order):
    src = "pj68" if order == "forward" else "pj68-reverse"
    config = trial.options(
        left="base",
        right="wla2",
        order=order,
        before=trial.acquire("base", src, mutate=_bracket),
        after=trial.acquire("wla2", src, mutate=_bracket),
    )
    data = json.loads(lab.build(trial.root, **config))
    assert data["plan"] == reader.PJ81_PLAN != reader.PJ68_PLAN
    for entry in (data["before"], data["after"]):
        assert (entry["binary"], entry["sha256"]) == (reader.PJ81, reader.PJ81_BINARY)
        (page,) = entry["acquisitions"]
        clock = page["clock"]
        assert clock["subscribe"] == clock["has_uncertain"] > 0
        assert entry["observation"]["uncertified"] == clock["subscribe"]
        assert entry["counts"]["total"]["bits"]["success"] == 0
        assert clock["timed"] == clock["before"] + clock["uncertain"] + clock["after"]
    assert (
        not data["physical_actions_measured"]
        and not data["production_authorized_by_report"]
    )


@pytest.mark.parametrize("trial", ["pj81"], indirect=True)
def test_wt307_tie_withholds_credit_within_the_historical_last_ms(trial):
    def before(rows, calls, index):
        _bracket(rows, calls, index)
        for row in rows:
            marker = row["events"][-1]
            edge = marker["us"] + 1
            marker["body"] = dict(end_before_us=edge, end_after_us=edge)

    result = json.loads(
        lab.build(
            trial.root,
            **trial.options(
                left="base",
                right="wla1",
                before=trial.acquire("base", "pj68", mutate=before),
                after=trial.acquire("wla1", "pj68", mutate=_bracket),
            ),
        )
    )
    a, b = result["before"], result["after"]
    prior = a["counts"]["total"]["bits"]
    later = b["counts"]["total"]["bits"]
    assert a["observation"] == dict(uncertified=0, withheld=0, added_risk=0)
    assert b["observation"]["withheld"] == prior["success"] > 0 == later["success"]
    assert prior["effect"] == later["effect"] and later["risky"] >= prior["risky"]
    assert result["discard"]


@pytest.mark.parametrize("trial", ["pj81"], indirect=True)
@pytest.mark.parametrize(
    "issue", ("old", "missing", "duplicate", "inverted", "plan", "pin", "driver")
)
def test_wt307_never_treats_an_unverified_clock_as_historical(
    trial, issue, monkeypatch
):
    def damage(rows, calls, index):
        _bracket(rows, calls, index)
        events = rows[-1]["events"]
        if issue == "missing":
            events.pop()
        if issue == "duplicate":
            events.append(events[-1])
        if issue == "inverted":
            events[-1]["body"]["end_before_us"] += 1
        if issue == "plan":
            index["plan"] = reader.PJ68_PLAN

    args = trial.options(
        left="base",
        right="wla1",
        before=trial.acquire("base", "pj68", mutate=_bracket),
        after=trial.acquire("wla1", "pj68", mutate=damage),
    )
    if issue == "old":
        args.update(left="original", before=trial.specs["pj68"])
    if issue == "pin":
        monkeypatch.setattr(lab, "PJ81_BINARY", reader.PJ68_BINARY)
    if issue == "driver":
        monkeypatch.setattr(reader, "PJ81_PLAN", reader.PJ68_PLAN)
    with pytest.raises(Invalid):
        lab.build(trial.root, **args)


@pytest.mark.parametrize("trial", ["pj68"], indirect=True)
@pytest.mark.parametrize("order", ("forward", "reverse"))
def test_wt190_only_pairs_same_native_and_order(trial, order):
    label = "" if order == "forward" else "-reverse"
    args = trial.options(
        order=order,
        before=trial.specs["pj68" + label],
        after=trial.acquire("base", "pj68" + label),
    )
    data = json.loads(lab.build(trial.root, **args))
    assert data["plan"] == reader.PJ68_PLAN != reader.PLAN
    for entry in (data["before"], data["after"]):
        assert entry["binary"] == PJ68_GIT and entry["sha256"] == PJ68_PIN
    assert data["before"]["engine"] == "original" and data["after"]["engine"] == "base"
    assert (
        not data["physical_actions_measured"]
        and not data["production_authorized_by_report"]
    )
    for other in ("lp134" + label, "pj67" + label, "pj68" if label else "pj68-reverse"):
        with pytest.raises(Invalid, match="^wt136_original$"):
            lab.build(trial.root, **dict(args, before=trial.specs[other]))
    other = trial.acquire("base", "pj68" if label else "pj68-reverse")
    with pytest.raises(Invalid, match="^wt136_origin$"):
        lab.build(trial.root, **dict(args, after=other))


@pytest.mark.parametrize("trial", ["pj68"], indirect=True)
def test_wt190_rechecks_producer_and_pair_protocol_separately(trial, monkeypatch):
    config = trial.options(
        left="base", right="wla1", before=trial.acquire(), after=trial.acquire("wla1")
    )
    data = json.loads(lab.build(trial.root, **config))
    assert data["before"]["engine"] == "base" and data["after"]["engine"] == "wla1"

    def mismatched(rows, calls, index):
        index["journey"]["binary"].update(git=demo.QUIET_GIT, sha256=demo.QUIET_PIN)
        index["preflight"] = sha(
            encode({k: v for k, v in index.items() if k not in ("native", "preflight")})
        )

    for side, engine in (("before", "base"), ("after", "wla1")):
        swapped = trial.acquire(engine, mutate=mismatched)
        with pytest.raises(Invalid, match="^wt136_origin$"):
            lab.build(trial.root, **{**config, side: swapped})
    with monkeypatch.context() as patch:
        patch.setattr(lab, "PJ68_BINARY", reader.BINARY)
        with pytest.raises(Invalid, match="^wt190_source$"):
            lab.build(trial.root, **config)
    with monkeypatch.context() as patch:
        patch.setitem(lab.pj.CANDIDATES, PJ68_GIT, "e" * 64)
        with pytest.raises(Invalid, match="^wt190_source$"):
            lab.build(trial.root, **config)
    with monkeypatch.context() as patch:
        patch.setattr(lab, "PJ68_PLAN", reader.PLAN)
        with pytest.raises(Invalid, match="^wt190_source$"):
            lab.build(trial.root, **config)
    with monkeypatch.context() as patch:
        patch.setattr(reader, "PJ68_PLAN", reader.PLAN)
        with pytest.raises(Invalid, match="^wt190_plan$"):
            lab.build(trial.root, **config)
    with monkeypatch.context() as patch:
        patch.setattr(reader.src, "git", lambda *a: demo.REFERENCES["pj67"][0])
        with pytest.raises(Invalid, match="^wt190_checkout$"):
            lab.build(trial.root, **config)
    with monkeypatch.context() as patch:
        patch.delitem(lab.pj.CANDIDATES, PJ68_GIT)
        with pytest.raises(Invalid, match="^wt190_source$"):
            lab.build(trial.root, **config)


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
    assert lab.main([str(root), name, *args]) == 0
    pin, err = capsys.readouterr()
    assert not err and lab.identity.digest(pin.strip())
    output = root / ("wt136-score-" + name) / "comparison.json"
    raw = lab.storage.locked(output, pin.strip())
    report = json.loads(raw)
    assert raw == encode(report)
    assert report["schema"] == "nexa-synthetic-wt136-pair-v1"
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert lab.reader is reader
    assert report["after"]["code_sha256"] == sha(encode(reader._code()))
    assert (
        report["before"]["service_sha256"] == report["after"]["service_sha256"]
    ) == (left == right)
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
            index["service"]["arm"] = "base"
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
    opts = trial.options(
        left="wla1", before=trial.acquire("wla1"), after=trial.acquire()
    )
    first = lab._paths(trial.root, opts["before"], "wla1", "reference")[0][0]
    freeze = reader._freeze
    decode = reader._decode

    def altered_freeze(*args):
        inventory, schedule, fixed, stamps = freeze(*args)
        if issue == "matrix":
            inventory = dict(reversed(inventory.items()))
        elif issue == "row":
            path = first / reader.RECEIPTS
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            rows[0]["speech"] = ["substitution"]
            path.write_bytes(b"".join(map(encode, rows)))
        return inventory, schedule, fixed, stamps

    def altered_decode(*args):
        rows, calls, index = decode(*args)
        if issue == "calls":
            calls["load_ns"] += 1
        elif issue == "meter":
            index["native"]["wall_ns"] += 1
        elif issue in ("late", "binary"):
            path = first / reader.ASR if issue == "late" else trial.binary
            replacement = path.with_suffix(".new")
            replacement.write_bytes(path.read_bytes())
            replacement.chmod(0o600)
            replacement.replace(path)
        return rows, calls, index

    monkeypatch.setattr(reader, "_freeze", altered_freeze)
    monkeypatch.setattr(reader, "_decode", altered_decode)
    error = {"row": "origin", "late": "changed", "binary": "changed"}.get(
        issue, "acquisition"
    )
    with pytest.raises(Invalid, match=f"^wt136_{error}$"):
        lab.publish(trial.root, "changed", **opts)
    assert not (trial.root / "wt136-score-changed").exists()


def test_noncanonical_native_receipts_are_compared_as_ordered_values(trial):
    opts = trial.options(after=trial.acquire())
    [(folder, pin)] = lab._paths(trial.root, opts["after"], "base", "reference")
    path = folder / reader.INDEX
    index = json.loads(lab.storage.locked(path, pin))
    receipts = folder / reader.RECEIPTS
    raw = lab.storage.locked(receipts, index["files"][reader.RECEIPTS])
    # A valid alternate wire encoding, sealed with its own raw digest.
    lines = []
    for line in raw.splitlines():
        row = json.loads(line)
        obj = dict(reversed(row.items()))
        lines.append(
            json.dumps(obj, ensure_ascii=True, separators=(", ", ": ")).encode()
        )
    altered = b"\n".join(lines) + b"\n"
    assert altered != raw
    raw = altered
    receipts.write_bytes(raw)
    index["files"][reader.RECEIPTS] = sha(raw)
    path.write_bytes(encode(index))
    label = opts["after"][0].split("=")[0]
    opts["after"] = [label + "=" + sha(encode(index))]
    data = json.loads(lab.build(trial.root, **opts))
    assert data["delta"]["n"] == 80 and data["delta"]["changed"] == 0
    assert not data["discard"]


@pytest.mark.parametrize("issue", ["cut", "omission", "order", "type", "absent"])
def test_returned_batch_must_match_unchanged_sealed_receipts(trial, issue, monkeypatch):
    opts = trial.options(after=trial.acquire())
    [(folder, pin)] = lab._paths(trial.root, opts["after"], "base", "reference")
    stamp = lab.run._stamp(trial.root, folder)
    replay = reader._replay
    seen = []

    def altered(*args):
        cases, rows, calls, index = replay(*args)
        assert sha(encode(index)) == pin
        seen.append(len(rows))
        # Change only the mutable result after all reader checks passed.
        if issue == "absent":
            rows = None
        elif issue == "omission":
            rows.pop()
        elif issue == "order":
            rows[0], rows[1] = rows[1], rows[0]
        else:
            row = next(r for r in rows if r["house"]["posts"])
            pub = next(e["body"] for e in row["events"] if e["event"] == "publication")
            assert pub["leading_speech_cut"] is False
            pub["leading_speech_cut"] = True if issue == "cut" else 0
        return cases, rows, calls, index

    monkeypatch.setattr(reader, "_replay", altered)
    with pytest.raises(Invalid, match="^wt136_receipts$"):
        lab.publish(trial.root, "returned", **opts)
    assert seen == [80] and lab.run._stamp(trial.root, folder) == stamp
    assert not (trial.root / "wt136-score-returned").exists()


def test_cli_does_not_echo_or_accept_overrides(trial, capsys):
    args = [str(trial.root), "invalid", *_cli(trial.options(after=trial.acquire()))]
    for extra in (
        ["--wt", "/sensitive"],
        ["--left", "wla2"],
        ["--order", "reverse"],
        ["--after", "secret"],
        ["--verify", "0" * 64, "--verify", "1" * 64],
        ["--unexpected"],
        ["--secret=sensitive"],
        ["--right", "sensitive"],
        ["--order", "secret"],
        ["--before", "secret", "--binary", "/sensitive"],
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
def test_real_verifier_rejects_resealed_service_or_driver(trial, issue):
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
    with pytest.raises(Invalid, match="^wt136_origin$"):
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


def test_help_is_a_successful_read_only_command(capsys):
    assert lab.main(["--help"]) == 0
    out, err = capsys.readouterr()
    assert not err and out.startswith("usage: adapted_pair ROOT LABEL")
    assert "--before" in out and "--after" in out and "--wt" in out


@pytest.mark.parametrize("left", ["original", "wla1"])
def test_distinct_engines_must_not_reuse_service_identity(trial, monkeypatch, left):
    # Corrupt only the projected identity after both valid series were scored.
    genuine = lab._adapted
    previous = lab.pair.READS

    def conflate(*args):
        nonlocal previous
        meta, bits, readings = genuine(*args)
        if meta["engine"] == "base":
            meta["service_sha256"] = previous
        else:
            previous = meta["service_sha256"]
        return meta, bits, readings

    monkeypatch.setattr(lab, "_adapted", conflate)
    before = trial.specs["lp134"] if left == "original" else trial.acquire(left)
    with pytest.raises(Invalid, match="^wt136_engines$"):
        lab.build(
            trial.root, **trial.options(left=left, before=before, after=trial.acquire())
        )


@pytest.mark.parametrize("issue", ["path", "callable", "digest", "late"])
def test_reader_identity_cannot_drift_during_replay(
    trial, issue, monkeypatch, tmp_path
):
    opts = trial.options(after=trial.acquire())
    original = reader._code
    filename = Path(reader.__file__)

    def wrong_digest():
        return {**original(), filename.name: "f" * 64}

    if issue == "path":
        other = tmp_path / filename.name
        other.write_bytes(filename.read_bytes())
        monkeypatch.setattr(reader, "__file__", str(other))
    elif issue == "callable":
        monkeypatch.setattr(
            reader, "verified", lambda *args: pytest.fail("foreign reader")
        )
    elif issue == "digest":
        monkeypatch.setattr(reader, "_code", wrong_digest)
    else:
        # The scorer also calls delta.compare while scoring each arm.
        # Wait until both arms have been authenticated and paired.
        routes = lab.pair._routes

        def replace(*args):
            result = routes(*args)
            monkeypatch.setattr(reader, "_code", wrong_digest)
            return result

        monkeypatch.setattr(lab.pair, "_routes", replace)

    with pytest.raises(Invalid, match="^wt136_source$"):
        lab.publish(trial.root, "drift", **opts)
    assert bool(trial.trace) == (issue == "late")
    assert not (trial.root / "wt136-score-drift").exists()


@pytest.mark.parametrize("issue", ["repeat", "historical", "label"])
def test_projected_label_and_repeat_require_the_actual_service(
    trial, monkeypatch, issue
):
    genuine = lab._adapted

    def drift(*args):
        meta, bits, readings = genuine(*args)
        if meta["options"]["order"] == "forward":
            if issue == "repeat":
                meta["service_sha256"] = sha(b"different service")
            elif issue == "historical":
                meta["service_sha256"] = lab.pair.READS
            else:
                meta["engine"] = "wla2"
        return meta, bits, readings

    monkeypatch.setattr(lab, "_adapted", drift)
    opts = trial.options(left="base", before=trial.acquire())
    if issue == "repeat":
        opts.update(after=trial.acquire("base", "lp134-reverse"), after_order="reverse")
    else:
        opts.update(right="wla1", after=trial.acquire("wla1"))
    with pytest.raises(Invalid, match="^wt136_engines$"):
        lab.build(trial.root, **opts)
