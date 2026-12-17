"""SF-W2-R. Miniature synthetic MA1, real capture binding, no device or ASR."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import dual_phase_reads as r
import test_dual_phase_events as events
import test_ma1_reserve as reserve
from experiment import Invalid
from fresh_bank import publish
from hybrid_run import encode, sha

mini = reserve.mini
GRID = r.ma.ma.grid
LABEL = "rc52sf2n1a"
GIT = "3" * 40


def test_native_is_bound_to_the_recorded_producer_not_the_current_checkout(monkeypatch):
    def source(command, **kwargs):
        assert command == [
            "git",
            "--no-replace-objects",
            "cat-file",
            "blob",
            r.PRODUCER + ":crates/nexa-audiod/tests/voice_lab/dual_phase.rs",
        ]
        assert kwargs["cwd"] == r.exp.ROOT and kwargs["check"]
        assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"
        assert kwargs["env"]["GIT_ALLOW_PROTOCOL"] == ""
        return SimpleNamespace(stdout=b"synthetic producer")

    monkeypatch.setattr(
        r, "subprocess", SimpleNamespace(**{**vars(r.subprocess), "run": source})
    )
    assert r._producer_digest() == sha(b"synthetic producer")


@pytest.mark.parametrize("fault", [OSError, r.subprocess.SubprocessError])
def test_missing_producer_cannot_fall_back_to_a_reader_checkout(monkeypatch, fault):
    def missing(*_args, **_kw):
        raise fault("private detail")

    monkeypatch.setattr(
        r, "subprocess", SimpleNamespace(**{**vars(r.subprocess), "run": missing})
    )
    with pytest.raises(Invalid, match="^sfw2_protocol$"):
        r._producer_digest()


READY = [3200, 46, 10]


def native(cases, tag):
    order, arm = tag.split("-")
    rows = [events.idle(case) | dict(phase_arm=arm) for case in cases.values()]
    # Shared intervals, different delivery metadata. Within-case order never
    # reverses. One additional per-arm interval of equal duration is distinct.
    events.publish(rows[0], kind=1, first=12, last=43, tick=34)
    second = events.publish(rows[0], kind=5, first=49, last=84, tick=66)
    second["shadow_ms"] = 12 if arm == "single" else 25
    start = 14 if arm == "single" else 15
    events.publish(rows[1], kind=5, first=start, last=start + 40)
    events.publish(rows[4], kind=1)
    if order == "reverse":
        rows.reverse()
    return b"".join(map(encode, rows))


def repin(lab):
    data = b"".join(
        f"{sha(f.read_bytes())}  {f.name}\n".encode() for f in lab.files.values()
    )
    lab.header.write_bytes(data)
    lab.header.chmod(0o600)
    lab.pin = sha(data)


def args(lab, order="forward"):
    return (lab.root, LABEL, lab.pin, order, lab.root / ("sfw2-r1-" + order))


def no_engine(*args, **kwargs):
    pytest.fail("engine called during verification")


@pytest.fixture
def lab(mini, monkeypatch):
    root, bank = mini
    # Keep miniature archives usable outside a Git clone. Freeze the fake
    # producer before any mutation of the reader's expected digest.
    actual = r.NATIVE
    monkeypatch.setattr(r, "_producer_digest", lambda: actual)
    root.chmod(0o700)
    # Reuse the artificial source double only. Verify all eight waveforms,
    # the recipe, digests, native order, trace, clip positions and report.
    # Use two profiles on two pairs so every reported stratum is nonempty.
    labels = list(GRID())
    subset = labels[:2] + labels[4:6] + labels[80:82] + labels[84:86]
    monkeypatch.setattr(r.ma.ma, "grid", lambda: iter(subset))
    pin = r.ma.ma.freeze(root, bank)
    cases, inventory = r.ma.ma.verify(root, bank, pin)
    monkeypatch.setattr(r.ma, "MANIFEST", pin)
    monkeypatch.setattr(r.ma, "PINS", inventory)
    folder = root / "rc47ma1b1"
    folder.mkdir(mode=0o700)
    asset = root / "fixture-model"
    publish(asset, b"synthetic-only")
    weights = f"{sha(asset.read_bytes())}  {asset.name}\n".encode()
    publish(folder / "inputs.sha", weights)
    monkeypatch.setattr(r.ma, "INPUTS", sha(weights))
    files = {}
    for tag in ("forward-single", "forward-dual", "reverse-dual", "reverse-single"):
        files[tag] = root / f"sfw2-{LABEL}-{tag}.jsonl"
        publish(files[tag], native(cases, tag))

    t = SimpleNamespace(
        root=root,
        bank=bank,
        cases=cases,
        asset=asset,
        files=files,
        header=root / (LABEL + ".sha256"),
        calls=[],
        commit=GIT,
        stamp=1,
    )
    repin(t)

    def version(argv):
        assert argv[0] == "git" and argv[1] in {"status", "rev-parse"}
        return t.commit if argv[1] == "rev-parse" else ""

    def fake(model, worker, view, cell):
        assert (model, worker, cell) == ("model", "worker", "000")
        t.calls.append(view.copy())
        return (
            dict(
                text="test-" + sha(view),
                compression_ratio=1.0,
                avg_logprob=-0.3,
                no_speech_prob=0.0,
            ),
            dict(worker_ms=3, wall_ms=3.1, cpu_ms=1.25),
        )

    monkeypatch.setattr(r.exp, "version", version)
    br = r.ks.br
    monkeypatch.setattr(br.fa, "_packages", lambda: {"artificial": "1"})
    monkeypatch.setattr(br.si, "weights", lambda _: {"synthetic": t.stamp})
    monkeypatch.setattr(br.fa, "_environment", lambda: None)
    monkeypatch.setattr(
        br.fa,
        "_model",
        lambda _: ("model", dict(before=[4700, 45, 1], load_ms=5.0, ready=READY)),
    )
    monkeypatch.setattr(br.fa, "_worker", lambda: "worker")
    monkeypatch.setattr(br.fa, "_invoke", fake)
    monkeypatch.setattr(br.fa, "_sample", lambda: READY)
    monkeypatch.setattr(br.recognize, "gpu_mib", lambda: 123)
    return t


def lines(raw):
    return [json.loads(line) for line in raw.splitlines()]


@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_inference_and_offline_audit_preserve_case_arm_and_clip_order(
    lab, monkeypatch, order
):
    request = args(lab, order)
    cases, captures, columns, report = r.run(*request)
    expected = list(lab.cases)
    arms = ["single", "dual"]
    if order == "reverse":
        expected.reverse()
        arms.reverse()
    assert list(cases) == expected and list(captures) == list(columns) == arms
    assert report["order"] == order and report["capture"]["seal"] == lab.pin
    assert report["capture"]["files"] == {
        tag: sha(p.read_bytes()) for tag, p in lab.files.items()
    }
    assert report["dependencies"]["DUAL_PHASE.md"] == r.PLAN
    assert report["dependencies"]["dual_phase.rs"] == r.NATIVE
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert (report["signals"], report["deliveries"], report["unique_pairs"]) == (
        8,
        8,
        5,
    )
    assert len(lab.calls) == 10
    expected_calls = []
    for i, key in enumerate(expected):
        signal = r.ep.pcm((lab.bank / (key + ".wav")).read_bytes(), cases[key])
        seen = set()
        for arm in arms:
            event = captures[arm][i]
            assert event["id"] == key
            for c in event["clips"]:
                bounds = c["start"], c["end"]
                if bounds not in seen:
                    seen.add(bounds)
                    expected_calls.append(signal[slice(*bounds)])
    for i, wave in enumerate(expected_calls):
        np.testing.assert_array_equal(lab.calls[2 * i], wave)
        np.testing.assert_array_equal(lab.calls[2 * i + 1], np.pad(wave, (5120, 0)))
    for arm in arms:
        rows = lines(columns[arm])
        assert [(r["id"], r["clip"]) for r in rows] == [
            (e["id"], j) for e in captures[arm] for j in range(len(e["clips"]))
        ]
        seq = [row for row in rows if row["id"] == next(iter(lab.cases))]
        assert [row["kind"] for row in seq] == [1, 5]
        assert seq[1]["shadow_ms"] == (12 if arm == "single" else 25)
        assert all(
            row["reread_padding_ms"] == 320 and len(row["reads"]) == 2 for row in rows
        )
    assert encode(report) == (request[-1] / r.REPORT).read_bytes()
    monkeypatch.setattr(r.ks, "_decode", no_engine)
    audited = r.run(*request, sha(encode(report)))
    assert audited == (cases, captures, columns, report)
    assert [list(mapping) for mapping in audited[:2]] == [expected, arms]


def test_reverse_column_iteration_matches_acquisition_on_reopen(
    lab, monkeypatch, capsys
):
    request = args(lab, "reverse")
    assert r.main(list(map(str, request))) == 0
    seal = sha((request[-1] / r.REPORT).read_bytes())
    assert capsys.readouterr() == (seal + "\n", "")
    monkeypatch.setattr(r.ks, "_decode", no_engine)
    _, captures, columns, _ = r.run(*request, seal)
    # Dict equality ignores the arm order even when all bytes agree.
    assert tuple(columns) == tuple(captures) == ("dual", "single")


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("label", "sfw2_pins"),
        ("bad_pin", "sfw2_pins"),
        ("foreign_pin", "ac7_seal"),
        ("header_order", "sfw2_hashes"),
        ("partial_header", "sfw2_hashes"),
        ("opposite_pass", "sfw2_hashes"),
        ("missing", "ac7_private"),
        ("perms", "ac7_private"),
        ("wrong_arm", "sfw2_arm"),
        ("wrong_order", "ea1_order"),
        ("inventory", "ma1_inventory"),
        ("wave", "ma1_wave"),
        ("weight_list", "ac7_seal"),
        ("weights", "sfw2_weights"),
        ("protocol", "sfw2_protocol"),
        ("native", "sfw2_protocol"),
        ("reader_without_seal", "sfw2_seal"),
        ("order_out", "sfw2_destination"),
    ],
)
def test_generation_requires_both_passes_inventory_pins_and_order(
    lab, monkeypatch, fault, reason
):
    bad = lab.files["reverse-dual"]
    reader = None
    if fault == "header_order" or fault == "partial_header":
        lines = lab.header.read_bytes().splitlines(keepends=True)
        if fault == "header_order":
            lines.reverse()
        else:
            lines.pop()
        lab.header.write_bytes(b"".join(lines))
        lab.pin = sha(lab.header.read_bytes())
    if fault == "opposite_pass":
        bad.write_bytes(bad.read_bytes() + b"\n")
    if fault == "missing":
        bad.unlink()
    if fault == "perms":
        bad.chmod(0o644)
    if fault in ("wrong_order", "wrong_arm"):
        bad.write_bytes(
            native(
                lab.cases,
                "forward-dual" if fault == "wrong_order" else "reverse-single",
            )
        )
        repin(lab)
    if fault == "inventory":
        monkeypatch.setattr(r.ma, "PINS", "1" * 64)
    if fault == "wave":
        # This control has no publications in either arm.
        f = lab.bank / (next(reversed(lab.cases)) + ".wav")
        raw = f.read_bytes()
        f.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    if fault == "weight_list":
        (lab.root / "rc47ma1b1" / "inputs.sha").write_bytes(b"foreign-list")
    if fault == "weights":
        lab.asset.write_bytes(b"wrong")
    if fault in ("protocol", "native"):
        monkeypatch.setattr(r, "PLAN" if fault == "protocol" else "NATIVE", "1" * 64)
    if fault == "reader_without_seal":
        reader = GIT
    argv = list(args(lab))
    if fault == "label":
        argv[1] = "../" + LABEL
    if fault == "foreign_pin":
        argv[2] = "f" * 64
    if fault == "bad_pin":
        argv[2] = "!"
    if fault == "order_out":
        argv[3] = "reverse"
    monkeypatch.setattr(r.ks, "_decode", no_engine)
    with pytest.raises(Invalid, match="^" + reason + "$"):
        r.run(*argv, reader=reader)
    assert not lab.calls and not argv[-1].exists()


@pytest.fixture
def saved(lab, monkeypatch):
    request = args(lab)
    _, _, _, report = r.run(*request)
    lab.out = request[-1]
    lab.report = lab.out / r.REPORT
    lab.seal = sha(encode(report))
    monkeypatch.setattr(r.ks, "_decode", no_engine)
    return lab


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("reversed_column", "ep_binding"),
        ("swap_shared_response", "ep_binding"),
        ("reread_swapped", "ep_binding"),
        ("reread_missing", "wrong_turbo_clip"),
        ("bad_model", "bad_turbo_read"),
        ("tail", "ep_binding"),
        ("id", "ep_binding"),
        ("clip_index", "ep_binding"),
        ("truncated", "sfw2_evidence"),
        ("ordinal_bool", "sfw2_evidence"),
        ("load_bool", "sfw2_evidence"),
        ("counts", "ep_report"),
        ("dependency", "ep_report"),
        ("arm_pin", "ep_report"),
        ("duplicate_key", "sfw2_report"),
    ],
)
def test_audit_rejects_even_consistently_resealed_mutations(saved, fault, reason):
    file = saved.out / "dual.jsonl"
    info = json.loads(saved.report.read_bytes())
    records = lines(file.read_bytes())
    first, second = records[:2]
    if fault == "reversed_column":
        records.reverse()
    if fault == "swap_shared_response":
        # Keep the ids, metadata and ordinal numbers intact. The matching
        # single intervals still carry the independently bound pair.
        assert first["reads"] != second["reads"]
        first["reads"], second["reads"] = second["reads"], first["reads"]
    if fault == "reread_swapped":
        first["reads"].reverse()
    # Use the distinct interval for format errors, so that a mismatch
    # with a shared answer cannot mask missing validation of that answer.
    if fault == "reread_missing":
        records[2]["reads"].pop()
    if fault == "bad_model":
        records[2]["reads"][1]["model_id"] = "other"
    if fault == "tail":
        first["command_tail"] = "unknown"
    if fault == "id":
        first["id"] = records[-1]["id"]
    if fault == "clip_index":
        second["clip"] = 0
    if fault == "truncated":
        records.pop()
    data = b"".join(map(encode, records))
    file.write_bytes(data)
    info["files"]["dual"] = sha(data)
    if fault == "ordinal_bool":
        info["samples"][0][0] = False
    if fault == "load_bool":
        info["load"]["load_ms"] = True
    if fault == "counts":
        info["unique_pairs"] += 1
    if fault == "dependency":
        info["dependencies"]["dual_phase.rs"] = "d" * 64
    if fault == "arm_pin":
        info["capture"]["files"]["reverse-single"] = "e" * 64
    body = encode(info)
    if fault == "duplicate_key":
        body = b'{"order":"forward",' + body[1:]
    assert sha(body) != saved.seal
    saved.report.write_bytes(body)
    with pytest.raises(Invalid, match="^" + reason + "$"):
        r.run(*args(saved), sha(body))


def test_reader_pin_is_for_verification_only_and_cannot_substitute_a_report(saved):
    request = args(saved)
    saved.commit = "2" * 40
    for reader in (None, saved.commit):
        with pytest.raises(Invalid, match="^ep_report$"):
            r.run(*request, saved.seal, reader=reader)
    assert r.run(*request, saved.seal, reader=GIT)[3]["source"]["git"] == GIT
    with pytest.raises(Invalid, match="^ac7_seal$"):
        r.run(*request, "0" * 64, reader=GIT)
    with pytest.raises(Invalid, match="^sfw2_new$"):
        r.run(*request)


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "perms", "foreign", "bad_pin", "tag", "late"]
)
def test_cli_rejects_incomplete_or_wrong_outputs_without_contents(saved, capsys, fault):
    argv = list(map(str, args(saved)))
    assert r.main([*argv, "--seal", saved.seal]) == 0
    assert capsys.readouterr() == (saved.seal + "\n", "")
    f = saved.out / "single.jsonl"
    seal = saved.seal
    if fault == "missing":
        f.unlink()
    if fault == "extra":
        publish(saved.out / "extra", b"sentinel")
    if fault == "perms":
        f.chmod(0o644)
    if fault == "foreign":
        seal = "0" * 64
    if fault == "bad_pin":
        seal = "1"
    if fault == "tag":
        argv[1] = "other"
    if fault == "late":
        # A unique interval has no second receipt. Its bytes are still
        # authenticated by the pre-existing external report seal.
        records = lines(f.read_bytes())
        records[2]["reads"][0]["text"] = "hidden-sentinel"
        f.write_bytes(b"".join(map(encode, records)))
    assert r.main([*argv, "--seal", seal]) == 1
    assert capsys.readouterr() == ("", "sfw2_reads_failed\n")


@pytest.mark.parametrize("fault", ["source", "weights", "native"])
def test_last_read_drift_blocks_publication(lab, monkeypatch, fault):
    decode = r.ks._decode

    def mutate(*a):
        result = decode(*a)
        if fault == "source":
            lab.commit = "9" * 40
        elif fault == "weights":
            lab.stamp += 1
        else:
            lab.files["reverse-single"].write_bytes(b"sentinel")
        return result

    monkeypatch.setattr(r.ks, "_decode", mutate)
    request = args(lab)
    with pytest.raises(
        Invalid, match="^sfw2_hashes$" if fault == "native" else "^sfw2_drift$"
    ):
        r.run(*request)
    assert len(lab.calls) == 10 and not request[-1].exists()


def test_publication_is_reopened_after_storage_before_success(lab, monkeypatch):
    store = r.stage.store_new

    def alter(root, out, files):
        store(root, out, files)
        (out / "dual.jsonl").write_bytes(b"damage\n")

    monkeypatch.setattr(r.stage, "store_new", alter)
    with pytest.raises(Invalid, match="^sfw2_published$"):
        r.run(*args(lab))
