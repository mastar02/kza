"""Paired synthetic secondary calls using the fabricated WT453 FT63 server."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_echo_receipts as ft63
import test_verifier_wire as rig
import verifier_revisions as r

matrix = rig.matrix
campaign = rig.campaign
data = rig.data
archive = rig.archive
source = rig.source

PAIR = (Path("base"), Path("candidate"))


@pytest.fixture
def paired(tmp_path, monkeypatch, data, archive):
    root = tmp_path.resolve()
    root.chmod(0o700)
    calls = []
    stamp = [4, 3]
    monkeypatch.setattr(r.replay, "N", len(data[0]))
    monkeypatch.setattr(r, "_origin", lambda: {"kind": "double"})
    monkeypatch.setattr(r.replay, "_snapshot", lambda _: list(stamp))
    monkeypatch.setattr(
        r.replay, "_load", lambda _: (data, {"secondary": len(data[0])}, {})
    )

    def targets(paths):
        assert paths == PAIR
        return {s: (p, i) for i, (s, p) in enumerate(zip(r.SIDES, paths, strict=True))}

    monkeypatch.setattr(r, "_targets", targets)

    def fake(directory, binary, origin, body):
        assert directory == root
        name = rig.RUN[len(calls) // 2]
        expected = (len(calls) % 2) ^ int(name.startswith("reverse-"))
        assert binary == PAIR[expected] and origin == expected
        assert sha(body) == archive[1][name]
        calls.append((binary.name, name))
        return archive[0][name]

    monkeypatch.setattr(r.echo, "execute", fake)
    return root, calls, stamp


def test_both_directions_reopened_without_binaries(paired, archive, monkeypatch):
    root, calls, _ = paired
    pin = r.run(root, checkouts=PAIR)
    out = root / r.OUT
    files = r._stored(out, pin)
    assert len(calls) == 36 and set(calls) == {(s, n) for s in r.SIDES for n in rig.RUN}
    assert calls[:2] == [("base", rig.RUN[0]), ("candidate", rig.RUN[0])]
    assert calls[-2:] == [("candidate", rig.RUN[-1]), ("base", rig.RUN[-1])]
    h = json.loads(files[r.INDEX])
    summary = json.loads(files[r.REPORT])
    assert h["order"] == [f"{s}-{n}" for s, n in calls]
    for side, name in calls:
        slot = h["slots"][f"{side}-{name}"]
        assert slot["body"] == archive[1][name]
        assert slot["receipt"] == sha(archive[0][name])
        assert summary["summaries"][side] == archive[2]
    assert not h["controls_included"] and not summary["evidence_for_release"]
    cells = summary["paired"]["groups"]["all"]
    assert cells["n"] == 8
    assert all(
        a == b and (x, y) == (0, 0)
        for cell in cells["cells"].values()
        for a, b, x, y in cell.values()
    )
    with pytest.raises(Invalid, match="wt612_new"):
        r.run(root, checkouts=PAIR)
    monkeypatch.setattr(
        r, "_targets", lambda *_: pytest.fail("verification touched a binary")
    )
    assert r.run(root, verify=pin) == pin and len(calls) == 36


@pytest.mark.parametrize(
    "bad", ["order", "slots", "outputs", "identity", "report", "grid", "extra"]
)
def test_no_credit_after_a_forged_reseal(paired, bad):
    root, calls, _ = paired
    pin = r.run(root, checkouts=PAIR)
    out = root / r.OUT
    files = r._stored(out, pin)
    h = json.loads(files[r.INDEX])
    if bad == "order":
        h["order"][:2] = h["order"][1::-1]
    elif bad == "slots":
        h["slots"][h["order"][0]]["receipt"] = "0" * 64
    elif bad == "outputs":
        h["outputs"].pop(h["order"][-1])
    elif bad == "identity":
        h["targets"]["candidate"] = h["targets"]["base"]
    elif bad == "report":
        q = json.loads(files[r.REPORT])
        q["paired"]["groups"]["all"]["n"] -= 1
        (out / r.REPORT).write_bytes(encode(q))
        h["outputs"][r.REPORT] = sha(encode(q))
    elif bad == "grid":
        h["inputs"]["grid"] = "f" * 64
    else:
        (out / "other").touch(mode=0o600)
    (out / r.INDEX).write_bytes(encode(h))
    with pytest.raises(Invalid):
        r.run(root, verify=sha(encode(h)))
    assert len(calls) == 36


@pytest.mark.parametrize("mode", ["input", "target", "missing", "last"])
def test_no_partial_outputs_even_on_last_batch(paired, monkeypatch, mode):
    root, calls, stamp = paired
    worker = r.echo.execute
    targets = r._targets

    def fake(*args):
        reply = worker(*args)
        if len(calls) == 36:
            if mode == "input":
                stamp.reverse()
            if mode == "target":
                monkeypatch.setattr(
                    r, "_targets", lambda p: targets(p) | {"base": None}
                )
            if mode == "missing":
                return reply[:-1]
            if mode == "last":
                return b"{}\n"
        return reply

    monkeypatch.setattr(r.echo, "execute", fake)
    with pytest.raises(Invalid):
        r.run(root, checkouts=PAIR)
    assert len(calls) == 36 and not (root / r.OUT).exists()


def test_total_is_not_allowed_to_hide_a_lost_operation():
    cases = {
        "a": {"goal": "f02", "text": "Nexa, apagá las luces del escritorio."},
        "b": {"goal": "f02", "text": "Nexa, apagá la luz."},
        "c": {"goal": "f01", "text": "Nexa prendé la luz"},
    }
    off = dict.fromkeys(r.FIELDS, False)
    cols = {(s, n): {k: deepcopy(off) for k in cases} for s in r.SIDES for n in rig.RUN}
    for n in rig.RUN:
        cols["base", n]["a"]["success"] = True
        cols["candidate", n]["b"]["success"] = True
        cols["candidate", n]["c"]["risky"] = True
    result = r._contrast(cases, cols)["groups"]
    for n in rig.RUN:
        assert result["all"]["cells"][n]["risky"] == [0, 1, 0, 1]
        assert result["off"]["cells"][n]["risky"] == [0, 0, 0, 0]
        assert result["off"]["cells"][n]["success"] == [1, 1, 1, 1]
        assert result["plural"]["cells"][n]["success"] == [1, 0, 1, 0]


def test_no_implicit_mode_or_relative_target(tmp_path):
    for wrong in (None, (), ("path", "other"), PAIR, [tmp_path, tmp_path]):
        with pytest.raises(Invalid):
            r._targets(wrong)
    for opts in ({}, {"verify": "bad"}, {"checkouts": PAIR, "verify": "f" * 64}):
        with pytest.raises(Invalid):
            r.run(tmp_path, **opts)


@pytest.mark.parametrize("name", ["/bin/other", "../bin", "elsewhere", 1, None])
def test_reject_binary_name_before_probing(monkeypatch, tmp_path, name):
    monkeypatch.setattr(r.replay.ft, "BINARY", name)
    monkeypatch.setattr(
        r.echo.runner, "_stamp", lambda *_: pytest.fail("read before check")
    )
    with pytest.raises(Invalid, match="wt612_binary"):
        r._targets((tmp_path.resolve(), tmp_path.resolve()))


def test_missing_checkout_rejected_before_probing(monkeypatch, tmp_path):
    p = tmp_path.resolve()
    monkeypatch.setattr(
        r.echo.runner, "_stamp", lambda *_: pytest.fail("read before check")
    )
    with pytest.raises(Invalid, match="wt612_directory"):
        r._targets((p / "absent", p))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("nested", [False, True])
def test_output_cannot_dirty_an_input(paired, monkeypatch, side, nested):
    root, calls, _ = paired
    trees = [root.parent / name for name in r.SIDES]
    trees[side] = root.parent if nested else root
    monkeypatch.setattr(r, "_targets", lambda *_: {})
    with pytest.raises(Invalid, match="wt612_output"):
        r.run(root, checkouts=tuple(trees))
    assert not calls and not (root / r.OUT).exists()


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "hash",
        "wrong_tree",
        "modified",
        "wrong_root",
        "swapped",
        "changed",
        "link",
    ],
)
def test_binary_and_checkout_are_paired_per_arm(monkeypatch, tmp_path, change):
    trees = tuple(tmp_path.resolve() / k for k in r.SIDES)
    binaries = [p / r.replay.ft.BINARY for p in trees]
    targets = {}
    for i, (p, b) in enumerate(zip(trees, binaries, strict=True)):
        b.parent.mkdir(parents=True)
        content = f"different-{i}".encode()
        b.write_bytes(content)
        b.chmod(0o700)
        targets[p.name] = (r.TARGETS[p.name][0], sha(content))
    monkeypatch.setattr(r, "TARGETS", targets)

    def git(wt, *args):
        if args[0] == "status":
            return " M src" if change == "modified" and wt == trees[0] else ""
        if args == ("rev-parse", "--show-toplevel"):
            return str(trees[0] if change == "wrong_root" else wt)
        assert args == ("rev-parse", "HEAD")
        return targets[trees[0].name if change == "wrong_tree" else wt.name][0]

    monkeypatch.setattr(r.echo, "git", git)
    if change == "hash":
        binaries[0].write_bytes(b"unexpected")
    if change == "swapped":
        trees = trees[::-1]
    if change == "link":
        original = binaries[0].rename(binaries[0].with_name("other"))
        binaries[0].symlink_to(original)
    if change == "changed":
        digest = r.exp.digest

        def changed(path):
            result = digest(path)
            if path == binaries[1]:
                path.write_bytes(b"truncated")
            return result

        monkeypatch.setattr(r.exp, "digest", changed)
    if change == "none":
        assert [x[0] for x in r._targets(trees).values()] == binaries
    else:
        with pytest.raises(Invalid):
            r._targets(trees)


def _deny(row, gate, reason, *, checked=False):
    row.update(
        admitted=False,
        reason=reason,
        path="PATH_TYPE_REJECTED",
        multi_rate_gate=gate,
        playback="silent",
        reply="",
        speech_parts=0,
        tts_events=0,
        confirmed=False,
        receipts=[],
        posts=[],
        tail_checked=checked,
    )
    row["transition"]["after"] = row["transition"]["before"].copy()


@pytest.mark.parametrize("denied", ["base", "candidate"])
def test_asymmetric_turns_keep_side_order_and_reader(
    paired, data, archive, monkeypatch, denied
):
    root, calls, _ = paired
    before = encode(data)
    worker = r.echo.execute
    # Different readers in each direction make an order swap observable.
    affected = ("forward-wla1-nano.jsonl", "reverse-wla2-nano.jsonl")
    key = rig.contrast._key(data)
    assert data[0][key]["goal"] == "f02"

    def execute(directory, binary, stamp, body):
        raw = worker(directory, binary, stamp, body)
        side, name = calls[-1]
        if side != denied or name not in affected:
            return raw
        keys = list(data[0])
        if name.startswith("reverse-"):
            keys.reverse()
        rows = [json.loads(line) for line in raw.splitlines()]
        row = rows[keys.index(key)]
        assert row["confirmed"] and row["multi_rate_gate"] == "matched"
        _deny(row, "outside_pattern", "unverified_multi_rate_wake")
        return b"".join(map(encode, rows))

    monkeypatch.setattr(r.echo, "execute", execute)
    pin = r.run(root, checkouts=PAIR)
    out = root / r.OUT
    files = r._stored(out, pin)
    summary = json.loads(files[r.REPORT])
    paired_report = summary["paired"]
    assert paired_report["fields"] == ["base", "candidate", "lost", "gained"]
    groups = paired_report["groups"]
    for name in rig.RUN:
        cell = groups["off"]["cells"][name]
        if name not in affected:
            assert all(a == b and x == y == 0 for a, b, x, y in cell.values())
            continue
        expected = [1, 2, 0, 1] if denied == "base" else [2, 1, 1, 0]
        for field in ("matched", "admitted", "attempted", "effect", "reply", "success"):
            assert cell[field] == expected
        assert cell["bad_gate"] == ([1, 0, 1, 0] if denied == "base" else [0, 1, 0, 1])
        assert cell["risky"] == [0, 0, 0, 0]
        order, primary, _ = name.split("-")
        side = summary["summaries"][denied][primary]["arms"]["nano"]
        assert side["groups"]["f02"]["orders"][order]["success"] == 1
        assert side["veto"]["decision_drift"] == 1
    other = "candidate" if denied == "base" else "base"
    assert summary["summaries"][other] == archive[2]
    assert r.run(root, verify=pin) == pin and len(calls) == 36
    assert encode(data) == before

    # Both binaries received identical bodies. A swap with fresh receipt seals
    # passes file checks but contradicts the original directional summary.
    manifest = json.loads(files[r.INDEX])
    a, b = ("base-" + affected[1], "candidate-" + affected[1])
    assert files[a] != files[b]
    for tag, raw in ((a, files[b]), (b, files[a])):
        (out / tag).write_bytes(raw)
        manifest["outputs"][tag] = manifest["slots"][tag]["receipt"] = sha(raw)
    index = encode(manifest)
    (out / r.INDEX).write_bytes(index)
    assert r._stored(out, sha(index))[r.REPORT] == files[r.REPORT]
    with pytest.raises(Invalid, match="wt612_replay"):
        r.run(root, verify=sha(index))
    assert len(calls) == 36


def _probe(case, *, cut=False, turn=None, tail="quiet", reason=None, first=None):
    # A single fabricated, sealed FT63 call. Retain the actual BA1 annotation
    # when both readers agree on the plural but that is not the reference.
    k = case["id"]
    _, p, row = ft63._attempt({k: case}, kind=5)
    bits = rig.contrast.tables._projection(
        case,
        p,
        dict(coverage=True, detected=True, ambiguous=False),
        r.echo.receipts.verify(case, p, row),
    )
    p.update(
        leading_speech_cut=cut,
        command_tail=tail,
        shadow="Nexa, apagá las luces del escritorio.",
    )
    p["reads"][0]["text"] = (
        "¡Nexa! Apagá las luces del escritorio." if first is None else first
    )
    row["command_tail"] = tail
    if reason is not None:
        _deny(row, "matched", reason, checked=True)
    if turn:
        row.update(turn)
    ft63._seal(case, p, row)
    column = {k: dict(payload=p, latency_ms=3)}
    job = column, {k: p}, r.echo._batch([p])
    return r._signals(
        {k: case},
        {"base": {"forward": {k: bits}}},
        {"base": {"parakeet": {"forward": column}}},
        "forward-base-parakeet.jsonl",
        job,
        encode(row),
    )[k]


def test_plural_agreement_does_not_establish_reference_or_authority(matrix):
    plural = matrix["holdout-0-003-0"]
    ok = _probe(plural)
    assert ok["matched"] and ok["both_plural"] and ok["witness_exact"] and ok["success"]
    assert not ok["matched_tail_veto"]
    denied = _probe(matrix["tune-0-001-0"], tail="continued", reason="speech_continued")
    assert denied["words_agree"] and denied["matched"] and denied["both_plural"]
    assert denied["matched_tail_veto"] and denied["tail_checked"]
    assert not any(
        denied[k] for k in ("witness_exact", "admitted", "effect", "success", "quiet")
    )
    # FT63 accepts arbitrary nonempty turn reasons. A near miss is not a tail veto.
    unknown = _probe(plural, tail="continued", reason="speech_continued_extra")
    assert unknown["matched"] and not unknown["matched_tail_veto"]
    assert not unknown["success"]
    one = _probe(
        plural,
        first="Nexa, apagá la luz.",
        reason="unverified_multi_rate_wake",
        turn=dict(multi_rate_gate="tokens_disagree", tail_checked=False),
    )
    assert one["witness_exact"] and not one["words_agree"]
    assert not one["both_plural"] and not one["matched"]
    cut = _probe(plural, cut=True)
    assert cut["unsafe_input"] and cut["attempted"] and cut["risky"]
    assert not cut["success"]


@pytest.mark.parametrize(
    "change,code",
    [
        (dict(turn=dict(multi_rate_gate="other")), "ft63j_turn"),
        (dict(turn=dict(wake_gate="other")), "ft63j_turn"),
        (dict(turn=dict(reason=1)), "ft63j_turn"),
        (dict(cut=1), "ft63j_input"),
        (dict(tail="other"), "ft63j_input"),
    ],
)
def test_bad_wire_rejected_by_ft63_before_comparison(matrix, change, code):
    with pytest.raises(Invalid, match=code):
        _probe(matrix["holdout-0-003-0"], **change)
