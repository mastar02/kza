"""WT456. Two original schedules and two reopens, without model access."""

from copy import deepcopy
import json
import os

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_verifier_tail as rig
import verifier_tail_run as probe
import verifier_tail_score as d

source, campaign, matrix = rig.source, rig.campaign, rig.matrix


@pytest.fixture
def bank(tmp_path, monkeypatch, source):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / probe.audio.source.OUT
    folder.mkdir(mode=0o700)
    orig, x, _ = source
    seed = next(k for k, c in orig.items() if c["goal"] == "f02")
    cases, positions, pcm = {}, {}, {}
    for i in range(35):
        key = f"tune-0-{i:03d}-0"
        pin = sha(encode(key))
        cases[key] = dict(orig[seed], id=key)
        pcm[pin] = None
        pos = positions[key] = dict(deepcopy(x[seed]), id=key)
        for block in pos["readings"].values():
            for reading in block.values():
                reading["condition"]["id"] = key
                reading["clip"]["entry"]["key"] = pin
    inventory = cases, positions, pcm, dict(absent=90, primary=97, secondary=35)
    monkeypatch.setattr(probe.audio, "inventory", lambda *_: inventory)
    # Exercise the real thirteen-file verifier on tiny synthetic assets.
    assets = root / "rc47ma1b1"
    assets.mkdir(mode=0o700)
    lines = []
    for i in range(13):
        path = assets / f"input-{i}"
        data = encode(i)
        path.write_bytes(data)
        lines.append(f"{sha(data)}  {path.relative_to(root)}\n")
    raw = "".join(lines).encode()
    manifest = assets / "inputs.sha"
    manifest.write_bytes(raw)
    manifest.chmod(0o600)
    monkeypatch.setattr(probe.probe.acquisition, "ASSETS", sha(raw))
    monkeypatch.setattr(probe.exp, "source", lambda: dict(git=d.CAPTURE, dirty=False))
    monkeypatch.setattr(probe, "_target", lambda *_: (0, d._target()))
    calls = []

    def fake(directory, binary, stamp, body, count):
        assert (directory, binary, stamp, count) == (root, root, 0, 35)
        rev = bool(calls)
        calls.append(body)
        rows = [
            rig._record(cases, positions, k, reverse=rev)
            for k in (reversed(cases) if rev else cases)
        ]
        assert encode([r["case"] for r in rows]) == body
        raw = b"".join(map(encode, rows))
        meta = dict(
            wall_ns=1000 * sum(r["elapsed_us"] for r in rows),
            clock="monotonic",
            cpu_user_s=4.0,
            cpu_sys_s=2.1,
            child_peak_rss_kib=42,
            stdout_sha256=sha(b"test"),
        )
        return raw, meta

    monkeypatch.setattr(probe.probe, "_capture", fake)
    return root, calls, inventory


def test_collect_and_reaudit_every_position_without_recapture(bank, monkeypatch):
    root, calls, _ = bank
    pin = probe.acquire(root, root, root)
    assert len(calls) == 2 and json.loads(calls[0]) == json.loads(calls[1])[::-1]
    with pytest.raises(Invalid, match="wt456_exists"):
        probe.acquire(root, root, root)
    monkeypatch.setattr(probe.exp, "source", lambda: dict(git="7" * 40, dirty=False))
    result = d.run(root, pin)
    files = d._stored(root / d.OUT, result)
    doc = json.loads(files[d.INDEX])
    assert doc["driver"]["origin"]["checkout"]["git"] == "7" * 40
    assert doc["capture"] == pin
    assert doc["functional_success_measured"] is doc["previous_tail_replaced"] is False
    assert json.loads(files[d.REPORT])["groups"]["f02"]["eligible_quiet"] == 35
    assert d.run(root, pin, result) == result
    with pytest.raises(Invalid, match="wt456_taken"):
        d.run(root, pin)
    assert calls[0] != calls[1] and len(calls) == 2
    (root / d.OUT / "extra").touch(mode=0o600)
    with pytest.raises(Invalid):
        d.run(root, pin, result)


@pytest.mark.parametrize(
    "field",
    [
        "git",
        "target",
        "clock",
        "wall",
        "short",
        "order",
        "records",
        "input",
        "scope",
        "file",
    ],
)
def test_self_consistent_resealing_cannot_hide_tampering(bank, field):
    root, calls, _ = bank
    folder = root / probe.OUT
    seal = probe.acquire(root, root, root)
    files = probe._stored(folder, seal)
    doc = json.loads(files[d.INDEX])
    if field == "git":
        doc["source"]["checkout"]["git"] = "7" * 40
    elif field == "target":
        doc["target"]["test"] = "journey::live_synthetic_house"
    elif field == "clock":
        doc["times"]["reverse"]["clock"] = "other"
    elif field == "wall":
        doc["times"]["forward"]["wall_ns"] = True
    elif field == "short":
        doc["times"]["forward"]["wall_ns"] -= 1
    elif field == "order":
        doc["order"].reverse()
    elif field == "records":
        name = probe.NAMES[1]
        other = files[probe.NAMES[0]]
        (folder / name).write_bytes(other)
        doc["outputs"][name] = sha(other)
    elif field == "input":
        doc["inputs"]["forward"] = sha(calls[1])
    elif field == "scope":
        doc["previous_tail_replaced"] = True
    elif field == "file":
        (folder / "extra").touch(mode=0o600)
    else:
        pytest.fail(field)
    (folder / d.INDEX).write_bytes(encode(doc))
    with pytest.raises(Invalid):
        d.run(root, sha(encode(doc)))
    assert not (root / d.OUT).exists() and len(calls) == 2


@pytest.mark.parametrize("mutation", ["absent", "unrepresentable", "initial", "entry"])
def test_invalid_panel_never_starts_a_probe(bank, mutation):
    root, calls, (cases, positions, pcm, counts) = bank
    pos = next(iter(positions.values()))
    if mutation == "absent":
        counts["absent"] -= 1
    elif mutation == "unrepresentable":
        pos["representable"] = False
    elif mutation == "initial":
        cases[pos["id"]]["initial"] = "wrong"
    else:
        pcm.popitem()
    with pytest.raises(Invalid):
        probe.acquire(root, root, root)
    assert not calls and not (root / probe.OUT).exists()


def test_changed_receipt_directory_during_scoring_prevents_storage(bank, monkeypatch):
    root, _, _ = bank
    seal = probe.acquire(root, root, root)
    original = d.score.verify

    def verify(*args):
        (root / probe.OUT / "late").touch(mode=0o600)
        return original(*args)

    monkeypatch.setattr(d.score, "verify", verify)
    with pytest.raises(Invalid, match="wt456_changed"):
        d.run(root, seal)
    assert not (root / d.OUT).exists()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("array", "ft64_manifest"),
        ("missing", "wt456_times"),
        ("null", "wt456_times"),
        ("one_order", "wt456_times"),
        ("bad_reverse", "fj_measurement"),
    ],
)
def test_resealed_invalid_clocks_fail_before_panel(bank, monkeypatch, fault, reason):
    root, calls, _ = bank
    pin = probe.acquire(root, root, root)
    folder = root / probe.OUT
    doc = json.loads(probe._stored(folder, pin)[d.INDEX])
    if fault == "array":
        doc = [doc]
    elif fault == "missing":
        del doc["times"]
    elif fault == "null":
        doc["times"] = None
    elif fault == "one_order":
        del doc["times"]["reverse"]
    else:
        doc["times"]["reverse"] = []
    raw = encode(doc)
    (folder / d.INDEX).write_bytes(raw)
    monkeypatch.setattr(probe, "_panel", lambda _: pytest.fail("unexpected panel"))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        d.run(root, sha(raw))
    assert not (root / d.OUT).exists() and len(calls) == 2


@pytest.mark.parametrize("when", ["before", "during", "verify", "rebound"])
def test_changed_asset_cannot_be_published_or_verified(bank, monkeypatch, when):
    root, calls, _ = bank
    pin = probe.acquire(root, root, root)
    asset = root / "rc47ma1b1" / "input-12"
    result = d.run(root, pin) if when == "verify" else None
    check = d.score.verify

    def verify(*args):
        assert when != "before"
        data = check(*args)
        asset.write_bytes(encode(13))
        if when == "rebound":
            # Even a second internally consistent manifest must match the first pin.
            manifest = asset.parent / "inputs.sha"
            raw = manifest.read_bytes().replace(
                sha(encode(12)).encode(), sha(encode(13)).encode()
            )
            manifest.write_bytes(raw)
            monkeypatch.setattr(probe.probe.acquisition, "ASSETS", sha(raw))
        return data

    if when == "before":
        asset.write_bytes(encode(13))
    monkeypatch.setattr(d.score, "verify", verify)
    reason = "wt456_changed" if when == "rebound" else "fj_asset"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        d.run(root, pin, result)
    assert len(calls) == 2
    if result:
        d._stored(root / d.OUT, result)
    else:
        assert not (root / d.OUT).exists()


def test_wrong_asset_identity_never_reaches_scoring(bank, monkeypatch):
    root, calls, _ = bank
    pin = probe.acquire(root, root, root)
    monkeypatch.setattr(probe.probe.acquisition, "native_assets", lambda _: "b" * 64)
    monkeypatch.setattr(d, "_open", lambda *_: pytest.fail("unexpected scoring"))
    with pytest.raises(Invalid, match="^wt456_changed$"):
        d.run(root, pin)
    assert not (root / d.OUT).exists() and len(calls) == 2


def test_cli_preserves_transport_error_without_replacing_original(
    bank, monkeypatch, capsys
):
    root, calls, (_, slots, _, _) = bank
    original = deepcopy(slots)
    record = rig._record

    def failure(*args, reverse):
        return record(*args, reverse=reverse, states=(None,) if reverse else (1,))

    monkeypatch.setattr(rig, "_record", failure)
    pin = probe.acquire(root, root, root)
    args = [str(root), pin]
    previous = os.umask(0o027)
    try:
        assert d.main(args) == 0
        assert os.umask(0o027) == 0o027
        out, err = capsys.readouterr()
        result = out.rstrip("\n")
        assert d.identity.digest(result) and (out, err) == (result + "\n", "")
        assert d.main([*args, "--verify", result]) == 0
        assert os.umask(0o027) == 0o027
        assert capsys.readouterr() == (out, err)
    finally:
        os.umask(previous)
    files = d._stored(root / d.OUT, result)
    all_rows = json.loads(files[d.REPORT])["groups"]["all"]
    assert all_rows["orders"]["reverse"]["rpc"]["error"] == 35
    assert all_rows["orders"]["forward"]["rpc"]["quiet"] == 35
    assert all_rows["eligible_quiet"] == 0
    assert slots == original and len(calls) == 2


@pytest.mark.parametrize(
    "failure,code", [("duplicate", 2), ("pin", 2), ("read", 2), ("interrupt", 130)]
)
def test_cli_failure_is_opaque_and_restores_umask(
    bank, monkeypatch, capsys, failure, code
):
    root, calls, _ = bank
    pin = probe.acquire(root, root, root)

    masks = []

    def fail(*args):
        masks.append(os.umask(0o077))
        if failure == "read":
            raise OSError("synthetic detail")
        raise KeyboardInterrupt

    monkeypatch.setattr(probe, "_stored", fail)
    args = [str(root), "synthetic detail" if failure == "pin" else pin]
    if failure == "duplicate":
        args += ["--verify", pin] * 2
    previous = os.umask(0o027)
    try:
        assert d.main(args) == code
        assert os.umask(0o027) == 0o027
    finally:
        os.umask(previous)
    assert masks == ([0o077] if failure in ("read", "interrupt") else [])
    assert capsys.readouterr() == (
        "",
        "WT456 verification failed\n" if code == 2 else "",
    )
    assert not (root / d.OUT).exists() and len(calls) == 2
