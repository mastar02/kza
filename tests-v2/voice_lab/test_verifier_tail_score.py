"""WT456. Two original schedules and two reopens, without model access."""

from copy import deepcopy
import json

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
    monkeypatch.setattr(
        d.acq.probe.acquisition,
        "native_assets",
        lambda _: d.acq.probe.acquisition.ASSETS,
    )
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
