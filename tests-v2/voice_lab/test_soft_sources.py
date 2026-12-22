"""LP284. Two invented positions per bank, real LP154 bytes and LP157 receipts."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import soft_attack as attack
import soft_capture as capture
from test_dual_phase_events import publish
import test_edge_inventory as native
import test_onset_evidence as synthetic

replay = capture.replay
ORIGIN = dict(archive=replay.ANCHOR, driver="a" * 40, files={"wire.py": "1" * 64})
ROUTER = Path("unused-router")
F = native.F


def _save(folder, name, raw):
    folder.mkdir(mode=0o700, exist_ok=True)
    path = folder / name
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha(raw)


def _signals(suite):
    # Identical PCM across banks, different VAD. Substituting a different
    # bank's intact stream must fail even when sizes and crop keys match.
    vad = {"vd54": 0.5, "ba1": 0.75, "vd86": 1.0}[suite]
    slots, events, activity = [], [], []
    for i, profile in enumerate(("near", "far")):
        slot, event, levels = synthetic._case(
            [synthetic.tick(4096, vad)] * 17, request=i == 0, profile=profile
        )
        slot[1].flags.writeable = False
        slot[2].update(onset=F, end=15 * F)
        event["id"] = levels["id"] = f"blind-{suite}-{i}"
        publish(event, kind=1, first=3, last=17, tick=8)
        slots.append(slot)
        events.append(event)
        activity.append(levels)
    summary = dict(
        schema="nexa-synthetic-ft97-v1",
        suite=suite,
        synthetic_only=True,
        production_authorized_by_report=False,
        activity={
            name + ".jsonl": sha(name.encode()) for name in replay.ft97.SUITES[suite][1]
        },
        seal=sha(suite.encode()),
    )
    return slots, events, activity, summary


def _write_suite(root, suite, data, monkeypatch):
    slots, events, activity, summary = data
    pin = _save(root / f"ft97-{suite}", "summary.json", encode(summary))
    monkeypatch.setitem(replay.PINS, suite, pin)
    stream = b"".join(replay.frames.blocks(suite, slots, events, activity))
    monkeypatch.setitem(replay.frames._STREAMS, suite, (len(stream), sha(stream)))
    protocol = replay._base(suite, dict(ORIGIN, driver=capture.bank.DRIVER), stream)
    left = []
    for rec in replay.wire.layout(stream):
        arms = [native._arm(enabled, 17 * F) for enabled in (False, True)]
        for arm in arms:
            arm["clips"][0]["score"] = events[rec.position]["peak"]
        left.append(
            dict(i=rec.position, frames=rec.frames, bytes_sha256=rec.digest, arms=arms)
        )
    # A historical difference on an unchanged control must remain visible.
    if suite == "vd86":
        left[1]["arms"][0]["clips"][0]["leading_speech_cut"] = True
    right = deepcopy(left)
    if suite != "vd54":
        native._earlier(right[0])
    if suite == "ba1":
        native._earlier(right[1])

    code, unused, _, _ = capture.bank.BANKS[suite]
    targets, inputs = [], []
    for name, rows, (git, digest) in zip(
        ("b" + code + "u", "b" + code + "x"),
        (left, right),
        capture.TARGETS,
        strict=True,
    ):
        folder = root / ("lp157-" + name)
        target = dict(
            git=git,
            sha256=digest,
            test=replay.wire.TEST,
            path="target/release/deps/room_pipeline-" + digest[:16],
        )
        targets.append(target)
        rows_pin = _save(folder, "rows.json", encode(dict(rows=rows)))
        raw = encode(dict(protocol, target=target, rows=rows_pin))
        inputs.append(_save(folder, "summary.json", raw))
    report = replay.effects.compare(suite, slots, events, left, right)
    raw = encode(
        dict(
            report,
            protocol=protocol,
            current=targets[0],
            candidate=targets[1],
            inputs=inputs,
        )
    )
    proof = _save(root / f"lp157-c{code}x", "summary.json", raw)
    monkeypatch.setitem(capture.bank.BANKS, suite, (code, unused, inputs[0], "0" * 64))
    monkeypatch.setitem(capture.ADDITIONS, suite, (inputs[1], proof))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    studies = {}

    # Substitute only the external checkouts, assets and size/aliases of FT97.
    # Keep the actual frame packer, filesystem snapshots, replay and comparisons.
    def verified(where, suite, seal, activity, *, verify):
        records = studies[suite]
        summary = records[3]
        assert where == root and seal == summary["seal"]
        assert activity == list(summary["activity"].values())
        assert verify == sha(encode(summary))
        return records

    def source(where, binary, compute):
        assert (where, binary, compute) == (root, ROUTER, "float32")
        return 1, dict(
            runner=ORIGIN["driver"], replay=ORIGIN, modules={"reader.py": "2" * 64}
        )

    monkeypatch.setattr(attack.lp, "_source", source)
    monkeypatch.setattr(replay, "_sources", lambda: deepcopy(ORIGIN))
    monkeypatch.setattr(replay.ft97, "verified", verified)
    monkeypatch.setattr(
        replay.frames,
        "_aliases",
        lambda suite, slots: [f"blind-{suite}-{i}" for i in range(len(slots))],
    )
    monkeypatch.setitem(replay.wire._GRIDS, (2, 2), set())
    for suite in ("vd54", "ba1", "vd86"):
        monkeypatch.setitem(replay.ft97.COUNTS, suite, 2)
        monkeypatch.setitem(replay.frames._HOLES, suite, ())
        studies[suite] = _signals(suite)
        _write_suite(root, suite, studies[suite], monkeypatch)
    return root, ROUTER, "float32"


def test_real_source_snapshots_and_both_inventories(lab):
    root = lab[0]
    (_, stamps, snapshot), identity = attack._source(*lab)
    files = {
        "edge_compare.py",
        "edge_repeat.py",
        "edge_ladder.py",
        "soft_capture.py",
        "soft_attack.py",
        "SOFT_ATTACK.md",
    }
    assert set(stamps) == files
    assert identity["protocol"] == attack.PLAN
    assert identity["targets"] == capture.TARGETS
    assert identity["contrasts"] == capture.identities()
    assert identity["modules"] == {
        "reader.py": "2" * 64,
        **{
            name: sha((replay.LAB / name).read_bytes())
            for name in files | {"edge_margin.py", "edge_middle.py", "EDGE_MARGIN.md"}
        },
    }
    assert snapshot == tuple(
        replay.ft97.bank._snapshot(root / name)
        for suite, code in (("vd54", "54"), ("ba1", "01"), ("vd86", "86"))
        for name in (
            f"ft97-{suite}",
            f"lp157-b{code}u",
            f"lp157-b{code}x",
            f"lp157-c{code}x",
        )
    )
    (outer, inner), drift = capture.inventory(root)
    assert drift == {"vd54": [], "ba1": [], "vd86": [1]}
    for (groups, pcm, grid), starts in ((outer, (3, 0)), (inner, (2, 1))):
        assert [[row[0] for row in rows] for rows in groups.values()] == [
            [],
            [0, 1],
            [0],
        ]
        assert "control" in groups["ba1"][1][2]
        assert len(pcm) == grid["distinct"] == 2
        assert [len(x) for x in pcm.values()] == [(17 - start) * F for start in starts]
        assert [part["start"] for part in groups["vd86"][0][3].values()] == [
            i * F for i in starts
        ]
    expected = dict(outer=outer[2], inner=inner[2], historical_drift=drift)
    assert attack.inventory(*lab) == sha(encode(expected))


@pytest.mark.parametrize("change", ["driver", "order"])
def test_scope_is_checked_before_reading_any_folder(tmp_path, monkeypatch, change):
    if change == "driver":
        monkeypatch.setattr(capture.bank, "DRIVER", "f" * 40)
    else:
        monkeypatch.setattr(
            capture, "ADDITIONS", dict(reversed(capture.ADDITIONS.items()))
        )
    with pytest.raises(Invalid, match="^lp284_scope$"):
        capture.snapshot(tmp_path)


def test_string_is_not_a_root(tmp_path):
    with pytest.raises(Invalid, match="^lp284_root$"):
        capture.snapshot(str(tmp_path))


@pytest.mark.parametrize("change", ["driver", "scoring", "columns", "module"])
def test_unrelated_sources_do_not_join(lab, monkeypatch, change):
    if change == "driver":
        original = attack.lp._source

        def different_driver(*args):
            state, source = original(*args)
            return state, dict(source, runner="c" * 40)

        monkeypatch.setattr(attack.lp, "_source", different_driver)
    elif change == "module":
        source = Path(attack.compare.repeat.__file__)
        relocated = lab[0] / source.name
        relocated.write_bytes(source.read_bytes())
        monkeypatch.setattr(attack.compare.repeat, "__file__", str(relocated))
    elif change == "scoring":
        monkeypatch.setattr(attack.compare.ladder, "scoring", object())
    else:
        monkeypatch.setattr(attack, "COLUMNS", attack.COLUMNS[::-1])
    with pytest.raises(Invalid, match="^lp284_files$"):
        attack._source(*lab)


@pytest.mark.parametrize("change", ["digest", "stamp"])
def test_stable_plan_and_stamp_required(lab, monkeypatch, change):
    if change == "digest":
        monkeypatch.setattr(attack, "PLAN", "0" * 64)
    else:
        original = attack.exp.stamps
        size = iter((1, 2))

        def changed(files):
            stamps = original(files)
            if "SOFT_ATTACK.md" in stamps:
                stamps["SOFT_ATTACK.md"] = (1, 1, next(size), 1, 1)
            return stamps

        monkeypatch.setattr(attack.exp, "stamps", changed)
    with pytest.raises(Invalid, match="^lp284_plan$"):
        attack._source(*lab)


@pytest.mark.parametrize("change", ["size", "digest"])
def test_stream_pin_is_checked_before_layout(lab, monkeypatch, change):
    size, digest = replay.frames._STREAMS["ba1"]
    other = replay.frames._STREAMS["vd54"]
    assert other[0] == size and other[1] != digest
    invalid = (size + 1, digest) if change == "size" else other
    monkeypatch.setitem(replay.frames._STREAMS, "ba1", invalid)
    with pytest.raises(Invalid, match="^lp284_stream$"):
        capture._suite(lab[0], "ba1", ORIGIN, {})


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("field", [0, 1])
def test_valid_receipts_must_also_match_both_targets(lab, monkeypatch, side, field):
    targets = [list(pair) for pair in capture.TARGETS]
    targets[side][field] = targets[1 - side][field]
    monkeypatch.setattr(capture, "TARGETS", tuple(map(tuple, targets)))
    with pytest.raises(Invalid, match="^lp284_binary$"):
        capture._suite(lab[0], "ba1", ORIGIN, {})


@pytest.mark.parametrize("change", ["order", "counter", "projection"])
def test_resealed_comparison_must_be_reproducible(lab, monkeypatch, change):
    root = lab[0]
    folder = root / "lp157-c86x"
    record = json.loads((folder / "summary.json").read_bytes())
    if change == "order":
        record["inputs"].reverse()
    elif change == "counter":
        record["groups"]["all"]["population"]["observed"] -= 1
    else:
        # Match the entire receipt byte for byte. The sparse drift list
        # contradicts the claim, even if a future comparator repeats it.
        record["matches_historical_projection"] = True
        original = replay.effects.compare

        def inconsistent(*args):
            return dict(original(*args), matches_historical_projection=True)

        monkeypatch.setattr(replay.effects, "compare", inconsistent)
    pin = _save(folder, "summary.json", encode(record))
    new, _ = capture.ADDITIONS["vd86"]
    monkeypatch.setitem(capture.ADDITIONS, "vd86", (new, pin))
    with pytest.raises(Invalid, match="^lp284_comparison$"):
        capture._suite(root, "vd86", ORIGIN, {})


@pytest.mark.parametrize("change", ["source", "folder"])
def test_capture_inventory_rechecks_its_own_inputs(lab, monkeypatch, change):
    root = lab[0]
    calls = []

    def sources():
        calls.append(1)
        if len(calls) == 2:
            if change == "source":
                return dict(ORIGIN, driver="b" * 40)
            _save(root / "lp157-b54u", "extra.json", b"{}")
        return deepcopy(ORIGIN)

    monkeypatch.setattr(replay, "_sources", sources)
    with pytest.raises(Invalid, match="^lp284_changed$"):
        capture.inventory(root)
    assert len(calls) == 2


@pytest.mark.parametrize("index", [0, 1])
def test_manifest_rechecks_both_fingerprints(lab, index):
    pair, drift = capture.inventory(lab[0])
    pair[index][2]["distinct"] += 1
    with pytest.raises(Invalid, match="^lp284_inventory$"):
        attack._manifest(pair, drift)


@pytest.mark.parametrize("change", ["reader", "capture"])
def test_outer_revalidation_guards_both_sources(lab, monkeypatch, change):
    original = attack.lp._source
    calls = iter((1, 2))

    def replaced(*args):
        state, source = original(*args)
        if next(calls) == 2:
            if change == "reader":
                return state + 1, source
            # Inner revalidation has already passed when this file appears.
            _save(lab[0] / "lp157-c01x", "extra.json", b"{}")
        return state, source

    monkeypatch.setattr(attack.lp, "_source", replaced)
    with pytest.raises(Invalid, match="^lp284_inputs$"):
        attack.inventory(*lab)
