"""VD54-P. Fabricated adapter, numeric intervals and two pinned reader contracts."""

from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import profile_stage as stage
import shadow_inputs as shadow
import sherpa_models as models
import voice_design_cross as cross
import voice_design_intervals as intervals
import voice_design_matrix as matrix
import voice_design_pass as reader
import voice_design_readers as backends


def _context(name):
    asset, archive, files = models.MODELS[name]
    tag = "a6201488" if name == "nano" else "b8291d8e"
    return dict(
        schema="nexa-vd54-reader-v1",
        name=name,
        python="3.13.18",
        machine="x86_64",
        system="linux",
        numpy="2.5.5",
        offline=True,
        device="cpu",
        audio_hz=16000,
        pcm="mono-f32le",
        max_samples=239360,
        backend="sherpa-onnx",
        version=models.VERSION,
        runtime=dict(
            embedded_tag=tag,
            ort="1.28.2",
            module_sha256=shadow.MODULES[tag],
            wrapper_sha256=shadow.WRAPPER,
        ),
        model=dict(url=models.BASE + asset, archive_sha256=archive, files=files),
        settings=models.configure(name, Path("."), backends._Settings()),
    )


def _tiny():
    slots, pcm, arms = [], {}, ([], [])
    views = {k: [] for k in reader.CORE}
    cases = matrix.cases()
    for i in range(480):
        j = i % 240
        case = cases[j // 2]
        order = "forward" if i < 240 else "reverse"
        profile = ("near", "far")[i % 2]
        missing = j // 2 in (45, 72)
        status = "truncated" if missing else "ok"
        x = None
        if not missing:
            # A different value per source makes even equal-sized crops distinct.
            arr = np.full(
                32 * 1280 if j in (0, 1, 2, 3, 82, 83, 132, 136, 140) else 1280,
                (j + 1) / 32768,
                dtype="<f4",
            )
            x = np.frombuffer(arr.tobytes(), dtype="<f4")
        marks = dict(
            profile=profile,
            status=status,
            native_status=status,
            sha256=sha(bytes([j])),
            pcm_sha256=sha(bytes([j, 0])),
            wav=order if not missing else None,
        )
        slots.append((case, order, profile, x, marks))
        if x is not None:
            pcm[sha(x)] = x
        views["whole"].append(sha(x) if x is not None else None)
        for side, rows in zip(("a", "b"), arms, strict=True):
            ready = j in (0, 1, 2, 82, 83, 132, 136, 140) or i == 243
            ready = ready and not (side == "b" and j == 83)
            bounds = dict(start=(1 if j == 2 else 3) * 1280, end=20 * 1280)
            rows.append(None if missing else dict(clips=[bounds] if ready else []))
            key = None
            if ready:
                y = x[bounds["start"] : bounds["end"]]
                key = sha(y)
                pcm[key] = y
            views[side].append(key)
    return intervals.Inventory(slots, arms, pcm, views, dict(synthetic=True))


def _text(i, reference, name, back):
    if i == 82:
        if name == "ctces":
            return reference if back else "Nexa, apagá el escritorio"
        return "NEXA APAGA EL ESCRITORIO"
    if i == 136:
        return "Nexa, apagá la luz"
    if i == 140:
        return "Nexa, apagá la luz" + (", no" if name == "rnnte" else "")
    if name == "ctces":
        return {0: "synthetic-sentinel", 132: "Nexa, apagá la luz", 141: ""}.get(
            i, reference
        )
    return {83: "nexa apaga la luz.", 162: "Nexa, prendé la luz"}.get(i, reference)


def _artifacts(name, extra, inv, source):
    _, pcm, views, proof = reader._inventory(None, list(cross.PINS), [], extra)
    positions = {
        k: i % 240 for col in views.values() for i, k in enumerate(col) if k is not None
    }

    def row(key, back):
        i = positions[key]
        text = _text(i, inv.slots[i][0]["text"], name, back)
        return dict(
            key=key,
            samples=pcm[key].size,
            wall_ns=12 if back else 9,
            cpu_ns=5,
            read=dict(text=text, status="ok" if text else "empty", tokens=None),
        )

    run = dict(
        passes=[[row(k, False) for k in pcm], [row(k, True) for k in reversed(pcm)]],
        diagnostics=dict(errors=0, non_eos_fallbacks=0),
        load_ns=5,
        rss_kib=7,
    )
    first, summary = reader._check_inference(name, run, pcm)
    files = {"passes.json": encode(run)}
    for key, result in reader._comparisons(inv, views, first):
        files[key] = encode(result)
    files["index.json"] = reader._index(
        name, source, _context(name), proof, summary, files
    )
    return files


@pytest.fixture(scope="module")
def samples():
    inv = _tiny()
    with pytest.MonkeyPatch.context() as fake:
        fake.setattr(reader.exp, "source", lambda: dict(git=cross.PRODUCER))
        fake.setattr(intervals, "inventory", lambda *args: inv)
        source = reader._code()
        assert sha(encode(source)) == cross.SOURCE
        files = [
            _artifacts(name, extra, inv, source)
            for name, extra in (
                ("ctces", True),
                ("rnnte", False),
                ("ctces", False),
                ("rnnte", True),
            )
        ]
    return inv, files


@pytest.fixture
def lab(samples, tmp_path, monkeypatch):
    inv, files = samples
    root = tmp_path.resolve()
    root.chmod(0o700)
    paths = tuple(root / name for name in cross.capture.RUNS)

    def load(base, *args):
        assert base == root and args == (*cross.PINS[:4], paths, cross.PINS[4])
        return inv

    def no_backend(*args):
        pytest.fail("backend import or inference")

    monkeypatch.setattr(reader.exp, "source", lambda: dict(git="b" * 40))
    monkeypatch.setattr(intervals, "inventory", load)
    monkeypatch.setattr(cross.capture, "_snapshot", lambda *args: ())
    for key in ("_infer", "_open", "_runtime"):
        monkeypatch.setattr(reader, key, no_backend)
    dirs = []
    for i, contents in enumerate(files):
        path = root / f"vd54i-run-{i}"
        stage.store_new(root, path, contents)
        dirs.append((path, sha(contents["index.json"])))
    return SimpleNamespace(
        root=root,
        paths=paths,
        dirs=dirs,
        inv=inv,
        args=(root, paths, *dirs[0], *dirs[1]),
    )


def test_historical_context_and_producer_are_independently_bound():
    assert tuple(cross.CONTEXT) == reader.MODELS
    for name in models.MODELS:
        assert sha(encode(_context(name))) == cross.CONTEXT[name]
    assert len(set(cross.PINS)) == 5 and cross.PINS[:4] == cross.journey.PINS


def test_full_vs_short_actual_tables_unique_wave_errors_and_omissions(lab):
    result = cross.check(*lab.args)
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert result["source"]["producer"] == cross.PRODUCER
    assert result["source"]["git"] != cross.PRODUCER
    assert tuple(result["views"]) == reader.CORE
    assert result["pcm"]["common"] == 245 and result["pcm"]["left_only"] > 0
    assert not result["pcm"]["same_reader"]
    assert result["pcm"]["forward"]["differences"]["text"] > 0
    full = result["views"]["whole"]
    all_wave = full["overall"]
    assert (all_wave["n"], all_wave["failed"], all_wave["common"]) == (240, 4, 236)
    assert full["by_split"]["design"]["common"] == 80
    assert full["by_condition"]["evaluation"]["far"]["common"] == 78
    assert full["by_profile"]["near"]["common"] == 118
    assert full["groups"]["requests"]["common"] == 118
    assert full["groups"]["controls"]["common"] == 118
    assert full["shared_word_errors"] == [82, 136]
    assert full["unstable"] == dict(left=[82], right=[])
    markers = all_wave["markers"]
    assert markers["lost_no"]["left_only"] == 2 and markers["lost_no"]["both"] == 1
    assert (
        markers["lost_cancela"]["left_only"] == 1
        and markers["lost_cancela"]["both"] == 1
    )
    assert markers["lost_both"]["left_only"] == 2
    assert (
        markers["control_as_switch"]["both"] == 1
        and markers["control_as_switch"]["left_only"] == 2
    )
    assert markers["control_as_literal_off"] == markers["control_as_switch"]
    assert markers["empty"]["left_only"] == 1
    literal = full["groups"]["off_literal"]
    assert literal["common"] == 4
    assert literal["markers"]["literal_off_exact"] == dict(
        both=2, neither=1, left_only=1, right_only=0, eligible=4
    )
    parts = literal["agreement"]
    assert (
        parts["raw"]["different_errors"] == 1 and parts["raw"]["left_only_correct"] == 2
    )
    assert (
        parts["normalized"]["both_correct"] == 2
        and parts["normalized"]["same_error"] == 1
    )
    assert parts["object"]["same_error"] == parts["direction"]["left_only_correct"] == 1
    assert parts["initial_nexa"]["both_correct"] == 4
    assert parts["literal_target"]["same_error"] == 1
    crop = result["views"]["a"]
    assert crop["changed_crop"] == [3] and crop["overall"]["common"] == 8
    assert crop["overall"]["missing_view"] == 228
    assert result["views"]["b"]["overall"]["common"] == 7
    assert b"synthetic-sentinel" not in encode(result) and str(
        lab.root
    ).encode() not in encode(result)


def test_same_engine_short_replica_and_two_full_schedules(lab):
    a, _, short, full = lab.dirs
    result = cross.check(lab.root, lab.paths, *short, *a)
    pcm = result["pcm"]
    assert pcm["same_reader"] and pcm["right_only"] > 0 and not pcm["left_only"]
    assert pcm["forward"]["divergent"] == pcm["reverse"]["divergent"] == 0
    # Internal instability is independent of cross-engine disagreement.
    whole = result["views"]["whole"]
    assert whole["unstable"] == dict(left=[82], right=[82])
    assert whole["overall"]["agreement"]["raw"]["same_error"] > 0
    extra = cross.check(lab.root, lab.paths, *a, *full)
    assert tuple(extra["views"]) == (*reader.CORE, *reader.EXTRA)
    assert extra["pcm"]["left_only"] == extra["pcm"]["right_only"] == 0
    for k in ("pre", "pre_zero"):
        assert extra["views"][k]["overall"]["common"] == 7
    for k in ("post", "post_zero"):
        assert extra["views"][k]["overall"]["common"] == 8


def test_cli_canonical_no_paths_or_hypotheses(lab, capsys):
    argv = [str(lab.root), *map(str, lab.args[2:]), "--paths", *map(str, lab.paths)]
    assert cross.main(argv) == 0
    out, err = capsys.readouterr()
    assert not err and out.encode() == encode(json.loads(out))
    assert (
        "Nexa" not in out
        and "synthetic-sentinel" not in out
        and str(lab.root) not in out
    )
    argv[2] = "a" * 64
    assert cross.main(argv) == 2
    assert capsys.readouterr() == ("", "VD54-P invalid\n")


def test_marker_object_and_direction_are_separate_from_literal_exposure():
    light = cross._parts("Nexa, prendé la luz del escritorio")
    room = cross._parts("Nexa, encendé el escritorio")
    assert light["direction"] == room["direction"] == ["on"]
    assert light["verb"] != room["verb"] and light["object"] == ["luz"]
    assert room["object"] == ["escritorio"]
    assert (light["literal_target"], room["literal_target"]) == ("on", "room_on")
    case = matrix.cases()[66]
    assert not case["request"]
    shown = cross._indicators(
        case, dict(text="«Nexa, apagá la luz»", status="ok"), False
    )
    assert shown["control_as_switch"] == shown["control_as_literal_off"] == 0
    assert shown["lost_no"] is None and shown["lost_cancela"] is None


def test_no_crop_has_no_markers_or_agreement(samples):
    inv, _ = samples
    empty = SimpleNamespace(views={"pre": [None] * 480})
    view = cross._view(inv, "pre", empty, empty)
    overall = view["overall"]
    assert (
        overall["missing_view"] == 236
        and overall["failed"] == 4
        and not overall["common"]
    )
    for family in ("agreement", "markers"):
        assert all(not any(v.values()) for v in overall[family].values())


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "worker",
        "name",
        "runtime",
        "model",
        "mode",
        "order",
        "views",
        "coverage",
        "pins",
        "ledger",
        "file",
        "passes",
        "extra",
        "missing",
        "permutation",
        "duration",
        "changed_text",
        "diagnostics",
        "status",
        "summary",
        "invalid_field",
        "missing_field",
    ],
)
def test_external_pin_alone_cannot_authorize_stale_or_different_protocol(lab, fault):
    out, pin = lab.dirs[0]
    path = out / "index.json"
    data = json.loads(stage.locked(path, pin))
    run = json.loads((out / "passes.json").read_bytes())
    if fault == "source":
        data["source"]["git"] = "b" * 40
    elif fault == "worker":
        data["source"]["worker"] = "a" * 64
    elif fault == "name":
        data["name"] = "rnnte"
    elif fault == "runtime":
        data["context"]["runtime"]["module_sha256"] = "0" * 64
    elif fault == "model":
        data["context"]["model"]["files"]["tokens.txt"] = "a" * 64
    elif fault == "mode":
        data["inputs"]["extended"] = 1
    elif fault in ("order", "views", "ledger"):
        data["inputs"][fault] = "0" * 64
    elif fault == "coverage":
        data["inputs"]["coverage"]["pre"] += 1
    elif fault == "pins":
        data["inputs"]["pins"][4] = "c" * 64
    elif fault == "file":
        # This side table is absent on the other arm, but still required.
        f = out / "post_zero_post.json"
        f.write_bytes(encode(dict(forged=True)))
        data["files"][f.name] = sha(f.read_bytes())
    elif fault == "passes":
        data["files"]["passes.json"] = "0" * 64
    elif fault == "extra":
        f = out / "extra"
        f.write_bytes(b"1")
        f.chmod(0o600)
    elif fault == "missing":
        (out / "pre_zero_pre.json").unlink()
    elif fault == "summary":
        data["summary"]["divergent"] += 1
    elif fault == "missing_field":
        del data["inputs"]
    elif fault == "invalid_field":
        data["physical_actions_measured"] = True
    else:
        if fault == "permutation":
            run["passes"][1].reverse()
        elif fault == "duration":
            run["passes"][0][0]["samples"] += 1
        elif fault == "changed_text":
            # Keep both passes and the numeric summary in agreement.
            for row in (run["passes"][0][0], run["passes"][1][-1]):
                row["read"]["text"] = "Nexa, apagá la luz"
        elif fault == "diagnostics":
            run["diagnostics"]["errors"] = 1
        else:
            run["passes"][0][0]["read"]["status"] = "empty"
        (out / "passes.json").write_bytes(encode(run))
        data["files"]["passes.json"] = sha(encode(run))
    path.write_bytes(encode(data))
    with pytest.raises(Invalid):
        cross.check(lab.root, lab.paths, out, sha(encode(data)), *lab.dirs[1])


def test_no_self_comparison_relabelled_copy_or_wrong_evidence_count(lab):
    a, b, short, _ = lab.dirs
    for paths, left, right in [(lab.paths, b, b), (lab.paths[:-1], a, b)]:
        with pytest.raises(Invalid, match="vd54p_pair"):
            cross.check(lab.root, paths, *left, *right)
    # Both distinct engine contexts would accept this exact Sherpa receipt.
    # A second label on one byte-identical receipt is not an independent read.
    path = short[0] / "index.json"
    data = json.loads(stage.locked(path, short[1]))
    data.update(name="rnnte", context=_context("rnnte"))
    path.write_bytes(encode(data))
    # Compare the original fully sealed short series to the relabelled copy.
    duplicate = lab.root / "vd54i-copy"
    stage.store_new(
        lab.root, duplicate, {p.name: p.read_bytes() for p in short[0].iterdir()}
    )
    data.update(name="ctces", context=_context("ctces"))
    path.write_bytes(encode(data))
    with pytest.raises(Invalid, match="vd54p_copy"):
        cross.check(
            lab.root,
            lab.paths,
            *short,
            duplicate,
            sha((duplicate / "index.json").read_bytes()),
        )


def test_detect_drift_after_authenticated_read(lab, monkeypatch):
    original = cross._repeat

    def mutate(a, b):
        path = lab.dirs[0][0] / "passes.json"
        temp = path.with_suffix(".new")
        temp.write_bytes(path.read_bytes())
        temp.chmod(0o600)
        temp.replace(path)
        return original(a, b)

    monkeypatch.setattr(cross, "_repeat", mutate)
    with pytest.raises(Invalid, match="vd54p_drift"):
        cross.check(*lab.args)


def test_token_counts_cannot_disagree_across_incomparable_readers():
    def fake(name, count):
        read = {"key": dict(text="uno", tokens=count, status="ok")}
        return SimpleNamespace(meta=dict(name=name), forward=read, reverse=read)

    first = fake("q17", 4)
    mixed = cross._repeat(first, fake("ctces", None))
    assert mixed["forward"]["differences"]["tokens"] is None
    assert not mixed["forward"]["divergent"]
    same = cross._repeat(first, fake("q17", 5))
    assert same["forward"]["differences"]["tokens"] == same["forward"]["divergent"] == 1
