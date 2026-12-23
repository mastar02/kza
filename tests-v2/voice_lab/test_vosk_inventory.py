"""VK667. Local synthetic inventories, no Vosk import or native ONNX sessions."""

import importlib.metadata
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from experiment import Invalid
import p12_frame
import segmental_transfer
import test_p12_frame as fake
import test_vosk_joint as joint
import vosk_prefix as vk

lab = fake.lab


def test_both_p12_readers_open_the_same_files_and_run_independently(lab):
    pair = vk._CrossCheck(lab.root)
    assert [s.name for s in lab.opened] == [fake.MEL, fake.EMBED, fake.HEAD] * 2
    pcm = np.frombuffer(bytes(12 * 1280 * 4), "<f4")
    tick = pair.start()
    scores = [tick(frame) for frame in pcm.reshape(12, 1280)]
    assert max(scores) < pair.gate
    assert [len(s.calls) for s in lab.opened] == [12, 12, 1, 0, 0, 0]
    pair.verify(pcm, None)
    assert [len(s.calls) for s in lab.opened] == [12, 12, 1] * 2


@pytest.mark.parametrize("when", ["enter", "between", "last"])
def test_p12_replacement_spanning_both_loads_is_detected(lab, monkeypatch, when):
    # Each local digest is still correct. The file identity must agree from
    # before Reader construction through the last reference session.
    reader = p12_frame.Reader
    session = lab.ort.InferenceSession
    changed = []

    def replace():
        target = lab.paths[fake.MEL]
        other = target.with_suffix(".copy")
        other.write_bytes(target.read_bytes())
        other.replace(target)
        changed.append(len(lab.opened))

    def make_reader(root):
        if when == "enter":
            replace()
        result = reader(root)
        if when == "between":
            replace()
        return result

    def open_session(path, **kwargs):
        result = session(path, **kwargs)
        if when == "last" and len(lab.opened) == 6:
            replace()
        return result

    monkeypatch.setattr(p12_frame, "Reader", make_reader)
    monkeypatch.setattr(lab.ort, "InferenceSession", open_session)
    with pytest.raises(Invalid, match="^vk663_models$"):
        vk._CrossCheck(lab.root)
    assert changed == [{"enter": 0, "between": 3, "last": 6}[when]]


@pytest.mark.parametrize("index", [0, 3, 5])
def test_native_failure_stops_loading_without_disclosing_details(
    lab, monkeypatch, capsys, index
):
    session = lab.ort.InferenceSession

    def fail(path, **kwargs):
        if len(lab.opened) == index:
            raise RuntimeError("native-detail", path)
        return session(path, **kwargs)

    monkeypatch.setattr(lab.ort, "InferenceSession", fail)
    with joint._closed("vk663_models", lab.root):
        vk._CrossCheck(lab.root)
    assert len(lab.opened) == index
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("index", [3, 5])
def test_reference_inference_error_is_not_reported_as_a_miss(lab, monkeypatch, index):
    pair = vk._CrossCheck(lab.root)

    monkeypatch.setattr(lab.opened[index], "run", _failed_session)
    with joint._closed("vk663_frame", lab.root):
        pair.verify(np.frombuffer(bytes(12 * 1280 * 4), "<f4"), None)


def _failed_session(*args):
    raise RuntimeError("native-detail")


def test_live_session_error_aborts_wave_and_all_partial_timings(lab, monkeypatch):
    pair = vk._CrossCheck(lab.root)
    monkeypatch.setattr(lab.opened[2], "run", _failed_session)
    probe = vk.Observer(lambda: joint.Fake(None), "strict", pair)
    with joint._closed("vk663_frame", lab.root):
        probe(joint._wave(18))
    # Only the live frontend advanced, through its first P12 decision.
    assert [len(s.calls) for s in lab.opened] == [12, 12, 0, 0, 0, 0]
    with pytest.raises(Invalid, match="^vk658_coverage$"):
        probe.timing(1)
    with pytest.raises(Invalid, match="^vk663_aborted$"):
        probe(joint._wave(18))


@pytest.mark.parametrize(
    "reverse,wrapper", [(False, "wk266a_observer"), (True, "wk264_observer")]
)
@pytest.mark.parametrize(
    "fault,reason,frames",
    [
        ("p12", "vk663_frame", 12),
        ("factory", "vk658_decoder", 0),
        ("decode", "vk658_decoder", 0),
        ("scorer", None, 18),
    ],
)
def test_pass_restores_only_attributed_reader_errors(
    lab, monkeypatch, reverse, wrapper, fault, reason, frames
):
    import segmental_ba1
    import segmental_grid

    def model(_):
        return SimpleNamespace(
            vosk_model_find_word=lambda word: 0 if word in vk.WORDS else -1
        )

    def decoder(*args):
        if fault == "factory":
            return None
        if fault == "decode":
            return SimpleNamespace(AcceptWaveform=_failed_session)
        return joint.Fake(None)

    vosk = SimpleNamespace(
        SetLogLevel=lambda _: None, Model=model, KaldiRecognizer=decoder
    )
    monkeypatch.setitem(sys.modules, "vosk", vosk)
    wrapped = []

    def evaluate(root, *args):
        # Substitute only the bank. The actual frame reader and exception
        # translation in the first scorer reached in each direction run here.
        name, observe, direction = args if reverse else ("ba1", *args)
        assert root == lab.root and direction is reverse
        assert name == ("wn4" if reverse else "ba1")
        if fault == "p12":
            monkeypatch.setattr(lab.opened[2], "run", _failed_session)
        raw = bytes(18 * 1280 * 2)
        try:
            if reverse:
                segmental_grid._observe(raw, observe)
            else:
                pair = observe.joint
                segmental_ba1._pair(raw, observe, pair.stream, pair.head)
            if fault == "scorer":
                # This failure follows a successful wave, outside Observer.
                raise Invalid(wrapper)
        except Invalid as error:
            wrapped.append(str(error))
            raise
        pytest.fail("the observer error was lost")

    monkeypatch.setattr(segmental_ba1, "evaluate", evaluate)
    monkeypatch.setattr(segmental_grid, "evaluate", evaluate)
    with joint._closed(reason or wrapper, lab.root):
        vk._pass(lab.root, "broad", reverse)
    assert wrapped == [wrapper]
    assert len(lab.opened[0].calls) == frames


def _make(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(path.name.encode())
    return vk.exp.digest(path)


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    home = root / "bindings"
    names = ("__init__.py", "vosk_cffi.py", "libvosk.so")
    monkeypatch.setattr(vk, "BINDINGS", {name: _make(home / name) for name in names})
    lab_dir = root / "lab"
    monkeypatch.setattr(vk.exp, "LAB", lab_dir)
    monkeypatch.setattr(vk, "PLAN", _make(lab_dir / "VOSK_PREFIX.md"))
    monkeypatch.setattr(vk, "JOINT", _make(lab_dir / "VOSK_JOINT.md"))
    _make(lab_dir / "p12_frame.py")

    base = root / "assets/candidates"
    model = base / vk.MODEL / "data"
    model.mkdir(parents=True)
    archive = base / "vosk.zip"
    with ZipFile(archive, "w") as z:
        for i in range(14):
            path = model / f"part-{i}"
            _make(path)
            z.write(path, path.relative_to(base))
    monkeypatch.setattr(vk, "ARCHIVE", vk.exp.digest(archive))

    inv = SimpleNamespace(
        root=root,
        home=home,
        model=model,
        archive=archive,
        platform="linux",
        byteorder="little",
        cpus={5},
        calls=[],
        spec=SimpleNamespace(origin=str(home / "__init__.py")),
        version="0.3.45",
    )

    def scope(path):
        assert path == root
        inv.calls.append("scope")
        return {"synthetic": True}

    def spec(name):
        assert name == "vosk"
        inv.calls.append("spec")
        return inv.spec

    def version(name):
        assert name == "vosk"
        inv.calls.append("version")
        if inv.version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return inv.version

    # Keep the host Python platform and the operating system untouched.
    monkeypatch.setattr(vk, "sys", inv)
    monkeypatch.setattr(vk, "os", SimpleNamespace(sched_getaffinity=lambda _: inv.cpus))
    monkeypatch.setattr(segmental_transfer, "_scope", scope)
    monkeypatch.setattr(importlib.util, "find_spec", spec)
    monkeypatch.setattr(importlib.metadata, "version", version)
    return inv


@pytest.fixture
def sources(inventory, monkeypatch):
    plan = vk.exp.LAB / "VOSK_FIRST_FRAME.md"
    plan.write_bytes(Path(__file__).with_name(plan.name).read_bytes())
    observer = vk.exp.LAB / "vosk_prefix.py"
    _make(observer)
    monkeypatch.setattr(vk, "__file__", str(observer))
    files = dict(first_frame=plan, p12=vk.exp.LAB / "p12_frame.py", observer=observer)
    source = vk._source(inventory.root)
    assert all(source[k] == vk.exp.digest(path) for k, path in files.items())
    return files


@pytest.mark.parametrize("name", ["first_frame", "p12", "observer"])
def test_missing_source_is_a_setup_failure(inventory, sources, name):
    path = sources[name]
    path.rename(path.with_suffix(".absent"))
    with joint._closed("vk658_setup", inventory.root):
        vk._source(inventory.root)


@pytest.mark.parametrize("name", ["first_frame", "p12", "observer"])
@pytest.mark.parametrize("mutation", ["contents", "missing"])
def test_source_changed_during_last_pass_blocks_report(
    inventory, sources, monkeypatch, name, mutation
):
    visits = []

    def visit(root, mode, reverse):
        assert root == inventory.root
        visits.append((mode, reverse))
        if len(visits) == 4:
            path = sources[name]
            if mutation == "missing":
                path.rename(path.with_suffix(".absent"))
            else:
                path.write_bytes(b"changed")
        return joint._pass()

    monkeypatch.setattr(vk, "_pass", visit)
    with joint._closed("vk658_changed", inventory.root):
        vk.run(inventory.root)
    assert len(visits) == 4 and visits[-1] == ("strict", True)


def test_single_cpu_inventory_with_both_plans_and_all_bindings(inventory):
    info = vk._assets(inventory.root)
    assert set(inventory.calls) == {"scope", "spec", "version"}
    assert info["synthetic"] is True and info["cores"] == 1
    assert info["plan"] == vk.PLAN and info["joint_plan"] == vk.JOINT
    assert info["p12"] == vk.exp.digest(vk.exp.LAB / "p12_frame.py")
    assert info["archive"] == vk.exp.digest(inventory.archive)
    assert info["model"] == vk.MODEL and info["bindings"] == vk.BINDINGS
    assert info["vosk"] == "0.3.45"


@pytest.mark.parametrize(
    "field,value",
    [("platform", "darwin"), ("byteorder", "big"), ("cpus", set()), ("cpus", {0, 1})],
)
def test_environment_is_checked_before_enumerating_inputs(inventory, field, value):
    setattr(inventory, field, value)
    with pytest.raises(Invalid):
        vk._assets(inventory.root)
    assert not inventory.calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("spec", None),
        ("spec", SimpleNamespace(origin=None)),
        ("spec", SimpleNamespace(origin="")),
        ("version", None),
        ("version", "0.3.44"),
    ],
)
def test_missing_or_wrong_vosk_installation_is_invalid(inventory, field, value):
    setattr(inventory, field, value)
    with pytest.raises(Invalid):
        vk._assets(inventory.root)


@pytest.mark.parametrize("later", [None, "0.3.46"])
def test_inventory_reports_the_version_it_validated(inventory, monkeypatch, later):
    version = importlib.metadata.version

    def drift(name):
        result = version(name)
        inventory.version = later
        return result

    monkeypatch.setattr(importlib.metadata, "version", drift)
    # A single attestation uses one checked value. The next one must
    # independently discover missing or changed distribution metadata.
    assert vk._assets(inventory.root)["vosk"] == "0.3.45"
    assert inventory.calls.count("version") == 1
    with pytest.raises(Invalid):
        vk._assets(inventory.root)


@pytest.mark.parametrize(
    "relative", ["bindings/libvosk.so", "assets/candidates/vosk.zip"]
)
def test_missing_file_is_a_closed_diagnostic(inventory, relative):
    (inventory.root / relative).unlink()
    code = "vk658_archive" if relative.endswith(".zip") else "vk658_setup"
    with joint._closed(code, inventory.root):
        vk._assets(inventory.root)


def test_bad_zip_beyond_the_digest_check(inventory, monkeypatch):
    inventory.archive.write_bytes(b"native-detail")
    monkeypatch.setattr(vk, "ARCHIVE", vk.exp.digest(inventory.archive))
    with joint._closed("vk658_archive", inventory.root, "BadZipFile"):
        vk._assets(inventory.root)


@pytest.mark.parametrize(
    "relative",
    [
        "lab/VOSK_JOINT.md",
        "lab/VOSK_PREFIX.md",
        "bindings/__init__.py",
        "bindings/vosk_cffi.py",
        "bindings/libvosk.so",
        "assets/candidates/vosk.zip",
    ],
)
def test_pinned_plan_binding_or_archive_bytes_changed(inventory, relative):
    path = inventory.root / relative
    # Appended bytes leave the ZIP readable, so the outer seal matters.
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(Invalid):
        vk._assets(inventory.root)


@pytest.mark.parametrize("bad", ["changed", "missing", "extra", "linked"])
def test_unpacked_model_must_match_the_archive_exactly(inventory, bad):
    part = inventory.model / "part-13"
    if bad == "changed":
        part.write_bytes(b"part-12")
    elif bad == "missing":
        part.unlink()
    elif bad == "extra":
        _make(inventory.model / "part-14")
    else:
        # Keep both the relative names and the bytes unchanged.
        target = part.rename(inventory.root / "outside")
        part.symlink_to(target)
    with pytest.raises(Invalid):
        vk._assets(inventory.root)
