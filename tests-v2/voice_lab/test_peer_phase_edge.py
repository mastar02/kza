"""Exercise the real HF6 reader against physical LP180, LP203 and HF287 trees.

Historical fixtures supply paths and a pinned inventory hash. No Git or
digest overrides are used at test time. Reader modules travel with the
tree but are not part of the producer inventory hashes.
"""

from itertools import product

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import peer_phase as study
import test_peer_phase as history
from test_peer_phase_ambient import previous

_LP180 = "5f3d4c3786c91c62a31d9d0b282b872e8f5a6bd34802962ddc912da782d0aaa5"
_LP203 = "32eb7da364cb24b086959f9b1ca38b10333ebcb74895de15003dd406319e61e3"
_QUIET = "crates/nexa-audiod/src/runtime/quiet_context"
_MODULE = _QUIET + ".rs"
_TESTS = _QUIET + "/tests.rs"
_EDGE = _QUIET + "/edge.rs"
_TEST_EDGE = _QUIET + "/tests/edge.rs"
_CHANGED = (_MODULE, _TESTS, _EDGE, _TEST_EDGE)
_REPETITION = "crates/nexa-audiod/src/signal_watchdog/repetition.rs"
_SOFT_TEST = _QUIET + "/tests/soft.rs"
_SOFT = (_MODULE, _TESTS, _EDGE, _SOFT_TEST, _REPETITION)
_HF287 = history.GIT_INVENTORIES[history.HF287]
_RUNNERS = {
    "tests-v2/voice_lab/" + name
    for name in (
        "peer_phase.py",
        "peer_phase_events.py",
        "PEER_PHASE.md",
        "fresh_bank.py",
        "speaker_reads.py",
        "speaker_reserve.py",
    )
}


def _inventory(files):
    return sha(encode({k: v for k, v in files.items() if k not in _RUNNERS}))


@pytest.fixture(scope="module")
def latest():
    extra = next(paths for ref, _, paths in history._references() if ref == "8831af4c")
    keys = {history._key(k) for k in (*history.CORE, *extra, *history.HF5_DOCUMENTS)}
    assert len(keys) == 87 and not keys.intersection({_EDGE, _TEST_EDGE})
    keys.update((_EDGE, _TEST_EDGE, _SOFT_TEST))
    files = {}
    for key in keys | _RUNNERS:
        path = study.exp.ROOT / key
        assert path.is_file() and not path.is_symlink()
        files[key] = path.read_bytes()
    runtime = history._key("runtime.rs")
    files[runtime] = history.follow.previous(files[runtime])
    for name in history.clocks.BEFORE:
        key = history._key(name)
        files[key] = history.clocks.previous(name, files[key])
    for name in history.BEFORE_AF517:
        key = history._key(name)
        files[key] = history._before_receipt(name, files[key])
    for name in history.BEFORE_HF466:
        key = history._key(name)
        files[key] = history._before_lab(name, files[key])
    for name in history.BEFORE_AM1:
        key = history._key(name)
        files[key] = previous(name, files[key])
    assert len(files) == 90 + len(_RUNNERS)
    assert _inventory({k: sha(v) for k, v in files.items()}) == _HF287
    return files


def _before_repetition(raw):
    # Undo only the changed hunks of HF281-C. The complete trees on both
    # sides are pinned, including every unchanged line of this source.
    lines = raw.splitlines(keepends=True)
    lines[55:97] = [
        b"""        let lag = self.recent[..self.used]
            .iter()
            .position(|&previous| previous == tag)
            .map_or(0, |index| index + 1);
        self.recent.copy_within(..MAX_PERIOD - 1, 1);
        self.recent[0] = tag;
        self.used = (self.used + 1).min(MAX_PERIOD);

        if self.period != lag {
            self.period = lag;
            self.matches = 0;
            self.tonal = false;
        }
        if lag < 2 || self.matches >= RUN_FRAMES {
            return;
        }
        self.matches += 1;
        // Only inspect tone likeness in the final cycle of an otherwise
        // matching six seconds. Hold the result until the lag changes.
        if self.matches > RUN_FRAMES - lag && !self.tonal {
            self.tonal = near_periodic(frame);
        }
        if self.matches == RUN_FRAMES && !self.tonal {
            tracing::debug!(period_frames = lag, "short periodic frame repetition");
        }
"""
    ]
    lines[33:42] = [b"    used: usize,\n    period: usize,\n    matches: usize,\n"]
    del lines[8]
    return b"".join(lines)


@pytest.fixture(scope="module")
def sources(latest):
    files = latest.copy()
    del files[_SOFT_TEST]
    files[_MODULE] = files[_MODULE].replace(b" || self.soft_onset(first, frames)", b"")
    files[_TESTS] = files[_TESTS].replace(b"mod soft;\n", b"")
    lines = files[_EDGE].splitlines(keepends=True)
    del lines[13:73]
    files[_EDGE] = b"".join(lines).replace(b"FRAME_SAMPLES == WINDOW * 4 && ", b"")
    files[_REPETITION] = _before_repetition(files[_REPETITION])
    assert len(files) == 89 + len(_RUNNERS)
    assert _inventory({k: sha(v) for k, v in files.items()}) == _LP203
    return files


@pytest.fixture
def tree(sources, tmp_path, monkeypatch):
    # HF5 has its own input inventory. Here we need only its two files
    # bound by HF6, and all pins and directory reads must remain real.
    monkeypatch.setattr(study.hf, "_source", dict)
    for key, content in sources.items():
        path = tmp_path / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setattr(study.exp, "ROOT", tmp_path)
    monkeypatch.setattr(study.exp, "LAB", tmp_path / "tests-v2/voice_lab")
    return tmp_path


def _old_parent(key, raw):
    # 8831af4c and 25fca73a have identical bytes at both parents.
    fragments = [b"mod edge;\n"]
    if key == _MODULE:
        fragments.extend(
            (
                b"    SoftVote,\n",
                b"        } else if speech >= 0.50 {\n            Level::SoftVote\n",
                b"            || self.edge_rise(first, frames)\n",
            )
        )
    for fragment in fragments:
        assert raw.count(fragment) == 1
        raw = raw.replace(fragment, b"")
    assert (
        sha(raw)
        == {
            _MODULE: "772e8b165ecbeabfe37cff8f8c1c4bbd3d94b28cf255dfc55ba546b15e276f73",
            _TESTS: "26952635852aa4bb7843e297587f77647f96aef5717e5e6cb06044cf3412b34b",
        }[key]
    )
    return raw


@pytest.mark.parametrize("bits", ["".join(b) for b in product("01", repeat=4)])
def test_only_two_complete_edge_inventories(tree, sources, bits):
    # Independently switch each parent and the presence of each child.
    expected = {k: sha(v) for k, v in sources.items()}
    for key, bit in zip(_CHANGED, bits, strict=True):
        if bit == "0":
            if key in (_MODULE, _TESTS):
                old = _old_parent(key, sources[key])
                (tree / key).write_bytes(old)
                expected[key] = sha(old)
            else:
                (tree / key).unlink()
                del expected[key]
    if bits in ("0000", "1111"):
        assert _inventory(expected) == (_LP180 if bits == "0000" else _LP203)
        assert study._source()["hf6"] == expected
    else:
        # 7506fe65 already contains the final implementation but no edge tests.
        if bits == "1010":
            assert (
                _inventory(expected)
                == "418cb652d466d0237742eea2db5a58cb14ad7c4cc4b57ccc5f4b2cf718618cc1"
            )
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()


@pytest.mark.parametrize("key", _CHANGED)
@pytest.mark.parametrize("fault", ["byte", "link", "dangling"])
def test_edge_rejects_substitutions(tree, sources, key, fault):
    _reject_substitution(tree, sources, key, fault)


def _reject_substitution(tree, sources, key, fault):
    path = tree / key
    if fault == "byte":
        path.write_bytes(sources[key] + b"\n")
    else:
        target = tree / "outside.rs"
        path.rename(target)
        path.symlink_to(target)
        if fault == "dangling":
            target.unlink()
        else:
            assert path.read_bytes() == sources[key]
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()


def test_prior_edge_tests_cannot_stand_in_for_the_final_contrast(tree, sources):
    # Reverse the three 3182fd95 hunks, bottom up, and pin the exact d86a5b32
    # result. All four paths are present and both parents are already final.
    lines = sources[_TEST_EDGE].splitlines(keepends=True)
    lines[273:275] = [b"        p[i] = ([0.004; 4], 0.1);\n"]
    del lines[212:219]
    lines[203:208] = [
        b"        // For i=7 cross in W-16 itself. A crossing in W-17 would require\n",
        b"        // block 4 >= CROSS and a final level above CROSS. The penultimate\n",
        b"        // block is louder in magnitude, independent of the polarity.\n",
        b"        p[24 - 17].0[0] = Q / 2.;\n",
    ]
    old = b"".join(lines)
    assert (
        sha(old) == "15c7416f1980c8986e7a31ec5e0c5b7d668bc4fa33b0271aff59edf1f4bb0816"
    )
    expected = {k: sha(v) for k, v in sources.items()}
    expected[_TEST_EDGE] = sha(old)
    assert (
        _inventory(expected)
        == "24d986c9fabb04e0e8e46fbefb160be3af8e8a1e36ea53950d99d7f7372773ef"
    )
    (tree / _TEST_EDGE).write_bytes(old)
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()


@pytest.mark.parametrize("bits", ["".join(b) for b in product("01", repeat=5)])
def test_only_complete_soft_onset_and_watchdog_trees(tree, sources, latest, bits):
    expected = {k: sha(v) for k, v in sources.items()}
    for key, bit in zip(_SOFT, bits, strict=True):
        if bit == "1":
            (tree / key).write_bytes(latest[key])
            expected[key] = sha(latest[key])
    # Both standalone branches and every other partial combination fail.
    if bits in ("00000", "11111"):
        assert _inventory(expected) == (_LP203 if bits == "00000" else _HF287)
        assert study._source()["hf6"] == expected
    else:
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()


@pytest.mark.parametrize("key", _SOFT)
@pytest.mark.parametrize("fault", ["byte", "link", "dangling"])
def test_soft_and_watchdog_reject_substitutions(tree, latest, key, fault):
    for name in _SOFT:
        (tree / name).write_bytes(latest[name])
    assert _inventory(study._source()["hf6"]) == _HF287
    _reject_substitution(tree, latest, key, fault)
