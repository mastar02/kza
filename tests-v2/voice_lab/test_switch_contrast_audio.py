"""WK356-A. The positive and corrupted examples contain no outside inputs."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import lost_replay
import read_capacity
import switch_contrast_audio as a


def _small():
    pcm = {}
    for i in range(1, 5):
        x = np.arange(1280, dtype="<f4") * np.float32(i / 32768)
        x.flags.writeable = False
        pcm[sha(x)] = x
    return pcm


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pcm = _small()
    raw = encode(dict(manifest={"rows": [[k, len(x)] for k, x in pcm.items()]}))
    (root / "wn13-inputs.json").write_bytes(raw)
    (root / "wn13-inputs.json").chmod(0o600)
    a.stage.store_new(
        root,
        root / a.FOLDER,
        {a.DOCUMENT: raw, **{k + ".f32": x.tobytes() for k, x in pcm.items()}},
    )
    monkeypatch.setattr(a, "MANIFEST", sha(raw))
    monkeypatch.setattr(a, "_sizes", lambda doc: dict(doc["rows"]))
    return root, pcm


def test_signals_remain_read_only_and_in_first_occurrence_order(archive):
    root, pcm = archive
    restored = a.load(root)
    assert list(restored) == list(pcm)
    for k, x in restored.items():
        assert x.tobytes() == pcm[k].tobytes() and not x.flags.writeable
    f = root / a.FOLDER / (next(iter(pcm)) + ".f32")
    f.write_bytes(bytes(f.stat().st_size))
    with pytest.raises(Invalid, match="ac7_seal"):
        a.load(root)


def test_unexpected_files_in_an_input_invalidate_it(archive):
    root, _ = archive
    (root / a.FOLDER / "extra").touch()
    with pytest.raises(Invalid, match="wk356_files"):
        a.load(root)


@pytest.mark.parametrize(
    "mode", ["order", "mutation", "wrong_type", "multi", "short", "hash"]
)
def test_invalid_wave_or_slot_never_reaches_decoding(mode):
    p = _small()
    key = next(iter(p))
    sizes = {k: x.size for k, x in p.items()}
    if mode == "order":
        p = dict(reversed(p.items()))
    if mode == "mutation":
        p[key].flags.writeable = True
    if mode == "wrong_type":
        p[key] = p[key].view("<i4")
    if mode == "multi":
        p[key] = p[key].reshape(2, -1)
    if mode == "short":
        p[key] = p[key][:-1]
    if mode == "hash":
        p[key] = p[list(p)[-1]]
    with pytest.raises(Invalid, match="wk356_pcm|wk356_values"):
        a._check(p, sizes)


def test_full_manifest_cannot_be_reordered_or_substituted(monkeypatch):
    rows = [[f"{i:064x}", (42 + (i < 276)) * 1280] for i in range(521)]

    def fix():
        monkeypatch.setattr(a, "ROWS", sha(encode(rows)))
        monkeypatch.setattr(a, "KEYS", sha(encode([k for k, n in rows])))
        return dict(rows=rows, rows_sha256=a.ROWS, keys_sha256=a.KEYS)

    doc = fix()
    assert len(a._sizes(doc)) == 521
    rows.reverse()
    with pytest.raises(Invalid, match="wk356_rows"):
        a._sizes(doc)
    rows[0][0] = rows[1][0]
    with pytest.raises(Invalid, match="wk356_sequence"):
        a._sizes(fix())
    rows[0][1] = 122
    with pytest.raises(Invalid, match="wk356_rows"):
        a._sizes(fix())


@pytest.fixture
def fake(archive, monkeypatch):
    root, pcm = archive
    state = {"binary": 1}
    config = dict(
        reader=a.READER,
        engine=dict(cpu_threads=4, compute_type="int8_float32"),
        binaries={k: k * 2 for k in ("base", "wla1", "wla2")},
    )

    def spec(*_):
        return deepcopy(state), config

    def source():
        return dict(driver="a" * 40)

    def acquire(r, p, arm, threads, order):
        assert r == root and list(p) == list(pcm) and threads == 4
        rows = [
            dict(
                samples=x.size,
                key=k,
                text="Nexa",
                wall_ns=1280000,
                cpu_ns=741000,
                worker_ms=1,
                avg_logprob=-0.5,
                compression_ratio=1.0,
                no_speech_prob=0.0,
            )
            for k, x in p.items()
        ]
        if order == "reverse":
            rows.reverse()
        return dict(rows=rows, load_ns=1000000000, rss_kib=1234)

    monkeypatch.setattr(lost_replay, "_source", spec)
    monkeypatch.setattr(a, "_source", source)
    monkeypatch.setattr(read_capacity, "_measure", acquire)
    return root, state, acquire


@pytest.mark.parametrize(("order", "arm"), a.STEPS)
def test_replay_preserves_all_observations_without_running_the_reader(
    fake, monkeypatch, order, arm
):
    root, *_ = fake
    path = root / (a.PAGES + order + "-" + arm)
    h = a.ct2(root, None, order, arm)

    def blocked(*_):
        pytest.fail("reader reused")

    monkeypatch.setattr(read_capacity, "_measure", blocked)
    assert a.ct2(root, None, order, arm, h) == h
    with pytest.raises(Invalid, match="wk356_existing"):
        a.ct2(root, None, order, arm)
    data = json.loads((path / a.DOCUMENT).read_bytes())
    assert data["arm"] == arm and data["order"] == order
    assert data["synthetic_only"] and not data["household_audio"]
    assert (
        not data["physical_actions_measured"]
        and not data["production_authorized_by_report"]
    )
    data["arm"] = "other"
    content = encode(data)
    (path / a.DOCUMENT).write_bytes(content)
    with pytest.raises(Invalid, match="wk356_repeat"):
        a.ct2(root, None, order, arm, sha(content))


@pytest.mark.parametrize(
    ("what", "reason"),
    [
        ("drift", "wk356_change"),
        ("order", "wt102_row"),
        ("count", "wt102_count"),
        ("extra", "cr195_clock"),
    ],
)
def test_fail_closed_before_write(fake, monkeypatch, what, reason):
    root, state, acquire = fake

    def broken(*args):
        p = acquire(*args)
        if what == "drift":
            state["binary"] = 2
        elif what == "order":
            p["rows"].reverse()
        elif what == "count":
            p["rows"].pop()
        elif what == "extra":
            p["extra"] = 0
        return p

    monkeypatch.setattr(read_capacity, "_measure", broken)
    with pytest.raises(Invalid, match=reason):
        a.ct2(root, None, "forward", "wla1")
    assert not (root / (a.PAGES + "forward-wla1")).exists()


def test_invalid_input_is_opaque(archive, capsys):
    root, _ = archive
    assert (
        a.main(
            [
                str(root),
                "ct2",
                "/tmp/unused",
                "forward",
                "base",
                "--verify",
                "x",
                "--verify",
                "y",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert not captured.out and captured.err == "WK356 acquisition failed\n"
