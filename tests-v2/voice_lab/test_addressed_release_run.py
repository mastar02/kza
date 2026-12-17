"""BA16-R. Restore a private miniature BA15 matrix and bind the BA16 CLI."""

from itertools import product
import json
from types import SimpleNamespace

import pytest

import addressed_release_run as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_addressed_release as fixtures
from test_addressed_release import _lines, _rows

campaign = fixtures.campaign

COUNTS = dict(current=9, observe=11, veto=10)
PRIOR = ["internal_control", "unaddressed_check"]
BLOCKS = ["internal_control", "new_control_publication", "unaddressed_check"]
SOURCE = "a" * 40
FIRST = "forward-on_off-silent-current.jsonl"
LAST = "reverse-on_off-silent-current.jsonl"
ARM = "input-current.jsonl"


def _schedule():
    settings = list(
        product(
            ("off_off", "off_on", "on_off", "on_on"), ("silent", "turn_on", "turn_off")
        )
    )
    settings.remove(("on_off", "silent"))
    forward = [
        (initial, mode, arm)
        for initial, mode in [("on_off", "silent"), *settings]
        for arm in COUNTS
    ]
    return tuple(
        (f"{label}-{initial}-{mode}-{arm}.jsonl", f"input-{arm}.jsonl", initial, mode)
        for label, items in (("forward", forward), ("reverse", reversed(forward)))
        for initial, mode, arm in items
    )


def _write(path, body):
    path.write_bytes(body)
    path.chmod(0o600)


@pytest.fixture(scope="module")
def baseline(tmp_path_factory, campaign):
    """Use the original BA15 serializer and receipt validation on 9/11/10 slots."""
    folder = tmp_path_factory.mktemp("matrix").resolve()
    folder.chmod(0o700)
    inputs, outputs = campaign
    cols = {a: _lines(_rows(data)[: COUNTS[a]]) for a, data in inputs.items()}
    stored = {f"input-{a}.jsonl": body for a, body in cols.items()}
    pins = {}
    for name, src, _, _ in _schedule():
        arm = name.removesuffix(".jsonl").rsplit("-", 1)[1]
        rows = _rows(outputs[name])[: COUNTS[arm]]
        for row in rows:
            row["input_sha256"] = list(bytes.fromhex(sha(stored[src])))
        stored[name] = _lines(rows)
        pins[name] = sha(stored[name])
    for name, body in stored.items():
        _write(folder / name, body)

    def score(batch, rows, initial, mode, blocks):
        # The authenticated capture and full-speech score belong to BA15.
        assert {a: len(receipts) for a, receipts in rows.items()} == COUNTS
        blocks["observe"].add("new_control_publication")
        return dict(initial=initial, mode=mode)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lab.m, "_score", score)
        stored["index.json"] = lab.m._inspect(
            folder,
            None,
            cols,
            "50",
            pins,
            dict(summary_sha256=lab.SUMMARY),
            PRIOR,
            replay=False,
        )
    assert len(stored) == 76
    return stored


@pytest.fixture
def driver(tmp_path, monkeypatch, baseline):
    root = tmp_path.resolve() / "lab"
    root.mkdir(mode=0o700)
    folder = root / "ba15-house-50"
    folder.mkdir(mode=0o700)
    for name, body in baseline.items():
        _write(folder / name, body)
    index = folder / "index.json"
    state = SimpleNamespace(
        root=root,
        folder=folder,
        index=index,
        record=json.loads(index.read_bytes()),
        out=root / "ba16-check",
        brain=root / "worker",
        calls=[],
    )
    monkeypatch.setattr(lab, "COUNTS", COUNTS.copy())
    monkeypatch.setattr(lab, "MATRIX", sha(baseline["index.json"]))
    monkeypatch.setattr(lab.house.exp, "source", lambda: dict(git=SOURCE, dirty=False))

    def reseal():
        raw = encode(state.record)
        _write(index, raw)
        monkeypatch.setattr(lab, "MATRIX", sha(raw))

    def forbidden(*args):
        pytest.fail("unexpected simulator launch")

    def execute(brain, version, src, dest, pin, initial, mode):
        assert brain == state.brain and version == "51"
        assert src.read_bytes() == baseline[src.name] and pin == sha(baseline[src.name])
        state.calls.append((dest.name, src.name, initial, mode))
        raw = baseline[dest.name]
        _write(dest, raw)
        return sha(raw)

    state.reseal = reseal
    state.forbid = lambda: monkeypatch.setattr(lab.house.frozen, "execute", forbidden)
    state.allow_double = lambda: monkeypatch.setattr(
        lab.house.frozen, "execute", execute
    )
    state.main = lambda *args: lab.main(list(map(str, (root, state.out, *args))))
    state.forbid()
    return state


def test_restore_launch_and_reverify_without_workers_keep_all_earlier_blocks(
    driver, capsys, monkeypatch
):
    d = driver
    batch = lab.load(d.root)
    assert batch.schedule == _schedule()
    assert batch.columns == {
        f"input-{arm}.jsonl": (d.folder / f"input-{arm}.jsonl").read_bytes()
        for arm in COUNTS
    }
    assert batch.metadata == dict(
        baseline=sha(d.index.read_bytes()),
        baseline_git=lab.identity("50")["commit"],
        summary=lab.SUMMARY,
        prior_blockers=BLOCKS,
        publications=COUNTS,
        baseline_outputs=d.record["output_sha256"],
    )
    d.allow_double()
    assert d.main("--brain", d.brain) == 0
    raw = (d.out / "index.json").read_bytes()
    index = json.loads(raw)
    pin = sha(raw)
    assert capsys.readouterr().out == pin + "\n"
    assert tuple(d.calls) == _schedule() and len(d.calls) == 72
    assert index["suite"] == "ba16" and index["version"] == "51"
    assert (
        index["simulation"] == lab.identity("51")
        and index["evidence"] == batch.metadata
    )
    assert index["output_sha256"] == d.record["output_sha256"]
    assert index["schedule"] == list(map(list, _schedule()))
    assert not index["production_authorized_by_report"]
    assert index["outcome"]["comparison"]["blockers"] == []
    assert index["outcome"]["comparison"]["distinct_waves"]["semantic"] == 0
    assert index["outcome"]["blockers"] == BLOCKS
    assert not any(token in raw for token in (b"blind-", b"light.fixture", b"Nexa"))
    d.forbid()
    # A different reader revision must still forward the original producer.
    monkeypatch.setattr(
        lab.house.exp, "source", lambda: dict(git="b" * 40, dirty=False)
    )
    assert d.main("--verify", pin, "--producer", SOURCE) == 0
    output = capsys.readouterr()
    assert output.out == pin + "\n" and output.err == ""
    # Reverification must also reopen the original, not trust its cached copy.
    (d.folder / LAST).write_bytes(b"private-sentinel\n")
    assert d.main("--verify", pin, "--producer", SOURCE) == 1
    output = capsys.readouterr()
    assert output.out == "" and output.err == "ba16_comparison_failed\n"


def test_foreign_build_rejected_before_any_cli_launch(driver, capsys):
    driver.record["brain"] = lab.identity("51")["commit"]
    driver.reseal()
    assert driver.main("--brain", driver.brain) == 1
    output = capsys.readouterr()
    assert output.out == "" and output.err == "ba16_comparison_failed\n"
    assert not driver.out.exists()


def test_additive_blockers_and_direction_survive_real_release_comparison(driver):
    d = driver
    batch = lab.load(d.root)
    outputs = {name: (d.folder / name).read_bytes() for name, *_ in batch.schedule}
    rows = _rows(outputs[LAST])
    rows[0]["tail_checked"] = False
    outputs[LAST] = _lines(rows)
    report = batch.score(outputs)
    assert report["blockers"] == sorted(
        BLOCKS + ["unstable_after", "risk_after", "new_risk", "lost_outcome"]
    )
    cell = report["comparison"]["conditions"]["on_off"]["silent"]["current"]
    assert cell["repeat"] == dict(before=0, after=1)
    assert cell["version"]["reverse"]["paired"]["verified_action"]["lost"] == 1
    assert cell["version"]["forward"]["divergent"] == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema", "wrong"),
        ("suite", "ba16"),
        ("version", "51"),
        ("brain", lab.identity("51")["commit"]),
        ("synthetic_only", 1),
        ("independent_validation", 0),
        ("production_authorized_by_report", True),
        ("physical_actions_measured", True),
        ("prior_blockers", BLOCKS),
        ("blockers", PRIOR),
    ],
)
def test_even_a_resealed_foreign_or_promotable_matrix_is_refused(driver, key, value):
    assert encode(driver.record[key]) != encode(value)
    driver.record[key] = value
    driver.reseal()
    with pytest.raises(Invalid, match="^ba16_origin$"):
        lab.load(driver.root)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("summary", "ba16_origin"),
        ("mirror", "ba16_origin"),
        ("input_key", "ba16_origin"),
        ("output_key", "ba16_origin"),
        ("bad_pin", "ba16_pin"),
        ("index", "ac7_seal"),
        ("wrong_input", "ac7_seal"),
        ("wrong_output", "ac7_seal"),
        ("extra_file", "ba16_files"),
        ("missing_file", "ba16_files"),
        ("private_dir", "ac7_private"),
        ("private_input", "ac7_private"),
        ("private_output", "ac7_private"),
        ("counts", "ba16_counts"),
        ("truncated", "ba16_baseline"),
    ],
)
def test_each_original_inventory_failure_has_its_own_cause(driver, fault, reason):
    d = driver
    if fault == "summary":
        d.record["source"]["summary_sha256"] = "f" * 64
    elif fault == "mirror":
        d.record["schedule"][-1], d.record["schedule"][-2] = d.record["schedule"][-2:]
    elif fault == "input_key":
        del d.record["input_sha256"][ARM]
    elif fault == "output_key":
        d.record["output_sha256"]["other.jsonl"] = "1" * 64
    elif fault == "bad_pin":
        d.record["input_sha256"][ARM] = "g" * 64
    elif fault == "wrong_input":
        d.record["input_sha256"][ARM] = d.record["input_sha256"]["input-observe.jsonl"]
    elif fault == "wrong_output":
        d.record["output_sha256"][LAST] = d.record["output_sha256"][FIRST]
    elif fault == "extra_file":
        _write(d.folder / "unknown", b"sentinel")
    elif fault == "missing_file":
        (d.folder / LAST).unlink()
    elif fault == "private_dir":
        d.folder.chmod(0o750)
    elif fault == "private_input":
        (d.folder / ARM).chmod(0o640)
    elif fault == "private_output":
        (d.folder / LAST).chmod(0o640)
    elif fault in ("counts", "truncated"):
        name, table = (
            (ARM, "input_sha256") if fault == "counts" else (LAST, "output_sha256")
        )
        raw = _lines(_rows((d.folder / name).read_bytes())[:-1])
        (d.folder / name).write_bytes(raw)
        d.record[table][name] = sha(raw)
    d.reseal()
    if fault == "index":
        d.index.write_bytes(d.index.read_bytes() + b"\n")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.load(d.root)


@pytest.mark.parametrize(
    "key",
    [
        "synthetic_only",
        "independent_validation",
        "production_authorized_by_report",
        "physical_actions_measured",
        "internal_checks_measured",
        "free_text_stream_tested",
        "full_speech_coverage_measured",
    ],
)
def test_scope_cannot_be_overridden_by_the_scoring_callback(driver, monkeypatch, key):
    batch = lab.load(driver.root)
    fields = dict(
        schema="nexa-synthetic-addressed-release-v1",
        waves=1152,
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        internal_checks_measured=False,
        free_text_stream_tested=False,
        full_speech_coverage_measured=False,
        blockers=[],
    )
    monkeypatch.setattr(lab.compare, "summarize", lambda *args: fields)
    assert batch.score({})["blockers"] == BLOCKS
    fields[key] = not fields[key]
    with pytest.raises(Invalid, match="^ba16_scope$"):
        batch.score({})
