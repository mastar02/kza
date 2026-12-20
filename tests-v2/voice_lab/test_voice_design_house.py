"""VD54-K. All inputs are invented. No native journey or ASR is started."""

from itertools import product
from types import SimpleNamespace
import subprocess

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import journey_inputs as fj
import voice_design_house as house

OPTIONS = dict(scene="solo", initial="on_off", model="silent", fault="none")
IDS = ["blind-vd54-479", "blind-vd54-000"]
NAME = "journey::live_synthetic_voice_design"
SCHEMA = "nexa-synthetic-journey-vd54-r1"


def test_all_original_slots_including_both_views_and_replicas():
    missing = {90, 91, 144, 145, 330, 331, 384, 385}
    present = [f"blind-vd54-{i:03d}" for i in range(480) if i not in missing]
    assert len(present) == 472
    for ids in (present, present[::-1]):
        batches = [house.schedule(ids[i : i + 80], OPTIONS) for i in range(0, 472, 80)]
        assert [len(b) for b in batches] == [80] * 5 + [72]
        assert [c for batch in batches for c in batch] == [
            dict(id=k, **OPTIONS) for k in ids
        ]
    for i in missing:
        with pytest.raises(Invalid, match="vd54k_batch"):
            house.schedule([f"blind-vd54-{i:03d}"], OPTIONS)


@pytest.mark.parametrize(
    "ids",
    [
        [],
        tuple(IDS),
        IDS * 2,
        [f"blind-vd54-{i:03d}" for i in range(81)],
        [None],
        [[]],
        [False],
        ["blind-vd54-00"],
        ["blind-vd54-0000"],
        ["blind-vd54-480"],
        ["blind-vd54-０００"],
        ["../blind-vd54-004"],
        ["tune-0-000-0"],
        ["blind-vd54-000\n"],
    ],
)
def test_reject_invalid_identity_and_sizes(ids):
    with pytest.raises(Invalid, match="vd54k_batch"):
        house.schedule(ids, OPTIONS)


def test_closed_simulated_states_and_explicit_initial_only():
    for scene, initial, model, fault in product(
        fj.SCENES, fj.INITIALS[1:], fj.MODELS, fj.FAULTS
    ):
        opts = dict(scene=scene, initial=initial, model=model, fault=fault)
        assert house.schedule(IDS, opts) == [dict(id=k, **opts) for k in IDS]
    for field in OPTIONS:
        for bad in (None, True, "other", []):
            with pytest.raises(Invalid, match="vd54k_options"):
                house.schedule(IDS, dict(OPTIONS, **{field: bad}))
        with pytest.raises(Invalid, match="vd54k_options"):
            house.schedule(IDS, {k: v for k, v in OPTIONS.items() if k != field})
    for opts in (
        None,
        fj.DEFAULTS,
        dict(OPTIONS, initial="primary"),
        dict(OPTIONS, label="on"),
    ):
        with pytest.raises(Invalid, match="vd54k_options"):
            house.schedule(IDS, opts)


def receipt(case):
    return dict(
        schema=SCHEMA,
        case=case,
        origin_ms=1,
        end_ms=2**64 - 1,
        offset_ms=-(2**63),
        consent_continuous=False,
        drain_timeout=True,
        events=[
            dict(event="subscribe", us=None, body={}),
            dict(event="publication", us=2**64 - 1, body={}),
        ],
        chunks=[dict(id="a", zone="desk", samples=2**64 - 1, end=True, rate=2**32 - 1)],
        speech=["synthetic"],
        audio={},
        house={},
        catalog={},
        history={},
    )


def wire(order):
    return b"".join(encode(receipt(case)) for case in order)


def test_schema_separation_even_on_the_same_payload_and_80_rows():
    order = house.schedule(
        [f"blind-vd54-{i:03d}" for i in reversed(range(80))], OPTIONS
    )
    raw = wire(order)
    assert house.rows(raw, order) == [receipt(c) for c in order]
    for name, tag in [(fj.TEST, fj.SCHEMA), (fj.MARGIN_TEST, fj.MARGIN_SCHEMA)]:
        other = raw.replace(SCHEMA.encode(), tag.encode())
        assert len(fj.rows(other, order, test=name)) == 80
        with pytest.raises(Invalid):
            house.rows(other, order)
        with pytest.raises(Invalid):
            fj.rows(raw, order, test=name)


def test_cannot_pair_a_forged_schedule_even_when_the_receipt_agrees():
    first, second = house.schedule(IDS, OPTIONS)
    for order in (
        [first, first],
        [first, dict(second, initial="off_on")],
        [dict(second, initial="primary")],
        [dict(first, label=True)],
        [dict(first, id="blind-vd54-330")],
        [None],
        [first] * 81,
    ):
        with pytest.raises(Invalid):
            house.rows(wire(order), order)


def test_rows_reject_missing_swapped_duplicate_or_invalid_json():
    order = house.schedule(IDS, OPTIONS)
    raw = wire(order)
    for bad in (
        raw.decode(),
        raw[:-1],
        raw + b"\n",
        wire(order[:1]),
        wire(order[::-1]),
        wire(order[:1] * 2),
        raw.replace(b'"schema":', b'"schema":"other","schema":', 1),
        raw.replace(b'"body":{}', b'"body":1e999', 1),
        raw.replace(b"synthetic", b"\xff", 1),
    ):
        with pytest.raises(Invalid):
            house.rows(bad, order)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("origin_ms", True),
        ("origin_ms", 0),
        ("end_ms", 2**64),
        ("end_ms", 0),
        ("offset_ms", 2**63),
        ("offset_ms", False),
        ("offset_ms", -(2**63) - 1),
        ("consent_continuous", 1),
        ("drain_timeout", 0),
        ("events", {}),
        ("chunks", False),
        ("speech", [None]),
        ("audio", []),
        ("history", None),
        ("house", 0),
        ("catalog", []),
        ("unexpected", "extra"),
    ],
)
def test_receipt_types_and_bounds(field, bad):
    order = house.schedule(IDS[:1], OPTIONS)
    with pytest.raises(Invalid):
        house.rows(encode(dict(receipt(order[0]), **{field: bad})), order)


def test_event_and_chunk_boundaries():
    order = house.schedule(IDS[:1], OPTIONS)
    row = receipt(order[0])
    row["events"] = [row["events"][0]] * 2048
    assert house.rows(encode(row), order) == [row]
    row["events"].append(row["events"][0])
    with pytest.raises(Invalid):
        house.rows(encode(row), order)
    for group, mutations in [
        (
            "events",
            [
                dict(us=False),
                dict(us=-1),
                dict(us=2**64),
                dict(event=1),
                dict(extra=True),
            ],
        ),
        (
            "chunks",
            [
                dict(zone=1),
                dict(id=None),
                dict(samples=-1),
                dict(samples=True),
                dict(rate=2**32),
                dict(end=0),
                dict(extra=0),
            ],
        ),
    ]:
        for change in mutations:
            row = receipt(order[0])
            row[group][0].update(change)
            with pytest.raises(Invalid):
                house.rows(encode(row), order)


@pytest.fixture
def release(tmp_path, monkeypatch):
    wt = tmp_path.resolve()
    path = "target/release/deps/voice_lab-" + "a" * 16
    binary = wt / path
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"synthetic executable")
    binary.chmod(0o700)
    ref = "b" * 40
    pin = sha(binary.read_bytes())

    def git(root, *args):
        assert root == wt
        return {
            ("rev-parse", "HEAD"): ref,
            ("rev-parse", "--show-toplevel"): str(wt),
            ("status", "--porcelain", "--untracked-files=all"): "",
        }[args]

    monkeypatch.setattr(fj, "git", git)
    return wt, binary, ref, pin


def test_target_checks_release_before_listing_and_binds_ignored_test(
    release, monkeypatch
):
    wt, binary, revision, pin = release
    calls = []

    def listing(args, **kwargs):
        assert args == [
            str(binary),
            "--ignored",
            "--exact",
            NAME,
            "--list",
            "--format",
            "terse",
        ]
        assert kwargs["cwd"] == wt and kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["env"] == dict(
            PATH="/usr/bin:/bin", LC_ALL="C", CUDA_VISIBLE_DEVICES=""
        )
        assert kwargs["timeout"] > 0 and kwargs["check"] and kwargs["capture_output"]
        calls.append(1)
        return SimpleNamespace(stdout=f"{NAME}: test\n".encode())

    monkeypatch.setattr(subprocess, "run", listing)
    linked = binary.with_name("voice_lab-" + "f" * 16)
    linked.symlink_to(binary)
    for args in (
        (wt, binary, revision, "0" * 64),
        (wt, binary, "0" * 40, pin),
        (wt, linked, revision, pin),
    ):
        with pytest.raises(Invalid):
            house.target(*args)
    binary.chmod(0o722)
    with pytest.raises(Invalid):
        house.target(*release)
    assert not calls
    binary.chmod(0o700)
    assert house.target(*release) == dict(
        git=revision, sha256=pin, path=binary.relative_to(wt).as_posix(), test=NAME
    )
    assert calls == [1]


def test_missing_wrong_test_listing_errors_and_late_replacement(
    release, monkeypatch, capsys
):
    exact = f"{NAME}: test\n".encode()
    for stdout in (
        b"",
        exact * 2,
        b"journey::live_synthetic_house: test\n",
        exact + b"canary\n",
    ):
        monkeypatch.setattr(
            subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=stdout)
        )
        with pytest.raises(Invalid, match="^vd54k_test$"):
            house.target(*release)

    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["canary"], stderr=b"canary")

    monkeypatch.setattr(subprocess, "run", failed)
    with pytest.raises(Invalid, match="^vd54k_list$"):
        house.target(*release)
    assert capsys.readouterr() == ("", "")

    def swapped(*args, **kwargs):
        release[1].write_bytes(b"changed")
        return SimpleNamespace(stdout=exact)

    monkeypatch.setattr(subprocess, "run", swapped)
    with pytest.raises(Invalid):
        house.target(*release)
