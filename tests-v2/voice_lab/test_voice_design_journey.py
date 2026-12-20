"""VD54-R. No hardware, speech, remote services or GPU."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import journey_asr
import test_journey_join
import test_journey_run as fake
import voice_design_journey as r
import voice_design_matrix as matrix


@pytest.fixture
def slots():
    result = []
    for order in r.ORDERS:
        for i, c in enumerate(matrix.cases()):
            for j, profile in enumerate(("near", "far")):
                missing = i in (45, 72)
                x = (
                    None
                    if missing
                    else np.full(1280, (1 + 2 * i + j) / 32768, dtype="<f4")
                )
                marks = dict(
                    status="truncated" if missing else "ok",
                    pcm_sha256=sha(bytes([i, j])),
                    sha256=sha(bytes([i, j, 0])),
                    wav=None if missing else order + c["id"] + profile,
                )
                result.append((c, order, profile, x, marks))
    return result


def test_plan_is_frozen():
    assert r.exp.digest(r.exp.LAB / "VOICE_DESIGN_JOURNEY.md") == r.PLAN
    assert len(set(r.PINS)) == 4 and all(map(r.provenance.digest, r.PINS))


def position(i):
    return int(i["id"].split("-")[-1])


def test_exact_pair_population(slots):
    found = set()
    for k, b in enumerate(r.BLOCKS[:-1]):
        opts = dict(r.DEFAULTS, block=b)
        a = r.calendar(slots, opts)
        z = r.calendar(slots, dict(opts, order="reverse"))
        assert len(a) == len(z) == r.SIZES[k]
        assert [position(row) + 240 for row in a] == list(map(position, reversed(z)))
        for row in a:
            i = position(row)
            assert i not in found
            found.add(i)
            case = slots[i][0]
            assert (k < 3) == case["request"]
            assert row["initial"] == {
                "on": "off_off",
                "room_on": "off_off",
                "room_off": "on_on",
            }.get(case["expected"], "on_off")
            assert row.keys() == {"id", "scene", "fault", "model", "initial"}
            assert (row["scene"], row["model"], row["fault"]) == (
                "solo",
                "silent",
                "none",
            )
    assert found == set(range(240)) - {90, 91, 144, 145}
    assert [position(o) for o in r.calendar(slots, r.DEFAULTS)] == [2, 3, 40, 41]


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate",
        "profile",
        "lost",
        "reverse",
        "pcm",
        "missing",
        "marks",
        "cross_label",
    ],
)
def test_refuse_inconsistent_signals(slots, bad):
    if bad == "duplicate":
        for k in (1, 241):
            slots[k][-1]["pcm_sha256"] = slots[0][-1]["pcm_sha256"]
    if bad == "profile":
        slots[0], slots[1] = slots[1], slots[0]
    if bad == "lost":
        slots.pop()
    if bad == "reverse":
        slots[0] = slots[240]
    if bad == "pcm":
        slots[240][3][0] = 0
    if bad == "missing":
        for i in (0, 240):
            slots[i] = (*slots[i][:3], None, slots[i][4])
    if bad == "marks":
        slots[315][-1]["sha256"] = "a" * 64
    if bad == "cross_label":
        slots[240][0]["expected"] = "off"
    with pytest.raises(Invalid):
        r.calendar(slots, r.DEFAULTS)


@pytest.mark.parametrize(
    "options",
    [
        dict(block=None),
        dict(order="right"),
        dict(fault=True),
        dict(model="suggest"),
        dict(scene="outside"),
        dict(initial="on_off"),
    ],
)
def test_bad_options(slots, options):
    with pytest.raises(Invalid):
        r.calendar(slots, dict(r.DEFAULTS, **options))


def empty():
    s = test_journey_join.server()
    s["identity"] = fake.registry()["identity"]
    return s


@pytest.fixture
def trial(tmp_path, slots, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    wt = root / "worktree"
    binary = wt / "target/release/deps" / ("voice_lab-" + "2" * 16)
    binary.parent.mkdir(parents=True)
    order = r.calendar(slots, r.DEFAULTS)
    rows = b"".join(
        encode(dict(fake.row(case), schema=r.house.SCHEMA)) for case in order
    )
    script = (
        b"""#!/bin/sh
set -eu
umask 077
test "$1" = --ignored
test "$2" = --exact
test "$3" = journey::live_synthetic_voice_design
if [ "$4" = --list ];then
    test -z "${NEXA_FJ_ROOT-}"
    echo "$3: test"
    exit 0
fi
test "$4" = --test-threads=1
test "$5" = --nocapture
test "$NEXA_FJ_RUN" = "$PWD"
test -f input.json
test -z "${HOME-}"
cat > receipts.jsonl <<'END'
"""
        + rows
        + b"""END
echo 'test result: ok. 1 passed; 0 failed;'
"""
    )
    binary.write_bytes(script)
    binary.chmod(0o700)
    rev = "a" * 40

    def git(w, *args):
        assert w == wt
        return {
            ("rev-parse", "HEAD"): rev,
            ("status", "--porcelain", "--untracked-files=all"): "",
            ("rev-parse", "--show-toplevel"): str(wt),
        }[args]

    monkeypatch.setattr(r.src, "git", git)
    monkeypatch.setattr(r.src, "native_assets", lambda _: r.src.ASSETS)
    monkeypatch.setattr(r.fj, "source", fake.source)

    def catalog(loc, *pins):
        assert loc == root and pins == r.PINS
        return slots

    monkeypatch.setattr(r.adapter, "load", catalog)

    @asynccontextmanager
    async def serve(base, runtime):
        assert base == root and not list(runtime.iterdir())
        yield SimpleNamespace(snapshot=empty)

    monkeypatch.setattr(journey_asr, "serve", serve)
    return root, root / "vd54r-sandbox", wt, binary, rev, sha(script), dict(r.DEFAULTS)


def test_acquire_and_verify_on_separate_protocol(trial, monkeypatch):
    root, out, *_ = trial
    assert r.provenance.digest(asyncio.run(r.run(*trial, preflight=True)))
    assert not out.exists()
    pin = asyncio.run(r.run(*trial))
    with pytest.raises(Invalid):
        asyncio.run(r.run(*trial))
    monkeypatch.setattr(journey_asr, "serve", None)
    rows, calls, idx = r.verified(root, out, pin)
    assert len(rows) == idx["cases"] == 4 and calls == empty()
    assert idx["binary"]["test"] == r.house.TEST and idx["schema"] == r.SCHEMA
    assert all(row["schema"] == r.house.SCHEMA for row in rows)
    with pytest.raises(Invalid):
        r.src.wire_schema(r.house.TEST)
    with pytest.raises(Invalid):
        asyncio.run(r.child.native(None, None, None, 4, test=r.house.TEST))
    with pytest.raises(Invalid):
        r.verified(root, out, "f" * 64)
    with pytest.raises(Invalid):
        r.src.rows((out / "receipts.jsonl").read_bytes(), [d["case"] for d in rows])


@pytest.mark.parametrize("bad", ["rows", "index", "raw", "other", "perm"])
def test_no_unsealed_files(trial, bad):
    root, out, *_ = trial
    pin = asyncio.run(r.run(*trial))
    if bad == "perm":
        (out / "asr.json").chmod(0o644)
    else:
        f = (
            out
            / {
                "rows": "receipts.jsonl",
                "index": "index.json",
                "raw": "asr.json",
                "other": "unknown",
            }[bad]
        )
        f.write_bytes(b"{}")
    with pytest.raises(Invalid):
        r.verified(root, out, pin)


@pytest.mark.parametrize(
    "bad", ["turns", "timing", "unmatched", "asr", "driver", "pin", "options", "scope"]
)
def test_invalid_even_when_rehashed(trial, slots, bad):
    root, out, *_ = trial
    pin = asyncio.run(r.run(*trial))
    rows, calls, idx = r.verified(root, out, pin)
    if bad == "turns":
        rows.reverse()
    if bad == "timing":
        idx["native"]["wall_ns"] = True
    if bad == "unmatched":
        calls = fake.registry()
    if bad == "asr":
        calls["identity"]["language"] = "en"
    if bad == "driver":
        idx["driver"].clear()
    if bad == "pin":
        idx["bank"] = []
    if bad == "scope":
        idx["physical_actions_measured"] = True
    if bad == "options":
        idx["options"]["block"] = "other"
    raw, reads = b"".join(map(encode, rows)), encode(calls)
    idx["files"] = dict(zip(r.OUTPUTS[:2], (sha(raw), sha(reads)), strict=True))
    with pytest.raises(Invalid):
        r._read(slots, encode(idx), raw, reads)


def test_acquisition_checks_after_and_does_not_publish_partial(trial, monkeypatch):
    previous = r._measure

    async def drift(*args):
        result = await previous(*args)
        trial[3].write_bytes(b"")
        return result

    monkeypatch.setattr(r, "_measure", drift)
    with pytest.raises(Invalid):
        asyncio.run(r.run(*trial))
    assert not trial[1].exists()


def test_no_passthrough(trial, monkeypatch, capsys):
    def fail(*a):
        raise Invalid("vd54r_untrusted")

    monkeypatch.setattr(r, "verified", fail)
    assert r.main([str(trial[0]), str(trial[1]), "--verify", "a" * 64]) == 2
    assert capsys.readouterr().err == "VD54-R invalid\n"
