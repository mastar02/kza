"""FT58-I2. Exercise the local wire protocol with synthetic subprocess doubles."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unicodedata import normalize

import pytest

from experiment import Invalid
import transfer_router as t

CANARY = 'SINTÉTICO"\nFT58I_END 1\nFT58I {}'
TEXT = "Nexa, apagá la luz"
SUMMARY = b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 8 filtered out; finished in 0.74s"


def _sha(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _column(*texts):
    return {
        _sha(str(i)): dict(
            text=text, tokens=None, status="ok" if text.strip() else "empty"
        )
        for i, text in enumerate(texts)
    }


def _row(k):
    return dict(
        key=k,
        path="PATH_TYPE_FAST_DOMOTICS",
        route="domotics",
        named=True,
        accepted=True,
        requires_veto=True,
        intent="light_off",
        room="escritorio",
        room_only=False,
        object="light",
        targeted=False,
        explicit_room=False,
        percent=None,
        color=None,
        other_slots=False,
        reading=False,
        proposal=True,
        abstain=False,
    )


def _json(row):
    return json.dumps(row, separators=(",", ":"), ensure_ascii=False).encode()


def _stdout(rows):
    lines = [b"FT58I " + _json(r) for r in rows]
    return b"\n".join(
        [
            b"",
            b"running 1 test",
            *lines,
            f"FT58I_END {len(rows)}".encode(),
            b".",
            SUMMARY,
            b"",
            b"",
        ]
    )


@pytest.fixture
def lab(tmp_path, monkeypatch):
    folder = tmp_path.resolve()
    root, wt = folder / "lab", folder / "producer"
    root.mkdir(mode=0o700)
    binary = wt / "target/release/deps" / ("transfer_router-" + "a" * 16)
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"inert synthetic test")
    binary.chmod(0o700)
    state = SimpleNamespace(
        root=root,
        wt=wt,
        binary=binary,
        pin=sha256(binary.read_bytes()).hexdigest(),
        calls=[],
        head="b" * 40,
        dirty="",
        respond=_stdout,
        stderr=b"",
        code=0,
    )

    def git(cwd, *args):
        assert cwd == wt
        return {
            ("rev-parse", "HEAD"): state.head,
            ("rev-parse", "--show-toplevel"): str(wt),
            ("status", "--porcelain", "--untracked-files=all"): state.dirty,
        }[args]

    def child(cmd, **opts):
        assert cmd == [
            str(state.binary),
            "--exact",
            "synthetic_transfer_router",
            "--ignored",
            "--nocapture",
            "--quiet",
            "--test-threads=1",
        ]
        assert opts["cwd"] == wt
        assert opts["env"] == {
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C",
            "CUDA_VISIBLE_DEVICES": "",
        }
        assert opts["umask"] == 0o077 and opts["capture_output"] and opts["timeout"] > 0
        data = opts["input"]
        assert type(data) is bytes and data.endswith(b"\n")
        lines = data[:-1].split(b"\n")
        assert 1 <= len(lines) <= 4096
        packet = [json.loads(line) for line in lines]
        for line, row in zip(lines, packet, strict=True):
            assert _json(row) == line and len(line) + 1 <= 50176
            assert row == dict(
                schema="nexa-synthetic-ft58i-v2",
                key=_sha(row["text"]),
                text=row["text"],
            )
        state.calls.append(packet)
        raw = state.respond([_row(item["key"]) for item in packet])
        return subprocess.CompletedProcess(cmd, state.code, raw, state.stderr)

    def inspect(readings=None):
        if readings is None:
            readings = {"rnnte": (_column(TEXT, CANARY), _column(CANARY, TEXT))}
        return t.inspect(root, state.binary, state.pin, readings)

    monkeypatch.setattr(t.exp, "ROOT", wt)
    monkeypatch.setattr(t, "git", git)
    monkeypatch.setattr(t.subprocess, "run", child)
    monkeypatch.setenv("NEXA_LAB_BANK", CANARY)
    state.inspect = inspect
    return state


def test_exact_utf8_global_union_including_empty_and_excluding_truncated(lab, capsys):
    decomposed = normalize("NFD", TEXT)
    forward, reverse = _column(TEXT, "", "  "), _column(decomposed, "", CANARY)
    clipped = dict(text="synthetic-clipped", status="truncated", tokens=64)
    one = {k: dict(v, tokens=4) for k, v in forward.items()}
    two = {k: dict(v, tokens=5) for k, v in reverse.items()}
    one[_sha("1")] = clipped
    two[_sha("2")] = dict(text=" " + TEXT, status="ok", tokens=3)
    readings = {"q17": (one, two), "rnnte": (forward, reverse)}
    before = deepcopy(readings)
    actual = lab.inspect(readings)
    wanted = sorted(map(_sha, [TEXT, decomposed, "", "  ", CANARY, " " + TEXT]))
    assert list(actual) == wanted and actual == {k: _row(k) for k in wanted}
    assert t.key(TEXT) == _sha(TEXT) != t.key(decomposed)
    assert [[r["key"] for r in block] for block in lab.calls] == [wanted, wanted[::-1]]
    assert readings == before and CANARY not in str(actual) and TEXT not in str(actual)
    assert capsys.readouterr() == ("", "")


def test_real_block_boundary_and_cargo_build_layout(lab):
    path = (
        lab.wt
        / "target/release/build/nexa-brain"
        / ("f" * 16)
        / "out"
        / lab.binary.name
    )
    path.parent.mkdir(parents=True)
    lab.binary = lab.binary.rename(path)
    items = _column(*(str(i) for i in range(4097)))
    answer = lab.inspect({"turbo": (items, dict(reversed(items.items())))})
    assert len(answer) == 4097 and list(map(len, lab.calls)) == [4096, 1, 4096, 1]
    assert [r["key"] for b in lab.calls for r in b] == list(answer) + list(
        reversed(answer)
    )


def test_only_truncations_need_no_child(lab):
    item = {_sha("0"): dict(text="incomplete", status="truncated", tokens=64)}
    assert lab.inspect({"q17": (item, item)}) == {} and not lab.calls


@pytest.mark.parametrize(
    "change",
    "cwd release alias args basename digest executable permissions dirty relative".split(),
)
def test_target_must_be_owned_pinned_executable_in_this_clean_release(lab, change):
    if change == "cwd":
        lab.binary = lab.binary.rename(lab.root / lab.binary.name)
    if change == "release":
        path = lab.wt / "target/debug/deps" / lab.binary.name
        path.parent.mkdir(parents=True)
        lab.binary = lab.binary.rename(path)
    if change == "alias":
        p = lab.binary.rename(lab.root / "linked")
        lab.binary.symlink_to(p)
    if change == "args":
        lab.binary = lab.binary.with_name(lab.binary.name + " --list")
    if change == "basename":
        lab.binary = lab.binary.rename(lab.binary.with_name("voice_lab-" + "a" * 16))
    if change == "digest":
        lab.pin = "c" * 64
    if change == "executable":
        lab.binary.chmod(0o600)
    if change == "permissions":
        lab.binary.chmod(0o722)
    if change == "dirty":
        lab.dirty = "?? extra"
    if change == "relative":
        lab.binary = Path("target/release/deps") / lab.binary.name
    with pytest.raises(Invalid):
        lab.inspect()
    assert not lab.calls


@pytest.mark.parametrize(
    "change",
    (
        "stdout end count extra missing swap repeat marker stderr failed timeout "
        "drift replaced checkout summary duplicate_field missing_field"
    ).split(),
)
def test_no_diagnostic_or_inconsistent_replay_can_be_scored(lab, change, capsys):
    def alter(rows):
        if change == "count":
            return _stdout(rows).replace(b"FT58I_END 2", b"FT58I_END 1")
        if change == "end":
            return _stdout(rows).replace(b"FT58I_END 2\n", b"")
        if change == "marker":
            return _stdout(rows).replace(b"FT58I ", b"FT58I_EXTRA ")
        if change == "stdout":
            return _stdout(rows) + CANARY.encode()
        if change == "summary":
            return _stdout(rows).replace(b"1 passed", b"0 passed")
        if change == "duplicate_field":
            return _stdout(rows).replace(b'{"key"', b'{"named":true,"key"')
        if change == "stderr":
            lab.stderr = CANARY.encode()
        if change == "failed":
            lab.code = 1
        if change == "timeout":
            raise subprocess.TimeoutExpired(CANARY, 10)
        if change == "extra":
            rows.append(rows[-1])
        if change == "missing":
            rows.pop()
        if change == "missing_field":
            rows[0].pop("other_slots")
        if change == "swap":
            rows.reverse()
        if change == "repeat":
            rows[-1] = rows[0]
        if change == "drift" and len(lab.calls) == 2:
            rows[0]["named"] = False
        if change == "replaced":
            prior = lab.binary.rename(lab.root / "moved")
            lab.binary.write_bytes(prior.read_bytes())
            lab.binary.chmod(0o700)
        if change == "checkout":
            lab.head = "d" * 40
        return _stdout(rows)

    lab.respond = alter
    with pytest.raises(Invalid) as exc:
        lab.inspect()
    assert CANARY not in str(exc.value) and capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "field,value",
    [
        ("key", "d" * 64),
        ("intent", CANARY),
        ("room", CANARY),
        ("object", CANARY),
        ("route", CANARY),
        ("path", CANARY),
        ("color", CANARY),
        ("text", CANARY),
        ("percent", True),
        ("percent", 40.0),
        ("percent", -1),
        ("percent", 101),
        ("requires_veto", False),
        ("reading", True),
        ("room_only", True),
        ("explicit_room", True),
        ("accepted", False),
        ("intent", "time"),
        ("intent", "blocked"),
        ("intent", "yellow"),
        ("intent", "brightness"),
        ("object", "scene"),
        ("abstain", True),
        ("proposal", False),
        *[(flag, 1) for flag in t._FLAGS],
    ],
)
def test_every_field_is_typed_and_bounded_before_either_pass_returns(lab, field, value):
    lab.respond = lambda rows: _stdout([rows[0], rows[1] | {field: value}])
    with pytest.raises(Invalid) as exc:
        lab.inspect()
    assert CANARY not in str(exc.value)


@pytest.mark.parametrize("bad", [None, 1, "\0", "ñ" * 2049, "\udfff"])
def test_validate_even_a_late_input_before_running_any_child(lab, bad):
    reverse = _column(TEXT)
    reverse[_sha("0")]["text"] = bad
    with pytest.raises(Invalid):
        lab.inspect({"rnnte": (_column(TEXT), reverse)})
    assert not lab.calls


def test_queries_forecasts_clarifications_and_compounds_keep_their_own_flags(lab):
    def alter(rows):
        for item in rows:
            item.update(proposal=False, abstain=True, object=None, room=None)
        rows[0].update(route="time", path="PATH_TYPE_FAST_TIME", intent="other")
        rows[1].update(
            route="weather",
            path="PATH_TYPE_FAST_WEATHER",
            intent="temperature",
            reading=True,
            abstain=False,
        )
        rows[2].update(
            route="slow_llm",
            path="PATH_TYPE_SLOW_LLM",
            requires_veto=False,
            intent="light_state",
            object="light",
            room="hall",
            reading=True,
            abstain=False,
        )
        rows[3].update(route="home_clarification", intent="ask_scene", object="scene")
        rows[4].update(
            route="compound",
            path="PATH_TYPE_COMPOUND",
            intent="compound",
            proposal=True,
            abstain=False,
        )
        rows[5].update(
            route="rejected",
            path="PATH_TYPE_REJECTED",
            intent="blocked",
            requires_veto=False,
        )
        rows[6].update(
            intent="light_setting",
            object="light",
            color="yellow",
            percent=80,
            proposal=True,
            abstain=False,
        )
        return rows

    # The same projections stay bound to their digests on replay.
    lab.respond = lambda rows: _stdout(
        alter(rows) if len(lab.calls) == 1 else alter(rows[::-1])[::-1]
    )
    column = _column(*(str(i) for i in range(7)))
    rows = list(lab.inspect({"rnnte": (column, column)}).values())
    assert [i for i, r in enumerate(rows) if r["reading"]] == [1, 2]
    assert [i for i, r in enumerate(rows) if r["proposal"]] == [4, 6]
    assert rows[5]["accepted"] and rows[5]["abstain"]
    assert rows[6]["percent"] == 80 and rows[6]["color"] == "yellow"


def test_only_complete_v2_light_qualifiers_can_carry_explicit_room(lab):
    def scoped(rows):
        return _stdout([r | dict(targeted=True, explicit_room=True) for r in rows])

    lab.respond = scoped
    assert all(r["explicit_room"] for r in lab.inspect().values())
    # An alias outside the four known rooms still has a canonical room in NLU.
    key = _sha(TEXT)
    scoped_row = _row(key) | dict(targeted=True, explicit_room=True)
    other = scoped_row | dict(room="other")
    assert t._receipt(_json(other), key) == other
    for edit in (
        dict(room=None),
        dict(targeted=False),
        dict(intent="room_off", room_only=True),
        dict(intent="ask_climate", object="climate"),
        dict(intent="other", object="fan"),
        dict(explicit_room=1),
    ):
        with pytest.raises(Invalid):
            t._receipt(_json(scoped_row | edit), key)

    def old(rows):
        rows[-1].pop("explicit_room")
        return _stdout(rows)

    lab.respond = old
    with pytest.raises(Invalid):
        lab.inspect()
