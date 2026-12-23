"""HX867. In-memory plans and native-shaped events without any model or files."""

from hashlib import sha256
import json
import struct

import pytest

from experiment import Invalid
import temporal_endpoint_receipts as lab

# Fixed BA14 identities from inference_cache.rs, independent of GP1's old cache.
BANKS = {
    "tune": (
        348,
        "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da",
        "958d42f787414da4ffbe967e5040d96792f855f4635ec885022795e2f7901829",
    ),
    "guard": (
        576,
        "c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07",
        "7556360a12ba85cf1fa732f35f5ed54e80a8f204dfd53dab3417edb0ee966b53",
    ),
    "holdout": (
        280,
        "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140",
        "0ef7747630107e31d4acb2d13abe657a69176f3cdd6e71cb83c1343e830b839d",
    ),
}
# Planned end, observed close and decision. Include one-frame and u32 byte-order
# sentinels, the last two possible pulse locations and two ineligible windows.
WINDOWS = (
    (1, None, False),
    (1, 1, True),
    (40, 38, True),
    (40, 39, True),
    (40, 40, True),
    (40, 38, False),
    (40, 40, False),
    (1024, 1022, True),
)
EXPECTED = {
    "silent": ((0, 0, 0, 0, 0, 0, 0, 0), 0),
    "geometry": ((0, 0, 39, 40, 0, 39, 0, 1023), 3),
    "instant": ((0, 1, 38, 39, 40, 0, 0, 1022), 0),
    "budget": ((0, 0, 39, 40, 0, 0, 0, 1023), 2),
    "delayed": ((0, 0, 40, 0, 0, 0, 0, 1024), 3),
}


def _sha(raw):
    return sha256(raw).hexdigest()


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture(scope="module")
def tapes():
    result = {}
    for split, (n, _, _) in BANKS.items():
        rows, lines = [], []
        for i in range(n):
            voice, slot = divmod(i, {"tune": 116, "guard": 192, "holdout": 140}[split])
            index, profile = divmod(slot, 2 if split == "tune" else 4)
            key = f"{split}-{voice}-{index:03}-{profile}"
            wav = _sha(key.encode())
            frames, tick, eligible = WINDOWS[i] if i < len(WINDOWS) else WINDOWS[0]
            rows.append([key, wav, frames, tick, eligible])
            event = dict(
                id=key,
                sha256=wav,
                frames=frames,
                trace=[[0, 0, 0]] * frames,
                threshold=0.4000000059604645,
                detected=0,
                selected=0,
                dropped=0,
                guard=0,
                no_speech=0,
                incomplete=0,
                peak=0,
                secondary=0,
                max_wake_ms=0,
                clips=[],
            )
            lines.append(_json(event) + b"\n")
        plan = (
            _json(dict(schema="nexa-synthetic-hx856-v1", split=split, rows=rows))
            + b"\n"
        )
        result[split] = plan, lines, rows
    return result


def _example(tapes, split="tune", arm="budget", count=0, reverse=False):
    n, manifest, cache = BANKS[split]
    plan, lines, rows = tapes[split]
    raw = b"".join(lines[::-1] if reverse else lines)
    ticks, truncated = EXPECTED[arm]
    direct = ticks + (0,) * (n - len(ticks))
    run = direct[::-1] if reverse else direct
    total = sum(row[2] for row in rows)
    receipt = dict(
        schema="nexa-synthetic-hx856-run-v2",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        source_sha256="10202ed4300f6635f9275d8adcb4c8f058527b414b0c51eeaa276c108ab35f4b",
        split=split,
        arm=arm,
        inverse=reverse,
        guard_rejections=count,
        cases=n,
        frames=total,
        observed_frames=total,
        pulses=n - direct.count(0),
        truncated=truncated,
        ticks_sha256=_sha(struct.pack(f"<{n}I", *run)),
        manifest_sha256=manifest,
        cache_sha256=cache,
        capture_sha256=_sha(raw),
        plan_sha256=_sha(plan),
    )
    return dict(
        raw=raw,
        receipt=_json(receipt),
        plan=plan,
        split=split,
        arm=arm,
        count=count,
        reverse=reverse,
    )


@pytest.fixture
def example(tapes, monkeypatch):
    args = _example(tapes)
    monkeypatch.setitem(lab._PLANS, "tune", _sha(args["plan"]))
    return args


@pytest.mark.parametrize("split", BANKS)
@pytest.mark.parametrize("arm", EXPECTED)
@pytest.mark.parametrize("count", [0, 3, 9])
@pytest.mark.parametrize("reverse", [False, True])
def test_every_replay_returns_direct_clocks(
    monkeypatch, tapes, split, arm, count, reverse
):
    args = _example(tapes, split, arm, count, reverse)
    monkeypatch.setitem(lab._PLANS, split, _sha(args["plan"]))
    result = lab.verify(**args)
    rows = tapes[split][2]
    assert list(result) == [r[0] for r in rows]
    ticks = EXPECTED[arm][0]
    assert list(result.values()) == [t or None for t in ticks] + [None] * (
        len(rows) - len(ticks)
    )
    assert all(t is None or type(t) is int for t in result.values())


def test_unregistered_plan_cannot_self_certify(tapes):
    assert lab._PLANS == {
        "tune": "7b619849579a106e1f4562df8c2b99b495ad15c905ca368b859bff4b3bcebf2e",
        "guard": "dd7b564dd596e01d4ec290e3e4493dd56f697a8ae556f1ddf402088ecc9f8f3c",
        "holdout": "40c02552ad76f382049c3dd84b82e8f0896aad28490df86f73fd1b41f7fe6d64",
    }
    for split in BANKS:
        with pytest.raises(Invalid, match="^hx867_pin$"):
            lab.verify(**_example(tapes, split))


@pytest.mark.parametrize(
    "change",
    [
        dict(raw=bytearray()),
        dict(plan=""),
        dict(receipt=None),
        dict(count=0.0),
        dict(count=False),
        dict(count=4),
        dict(count="3"),
        dict(reverse=0),
        dict(reverse="inverse"),
        dict(arm="fast"),
        dict(arm=[]),
        dict(split="blind"),
    ],
)
def test_reject_non_native_options(example, change):
    with pytest.raises(Invalid, match="^hx867_input$"):
        lab.verify(**(example | change))


def test_each_receipt_field_is_required_and_bound(example):
    expected = json.loads(example["receipt"])
    for key, value in expected.items():
        wrong = (
            not value
            if type(value) is bool
            else value + 1
            if type(value) is int
            else "f" * 64
        )
        for doc in (
            expected | {key: wrong},
            {k: v for k, v in expected.items() if k != key},
        ):
            with pytest.raises(Invalid, match="^hx867_receipt$"):
                lab.verify(**(example | dict(receipt=_json(doc))))


def test_no_aliases_legacy_summary_or_noncanonical_receipt(example):
    r = example["receipt"]
    doc = json.loads(r)
    for bad in (
        r + b"\n",
        b'{"arm":"budget",' + r[1:],
        b" " + r,
        _json(doc | dict(extra=False)),
        _json(doc | dict(synthetic_only=1)),
        _json(doc | dict(guard_rejections=False)),
        _json(doc | dict(truncated=2.0)),
        _json(doc | dict(schema="nexa-synthetic-hx856-run-v1")),
    ):
        with pytest.raises(Invalid, match="^hx867_receipt$"):
            lab.verify(**(example | dict(receipt=bad)))


def test_clock_digest_binds_all_abstentions_and_traversal(tapes, example):
    args = _example(tapes, reverse=True)
    ticks = EXPECTED["budget"][0]
    full = (ticks + (0,) * (348 - len(ticks)))[::-1]
    for pin in (
        json.loads(example["receipt"])["ticks_sha256"],
        _sha(struct.pack(">348I", *full)),
        _sha(b"".join(struct.pack("<I", t) for t in full if t)),
    ):
        doc = json.loads(args["receipt"]) | dict(ticks_sha256=pin)
        with pytest.raises(Invalid, match="^hx867_receipt$"):
            lab.verify(**(args | dict(receipt=_json(doc))))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda p: p.update(schema="other"), "hx867_plan"),
        (lambda p: p.update(split="guard"), "hx867_plan"),
        (lambda p: p.update(text="marker"), "hx867_plan"),
        (lambda p: p["rows"].pop(), "hx867_plan"),
        (lambda p: p["rows"].reverse(), "hx867_row"),
        (lambda p: p["rows"][0].append(False), "hx867_row"),
    ],
)
def test_malformed_plan_even_if_repinned(example, monkeypatch, change, reason):
    doc = json.loads(example["plan"])
    change(doc)
    _reject_repinned(example, monkeypatch, _json(doc) + b"\n", reason)


@pytest.mark.parametrize(
    ("row", "field", "value"),
    [
        (0, 0, "tune-0-000-1"),
        (0, 1, _sha(b"tune-0-000-1")),
        (0, 1, "A" * 64),
        (0, 2, True),
        (0, 2, 0),
        (0, 2, 1025),
        (0, 3, 2),
        (1, 3, True),
        (1, 3, 0),
        (1, 3, 1.0),
        (0, 4, True),
        (1, 4, 1),
    ],
)
def test_bad_row_even_if_repinned(example, monkeypatch, row, field, value):
    doc = json.loads(example["plan"])
    doc["rows"][row][field] = value
    _reject_repinned(example, monkeypatch, _json(doc) + b"\n", "hx867_row")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda x: x.rstrip(b"\n"), "hx867_plan"),
        (lambda x: x + b"\n", "hx867_plan"),
        (lambda x: b'{"rows":[],' + x[1:], "duplicate_key"),
        (lambda x: b"\xff", "hx867_json"),
        (lambda x: b"x" * (256 * 1024 + 1), "hx867_pin"),
    ],
)
def test_plan_bytes(example, monkeypatch, change, reason):
    _reject_repinned(example, monkeypatch, change(example["plan"]), reason)


def _reject_repinned(example, monkeypatch, plan, reason):
    assert plan != example["plan"]
    monkeypatch.setitem(lab._PLANS, "tune", _sha(plan))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.verify(**(example | dict(plan=plan)))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda x: x[:-1], "hx867_lines"),
        (lambda x: x + b"\n", "hx867_lines"),
        (lambda x: x.split(b"\n", 1)[1], "hx867_lines"),
        (lambda x: b"[]\n" + x.split(b"\n", 1)[1], "invalid_json"),
        (lambda x: x.replace(b"\n", b"\r\n", 1), "hx867_lines"),
        (lambda x: b"".join(reversed(x.splitlines(True))), "hx867_event"),
        (lambda x: x.replace(b"tune-0-000-0", b"tune-0-000-1", 1), "hx867_event"),
        (
            lambda x: x.replace(_sha(b"tune-0-000-0").encode(), b"f" * 64, 1),
            "hx867_event",
        ),
        (lambda x: x.replace(b'"frames":1', b'"frames":true', 1), "hx867_event"),
        (lambda x: x.replace(b'"trace":[[0,0,0]]', b'"trace":[]', 1), "hx867_event"),
        (lambda x: b'{"extra":0,' + x[1:], "hx867_event"),
        (lambda x: b'{"id":"marker",' + x[1:], "duplicate_key"),
        (lambda x: x.replace(b'"peak":0', b'"peak":1e999', 1), "nonfinite"),
        (lambda x: x[:-2] + b"\xff\n", "hx867_json"),
    ],
)
def test_capture_checked_even_if_its_digest_is_updated(example, change, reason):
    raw = change(example["raw"])
    assert raw != example["raw"]
    doc = json.loads(example["receipt"]) | dict(capture_sha256=_sha(raw))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.verify(**(example | dict(raw=raw, receipt=_json(doc))))
