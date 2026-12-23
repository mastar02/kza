"""HP1038. Bind the synthetic source before interpreting any ASR output."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import paired_verifier_bank as bank
import paired_verifier_source as src
from fresh_bank import to_wave
import signal_views


def _read(text):
    return dict(text=text, avg_logprob=-0.25, compression_ratio=1.0, no_speech_prob=0.0)


def _row(i):
    pcm = np.zeros(3 * 1280, dtype="<i2")
    pcm[1301] = 800 + i
    raw = to_wave(pcm.tobytes())
    clip = pcm[1280:2560].astype("<f4") / np.float32(32768)
    views = {"native": clip}
    for mode in ("peak", "hp100"):
        views["review_" + mode] = signal_views.transform(clip, mode)[0]
    passes = {
        order: {view: _read(f"{i}-{order}-{view}") for view in views}
        for order in ("forward", "reverse")
    }
    entry = dict(
        begin=1280,
        end=2560,
        key=sha(clip),
        kind=5,
        complete=True,
        leading_cut=False,
        ambiguous=False,
    )
    case = dict(
        id=f"guard-0-{i:03d}-0",
        sha256=sha(raw),
        split="guard",
        samples=pcm.size,
        request=i < 35,
        text="synthetic",
        onset=1280,
        end=2560,
    )
    tail = "quiet" if i < 12 else "unknown"
    baseline = dict(
        bits=dict(coverage=True, desk=True, ambiguous=False, exact=True, asr_ok=True),
        labels=dict(tail=tail),
        decisions=[],
    )
    item = dict(
        kind=5,
        samples=1280,
        shadow="synthetic",
        reads=[_read(case["text"])],
        command_tail=tail,
        score=0.75,
        solo=True,
        ambiguous=False,
        leading_speech_cut=False,
        rms=0.125,
        age_ms=10,
        bound_age_ms=10,
        trace=dict(
            tail=tail,
            prior_publications=0,
            live_reread="none",
            post_turn_reads=0,
            reread_differs=None,
            clock_estimated=True,
            missing_capture=False,
            missing_bound=False,
            without_turn=True,
            unrepresentable=[],
        ),
    )
    return (
        raw,
        views,
        dict(
            position=i,
            case=case,
            item=item,
            entry=entry,
            baseline=baseline,
            primary=passes,
            fingerprints={v: sha(x) for v, x in views.items()},
        ),
    )


@pytest.fixture
def data(tmp_path):
    (tmp_path / "guard").mkdir()
    rows = []
    for n in (3, 7, 8, 22):
        raw, _, row = _row(n)
        (tmp_path / "guard" / (row["case"]["id"] + ".wav")).write_bytes(raw)
        rows.append(row)
    return rows


def _export(row, views):
    key = row["case"]["id"]
    passes = {k: {key: v} for k, v in row["primary"].items()}
    return src._row(
        row["position"],
        row["case"],
        row["entry"],
        row["baseline"],
        row["item"],
        views,
        passes,
    )


def test_frozen_source_binds_both_arms_and_orders():
    _, views, row = _row(3)
    assert len(set(row["fingerprints"].values())) == 3
    assert (
        len({r["text"] for order in row["primary"].values() for r in order.values()})
        == 6
    )
    expected = encode(row)
    assert encode(_export(row, views)) == expected
    assert encode(row) == expected


@pytest.mark.parametrize(
    ("section", "changes"),
    [
        ("item", dict(shadow=" ")),
        ("item", dict(command_tail="continued")),
        ("item", dict(kind=1)),
        ("entry", dict(kind=1)),
        ("item", dict(kind=5.0)),
        ("entry", dict(kind=5.0)),
        ("item", dict(reads=[_read(""), _read("")])),
        ("item", dict(samples=1280.0)),
        ("entry", dict(begin=640, end=1920)),
        ("entry", dict(begin=-1280, end=0)),
        ("case", dict(samples=1280)),
    ],
)
def test_freeze_rejects_wrong_clip(section, changes):
    _, views, row = _row(3)
    row[section].update(changes)
    with pytest.raises(Invalid, match="^hp1037_clip$"):
        _export(row, views)


def test_freeze_rejects_wrong_native():
    _, views, row = _row(3)
    views["native"] = views["review_peak"]
    with pytest.raises(Invalid, match="^hp1037_native$"):
        _export(row, views)


def test_rotation_is_delivery_order_and_global_position(data, tmp_path):
    forward = bank._jobs(tmp_path, data, False)
    reverse = bank._jobs(tmp_path, data, True)
    assert [key for key, _ in forward] == [
        f"guard-hp{i:04d}-{x}"
        for i, arms in ((3, "012"), (7, "120"), (8, "201"), (22, "012"))
        for x in arms
    ]
    assert [k for k, _ in reverse] == [k for k, _ in reversed(forward)]
    for (key, a), (other, b) in zip(forward, reversed(reverse), strict=True):
        assert other == key and a.tobytes() == b.tobytes()
        assert a.shape == (1280,) and a.dtype == np.float32 and not a.flags.writeable
        row = next(r for r in data if r["position"] == int(key[8:12]))
        assert sha(a) == row["fingerprints"][src.VIEWS[int(key[-1])]]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("wav", "ep_wav"),
        ("link", "hp1038_wav"),
        ("hash", "ep_wav"),
        ("begin", "hp1038_window"),
        ("stop", "hp1038_window"),
        ("half", "hp1038_window"),
        ("shift", "hp1038_window"),
        ("float", "hp1038_window"),
        ("size", "hp1038_window"),
        ("native", "hp1038_pcm"),
        ("review_peak", "hp1038_pcm"),
        ("review_hp100", "hp1038_pcm"),
        ("key", "hp1038_pcm"),
        ("split", "hp1038_id"),
        ("id", "hp1038_id"),
        ("dupe", "hp1038_sequence"),
        ("position", "hp1038_sequence"),
        ("order", "hp1038_sequence"),
    ],
)
def test_substitution_or_damage_cannot_start_a_job(change, error, data, tmp_path):
    row = data[1]
    path = tmp_path / "guard" / (row["case"]["id"] + ".wav")
    if change == "wav":
        path.write_bytes(path.read_bytes()[:-1] + b"x")
    elif change == "link":
        old = path.rename(path.with_suffix(".tmp"))
        path.symlink_to(old)
    elif change == "hash":
        row["case"]["sha256"] = "0" * 64
    elif change == "begin":
        row["entry"]["begin"] = 0
    elif change == "stop":
        row["entry"]["end"] = 3840
    elif change == "half":
        row["entry"]["end"] = 1920
        row["item"]["samples"] = 640
    elif change == "shift":
        row["entry"].update(begin=640, end=1920)
    elif change == "float":
        row["entry"]["end"] = 2560.0
    elif change == "size":
        row["case"]["samples"] = 3840.0
    elif change in src.VIEWS:
        row["fingerprints"][change] = "1" * 64
    elif change == "key":
        row["entry"]["key"] = "0" * 64
    elif change == "split":
        row["case"]["split"] = "tune"
    elif change == "id":
        row["case"]["id"] = "../escape"
    elif change == "dupe":
        data[2] = dict(row, position=8)
    elif change == "position":
        row["position"] = data[0]["position"]
    else:
        assert change == "order"
        data.reverse()
    with pytest.raises(Invalid, match=f"^{error}$"):
        bank._jobs(tmp_path, data, False)


@pytest.mark.parametrize("position", [True, 1.0, -1, 1204])
def test_position_requires_an_integer_in_the_global_grid(position, data, tmp_path):
    data[0]["position"] = position
    with pytest.raises(Invalid, match="^hp1038_sequence$"):
        bank._jobs(tmp_path, data[:1], False)


def test_position_boundaries_and_order_type(data, tmp_path):
    data[0]["position"] = 0
    data[-1]["position"] = 1203
    jobs = bank._jobs(tmp_path, data, False)
    assert (jobs[0][0], jobs[-1][0]) == ("guard-hp0000-0", "guard-hp1203-2")
    with pytest.raises(Invalid, match="^hp1038_order$"):
        bank._jobs(tmp_path, data, 1)


@pytest.fixture(scope="module")
def inventory():
    return [_row(i) for i in range(65)]


def _document(inventory):
    return dict(
        schema="nexa-synthetic-paired-verifier-v1",
        source=src.SOURCE,
        protocol=src.PROTOCOL,
        readings=src.READINGS,
        effects=src.EFFECTS,
        passes=src.PASSES,
        inventory=list(src.INVENTORY),
        rows=[
            dict(row, position=1 + i * 13) for i, (_, _, row) in enumerate(inventory)
        ],
    )


def _seal(monkeypatch, raw):
    monkeypatch.setattr(bank, "PIN", sha(raw))
    return raw


def test_derived_inventory_checks_the_pin_before_parsing(inventory, monkeypatch):
    doc = _document(inventory)
    raw = _seal(monkeypatch, encode(doc))
    assert bank._decode(raw) == doc["rows"]
    with pytest.raises(Invalid, match="^hp1038_seal$"):
        bank._decode(bytearray(raw))
    swapped = {**doc, "rows": doc["rows"][::-1]}
    with pytest.raises(Invalid, match="^hp1038_seal$"):
        bank._decode(encode(swapped))


@pytest.mark.parametrize(
    ("raw", "error"),
    [
        (b"{", "hp1038_decode"),
        (b'{"a":1,"a":2}', "hp1038_decode"),
        (b"[]\n", "hp1038_decode"),
        (b"{}\n\n", "hp1038_format"),
    ],
)
def test_derived_inventory_requires_canonical_json(raw, error, monkeypatch):
    with pytest.raises(Invalid, match=f"^{error}$"):
        bank._decode(_seal(monkeypatch, raw))


@pytest.mark.parametrize(
    "changed",
    [
        "schema",
        "source",
        "inventory",
        "protocol",
        "readings",
        "effects",
        "passes",
        "extra",
        "missing",
        "short",
        "long",
    ],
)
def test_derived_inventory_rejects_partial_or_substituted_data(
    changed, inventory, monkeypatch
):
    doc = _document(inventory)
    if changed == "inventory":
        doc["inventory"].reverse()
    elif changed == "missing":
        del doc["protocol"]
    elif changed == "short":
        doc["rows"].pop()
    elif changed == "long":
        doc["rows"].append(doc["rows"][-1])
    else:
        doc[changed] = "0" * (40 if changed == "source" else 64)
    with pytest.raises(Invalid, match="^hp1038_origin$"):
        bank._decode(_seal(monkeypatch, encode(doc)))


@pytest.mark.parametrize("reshape", [True, False])
def test_reinterpreting_the_same_pcm_bytes_is_invalid(
    data, tmp_path, monkeypatch, reshape
):
    transform = signal_views.transform

    def substitute(*args):
        x, gain = transform(*args)
        return (x.reshape(1, -1) if reshape else x.view("<i4")), gain

    monkeypatch.setattr(signal_views, "transform", substitute)
    with pytest.raises(Invalid, match="^hp1038_pcm$"):
        bank._views(tmp_path, data[0])


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("direction", "hp1038_direction"),
        ("plan", "hp1038_plan"),
        ("root", "ac7_private"),
        ("shadow", "hp1038_item"),
        ("continued", "hp1038_item"),
        ("trace", "ft64w_original"),
        ("nonempty", "ft64w_original"),
        ("kind", "ft64w_delivery"),
        ("orders", "hp1038_item"),
        ("order_list", "hp1038_item"),
        ("views", "hp1038_grid"),
        ("view_list", "hp1038_grid"),
        ("read", "ft64w_read"),
        ("request", "hp1038_census"),
        ("numeric", "hp1038_census"),
        ("tail", "hp1038_census"),
    ],
)
def test_prepare_checks_semantics_before_opening_waves(
    inventory, monkeypatch, tmp_path, change, error
):
    doc = _document(inventory)
    row = doc["rows"][0] = deepcopy(doc["rows"][0])
    item = row["item"]
    primary = row["primary"]
    if change == "plan":
        monkeypatch.setattr(src, "PROTOCOL", "0" * 64)
    elif change == "root":
        tmp_path.chmod(0o750)
    elif change == "shadow":
        item["shadow"] = "  "
    elif change in ("continued", "tail"):
        tail = "continued" if change == "continued" else "unknown"
        item["command_tail"] = item["trace"]["tail"] = row["baseline"]["labels"][
            "tail"
        ] = tail
    elif change == "trace":
        item["trace"]["unrepresentable"] = 0
    elif change == "nonempty":
        item["trace"]["unrepresentable"] = ["clock"]
    elif change == "kind":
        row["entry"]["kind"] = 1
    elif change == "orders":
        del primary["reverse"]
    elif change == "order_list":
        row["primary"] = list(primary)
    elif change == "views":
        del primary["reverse"]["review_peak"]
    elif change == "view_list":
        primary["forward"] = list(primary["forward"])
    elif change == "read":
        del primary["reverse"]["review_hp100"]["text"]
    elif change in ("request", "numeric"):
        row["case"]["request"] = False if change == "request" else 1
    else:
        assert change == "direction"
    raw = _seal(monkeypatch, encode(doc))
    with pytest.raises(Invalid, match=f"^{error}$"):
        bank.prepare(
            tmp_path.resolve(), raw, "other" if change == "direction" else "forward"
        )


@pytest.fixture
def origin(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    binary = root / "test-runner"
    binary.write_bytes(b"fixture")
    monkeypatch.setattr(src, "BINARY", sha(b"fixture"))

    def git(path, *args):
        assert path == src.exp.ROOT
        if args == ("rev-parse", "HEAD"):
            return src.SOURCE
        assert args == ("status", "--porcelain", "--untracked-files=all")
        return ""

    monkeypatch.setattr(src.journey_inputs, "git", git)
    return root, binary


@pytest.mark.parametrize(
    "module",
    [
        src.exp,
        src.codec,
        src.journey_inputs,
        src.signals,
        src.historical,
        src.historical.stage,
        src.historical.echo,
        src.historical.signals,
        src.historical.signals.words,
    ],
    ids=lambda mod: mod.__name__,
)
def test_only_historical_dependencies_can_freeze(origin, module, monkeypatch):
    src._check(*origin)
    monkeypatch.setattr(module, "__file__", __file__)
    with pytest.raises(Invalid, match="^hp1037_module$"):
        src._check(*origin)


@pytest.fixture
def historical(inventory, monkeypatch):
    # FT64 authenticates the full grid upstream. Keep 892 absences and 247
    # primaries interleaved with the 65 secondary deliveries in this double.
    rows = _document(inventory)["rows"]
    sparse = {
        row["position"]: (row, views)
        for row, (_, views, _) in zip(rows, inventory, strict=True)
    }
    cases, ledger, baseline, items, views = {}, {}, {}, {}, {}
    primaries = 247
    for pos in range(1204):
        if pos in sparse:
            row, signals = sparse[pos]
            key = row["case"]["id"]
            cases[key], ledger[key], baseline[key], items[key] = (
                row["case"],
                row["entry"],
                row["baseline"],
                row["item"],
            )
            views[key] = signals
        else:
            key = f"unused-{pos}"
            cases[key] = {"id": key}
            ledger[key] = baseline[key] = items[key] = None
            if primaries:
                primaries -= 1
                items[key] = dict(kind=1, trace=dict(unrepresentable=[]))
                views[key] = {}
    assert len(views) == 312
    passes = {
        order: {r["case"]["id"]: r["primary"][order] for r in rows}
        for order in src.ORDERS
    }
    shared = (cases, ledger, baseline, items)
    monkeypatch.setattr(src, "INVENTORY", list(src.signals._seals(*shared)))
    monkeypatch.setattr(src, "PASSES", sha(encode(passes)))
    monkeypatch.setattr(
        src.historical.signals.words, "_validate", lambda *args: list(views)
    )
    return (*shared, passes), (*shared, views)


def test_freeze_and_reopen_the_exact_inventory_in_both_orders(
    historical, origin, inventory, monkeypatch
):
    root, binary = origin
    grid, source = historical

    def verify(path, runner, pin, readings, *, verify):
        assert (path, runner, pin, readings, verify) == (
            root,
            binary,
            src.BINARY,
            src.READINGS,
            src.EFFECTS,
        )
        return verify

    monkeypatch.setattr(src.historical, "run", verify)
    monkeypatch.setattr(src.historical.signals, "load", lambda path, pin: grid)
    monkeypatch.setattr(src.signals, "load", lambda path: source)
    expected = _document(inventory)
    wire = encode(expected)
    assert src.freeze(root, binary) == wire
    _seal(monkeypatch, wire)
    (root / "guard").mkdir()
    for wav, _, row in inventory:
        (root / "guard" / (row["case"]["id"] + ".wav")).write_bytes(wav)
    forward = [
        (
            f"guard-hp{row['position']:04d}-{(i+j)%3}",
            row["fingerprints"][src.VIEWS[(i + j) % 3]],
        )
        for i, row in enumerate(expected["rows"])
        for j in range(3)
    ]
    for order, sequence in [("forward", forward), ("reverse", forward[::-1])]:
        rows, jobs = bank.prepare(root, wire, order)
        assert encode(rows) == encode(expected["rows"])
        assert len(jobs) == 195
        assert [(name, sha(values)) for name, values in jobs] == sequence

    # A broken planner must not silently drop even one slot at the boundary.
    monkeypatch.setattr(bank, "_jobs", lambda *_: jobs[:-1])
    with pytest.raises(Invalid, match="^hp1038_count$"):
        bank.prepare(root, wire, "reverse")


def test_freeze_requires_verified_effects_and_rechecks_origin(
    historical, origin, monkeypatch
):
    grid, source = historical
    root, binary = origin

    def drift(path):
        binary.write_bytes(b"drift")
        return source

    monkeypatch.setattr(src.historical.signals, "load", lambda *_: grid)
    monkeypatch.setattr(src.signals, "load", drift)
    monkeypatch.setattr(src.historical, "run", lambda *a, **kw: "0" * 64)
    with pytest.raises(Invalid, match="^hp1037_historical$"):
        src.freeze(root, binary)
    monkeypatch.setattr(src.historical, "run", lambda *a, **kw: src.EFFECTS)
    with pytest.raises(Invalid, match="^hp1037_origin$"):
        src.freeze(root, binary)
    assert binary.read_bytes() == b"drift"


def test_freeze_checks_inputs_order_and_census(historical, monkeypatch):
    grid, source = historical
    with pytest.raises(Invalid, match="^hp1037_inputs$"):
        src._freeze((*grid[:4], {}), source)
    with pytest.raises(Invalid, match="^hp1037_coverage$"):
        src._freeze(grid, (*source[:4], dict(reversed(source[4].items()))))
    cases = grid[0]
    key = next(k for k in cases if cases[k].get("request"))
    cases[key] = dict(cases[key], request=False)
    monkeypatch.setattr(src, "INVENTORY", list(src.signals._seals(*grid[:4])))
    with pytest.raises(Invalid, match="^hp1037_census$"):
        src._freeze(grid, source)
