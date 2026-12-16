"""No installed model is needed to reject foreign EA1 metadata."""

import pytest

import boundary_trace_run as r
from experiment import Invalid
from hybrid_run import sha


@pytest.fixture
def recipe():
    return dict(
        mode="read",
        schema=r.lp.binder.CACHE,
        parakeet="live",
        requested={"probe": None},
        stored={"probe": r.PROBE},
        cache_sha256="1" * 64,
        capture_sha256="2" * 64,
        cases=2,
        frames=18,
        policy=dict(
            probe_delay_ms=0,
            probe_min=None,
            settle_ms=0,
            threshold=r.lp.binder.THRESHOLD,
        ),
    )


@pytest.mark.parametrize(
    "key",
    [
        "mode",
        "schema",
        "parakeet",
        "requested",
        "stored",
        "cache_sha256",
        "capture_sha256",
        "cases",
        "frames",
        "policy",
    ],
)
def test_recipe_rejects_unbound_inputs(recipe, key):
    def check(obj):
        r.binding(
            obj,
            recipe["requested"],
            recipe["stored"],
            "1" * 64,
            "2" * 64,
            [{"frames": 10}, {"frames": 8}],
            False,
        )

    check(recipe)
    with pytest.raises(Invalid, match="ea1_recipe"):
        check(recipe | {key: "changed"})


def test_other_settle_or_probe_never_match_recipe(recipe):
    def check(policy):
        r.binding(
            recipe | dict(policy=policy),
            recipe["requested"],
            recipe["stored"],
            "1" * 64,
            "2" * 64,
            [{"frames": 10}, {"frames": 8}],
            False,
        )

    for change in [
        dict(probe_min=0.9),
        dict(settle_ms=800),
        dict(probe_delay_ms=False),
    ]:
        with pytest.raises(Invalid):
            check(recipe["policy"] | change)


def test_fixed_producers_and_recheck(tmp_path, monkeypatch):
    args = []
    monkeypatch.setattr(r, "INPUT", sha(b"inputs"))
    for k in "ab":
        label = f"rc38ea1{k}c2"
        path = tmp_path / label
        path.mkdir()
        files = dict(commit=k.encode() * 40 + b"\n")
        files["inputs.sha"] = b"inputs"
        if k == "a":
            for split in sorted(r.lp.SPLITS):
                files[split + ".scores.json"] = b"cache"
        for ext in (".jsonl", ".jsonl.cache.json"):
            for name in sorted(r.ANCHOR):
                files[name + ext] = b"test"
        pins = b""
        for f, d in files.items():
            (path / f).write_bytes(d)
            pins += f"{sha(d)}  {f}\n".encode()
        (path / "output.pins").write_bytes(pins)
        args.append((k, label, k * 40, sha(pins)))
    with pytest.raises(Invalid, match="ea1_pin"):
        r.inputs(tmp_path, args)
    monkeypatch.setattr(r, "BASE", args[0][3])
    paths, trials = r.inputs(tmp_path, args)
    assert trials.keys() == {"a", "b"}
    with pytest.raises(Invalid, match="ea1_count"):
        r.inputs(tmp_path, args[:1])
    with pytest.raises(Invalid, match="ea1_args"):
        r.inputs(tmp_path, args + [args[1]])
    paths["b", "cur-tune.jsonl"].write_bytes(b"x")
    with pytest.raises(Invalid, match="ea1_producer"):
        r.inputs(tmp_path, args)


def test_proof_must_reproduce_bytes(tmp_path, monkeypatch):
    out = tmp_path / "ea1-measure.json"
    monkeypatch.setattr(r, "compare", lambda *args: dict(n=2))
    pin = r.run(tmp_path, [], out)
    assert pin == r.run(tmp_path, [], out, pin)
    monkeypatch.setattr(r, "compare", lambda *args: dict(n=3))
    with pytest.raises(Invalid, match="ea1_drift"):
        r.run(tmp_path, [], out, pin)
    with pytest.raises(Invalid, match="ea1_output"):
        r.run(tmp_path, [], out.parent / "invalid")
    assert sha(out.read_bytes()) == pin
