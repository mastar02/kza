"""BA14 cache rehearsal using tiny synthetic fixtures, no models or audio devices."""

import json
from copy import deepcopy

import pytest

import live_cache as cache
import test_rearm_proof as prior
from experiment import Invalid
from hybrid_run import sha


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(0o600)
    return sha(data)


def encoded(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def archive(data):
    return encoded(dict(sha256=sha(encoded(data)), bank=data))


@pytest.fixture
def pair(monkeypatch):
    fake = prior.fixtures(monkeypatch)
    stored = fake["sides"]["current"]["stored"]
    order = cache.format_v1.history.KEY_ORDER
    key = {k: stored[k] for k in order}
    key.update(adapter=cache.format_v1.OLD_ADAPTERS.copy())
    old = dict(key=key, waves=fake["records"])
    new = deepcopy(old)
    new["key"]["adapter"] = cache.format_v1.NEW_ADAPTERS.copy()
    new["waves"][0]["scores"][3]["native_wake_ms"] = prior.bits(4.5)
    return old, new


def test_every_field_bound_except_two_clock_streams_and_adapters(pair):
    before = deepcopy(pair)
    result = cache.compare(*pair, 1)
    assert result == dict(
        waves=1,
        frames=prior.N,
        scores_identical=True,
        changed_adapters=[0, 1, 2],
        changed_native_times=1,
        native_time_ms=[prior.N * 1.25, prior.N * 1.25 + 3.25],
    )
    assert pair == before


@pytest.mark.parametrize("field", ["vad", "primary", "bank", "probe"])
@pytest.mark.parametrize("change", ["bit", "type"])
def test_single_changed_score(pair, field, change):
    final = pair[1]["waves"][-1]["scores"][-1]
    final[field] = final[field] ^ 1 if change == "bit" else float(final[field])
    with pytest.raises(Invalid):
        cache.compare(*pair, 1)


@pytest.mark.parametrize(
    "error", ["ordered", "pcm", "frame", "timing", "field", "weight", "adapter", "n"]
)
def test_even_a_signed_divergence_cannot_supply_the_live_probe(pair, error):
    a, b = pair
    wave = b["waves"][0]
    if error == "ordered":
        a["waves"].append(deepcopy(a["waves"][0]))
        b["waves"].append(deepcopy(wave))
    elif error == "pcm":
        wave["signal"]["pcm"] = "a" * 64
    elif error == "frame":
        wave["signal"]["frames"].pop()
    elif error == "timing":
        wave["scores"][-1]["native_wake_ms"] = prior.bits(float("nan"))
    elif error == "field":
        wave["scores"][0]["extra"] = 0
    elif error == "weight":
        b["key"]["primary"][0] = "b" * 64
    elif error == "adapter":
        b["key"]["adapter"].reverse()
    else:
        b["waves"].clear()
    with pytest.raises(Invalid):
        cache.compare(*pair, len(a["waves"]))


def files(monkeypatch, folder):
    assets = b"fixture\n"
    monkeypatch.setattr(cache, "ASSETS", sha(assets))
    for name in cache.native_files():
        write(folder / name, b"synthetic")
    write(folder / "inputs", assets)
    write(folder / "executable.sha256", (cache.BINARY + "\n").encode())
    write(folder / "commit", (cache.SOURCE + "\n").encode())


def seal(folder):
    data = "".join(
        f"{sha((folder / name).read_bytes())}  {name}\n"
        for name in [*cache.native_files(), *cache.HEADER]
    )
    return write(folder / "CHECKSUMS", data.encode())


def test_proof_rejects_a_resealed_single_bit_input(monkeypatch, tmp_path, pair):
    root = tmp_path.resolve()
    folder = root / cache.NATIVE
    split = "tune"
    monkeypatch.setattr(cache, "BANKS", {split: 1})
    files(monkeypatch, folder)
    manifest = write(root / split / "manifest.jsonl", b"fixture")
    monkeypatch.setitem(cache.binder.BANKS, split, manifest)
    for item in pair:
        item["key"]["manifest"] = manifest
    old = write(root / f"rc24b-cache-{split}/inference.json", archive(pair[0]))
    monkeypatch.setitem(cache.original.CACHES, split, old)
    file = folder / f"{split}.json"
    fresh = write(file, archive(pair[1]))
    pins, results = cache.proof(root, seal(folder))
    assert results[split]["current"] == fresh == pins[file.name]
    assert results[split]["previous"] == old
    pair[1]["waves"][0]["scores"][1]["probe"] ^= 1
    write(file, archive(pair[1]))
    with pytest.raises(Invalid, match="different_score"):
        cache.proof(root, seal(folder))


@pytest.mark.parametrize(
    "issue",
    [
        "executable.sha256",
        "commit",
        "inputs",
        "edit",
        "perm",
        "link",
        "symlink",
        "escape",
        "absent",
        "duplicate",
        "order",
        "trailing",
        "seal",
    ],
)
def test_inventory_fails_closed(monkeypatch, tmp_path, issue):
    folder = tmp_path.resolve()
    files(monkeypatch, folder)
    pin = seal(folder)
    sums = folder / "CHECKSUMS"
    path = folder / "native-guard.time"
    if issue in cache.HEADER:
        write(folder / issue, b"other\n")
        pin = seal(folder)
    elif issue == "perm":
        path.chmod(0o644)
    elif issue == "edit":
        write(path, b"changed")
    elif issue == "link":
        (folder / "alias").hardlink_to(path)
    elif issue == "symlink":
        path.unlink()
        path.symlink_to(folder / "native-tune.time")
    elif issue == "absent":
        path.unlink()
    elif issue == "seal":
        pin = "b" * 64
    else:
        raw = sums.read_text().splitlines(keepends=True)
        if issue == "order":
            raw.reverse()
        elif issue == "escape":
            raw[0] = raw[0].replace("native-", "../")
        elif issue == "duplicate":
            raw[1] = raw[0]
        else:
            raw[-1] += "\n"
        pin = write(sums, "".join(raw).encode())
    with pytest.raises(Invalid):
        cache.inventory(folder, pin, cache.native_files(), cache.SOURCE, cache.BINARY)
