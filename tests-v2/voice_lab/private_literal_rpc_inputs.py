"""WN10-J. Rebind both sealed WN10-R passes without rerunning the model."""

from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import private_literal_run as direct
import profile_stage as store
import wake_complete_score as ledger

PRODUCER = "a23ac79c337de88a79fa7767fc93b3fd87e87140"
ORIGINAL = "90c2b40115a3e119009b4307527fcce63fce377ca4b392857381373ae817386b"
PLAN = "779c45bfe83e0fb7576e4d3e8502a4a0d02af28a2c75a26194fd893826a48618"
START = "3a986a70ca49181aa402c36e33b9a33798a7961af7e0cbf62965671d6b33c360"
PREPARE = "0c5f4aa2b2530d434d5460d12eefb7a0366280c74834042710878501c98c68b6"
COUNT = 28
CONTROL = ("negated", "cancelled", "quoted", "confusable", "omitted")
data = direct.data
pin = data.prior.front.old.pin


@dataclass(frozen=True, repr=False)
class Sample:
    bank: str
    ordinal: int
    audio: bytes
    expected: tuple[int, int]

    @property
    def samples(self):
        return len(self.audio) // 4


def selection(keys):
    """Positions only. No votes, exposure history, words or waveform values."""
    orders = {b: ledger._order(b) for b in ("ba15", "wn4v")}
    strata = defaultdict(list)
    seen = set()
    for k, (bank, pos, n) in enumerate(keys):
        require(
            bank in ("ba15", "wn4v", "fj1")
            and type(pos) is int
            and 0 <= pos < (1204 if bank == "fj1" else len(orders[bank]))
            and (bank, pos) not in seen
            and type(n) is int
            and 5120 <= n <= 112000,
            "rpc_inventory",
        )
        seen.add((bank, pos))
        group = "all"
        if bank != "fj1":
            _, _, item, category = orders[bank][pos]
            group = item if category == "request" else category
        strata[bank, group].append((n, pos, k))

    chosen = []

    def take(bank, group, numerators, denominator):
        seq = sorted(strata[bank, group])
        require(len(seq) >= len(numerators), "rpc_stratum")
        chosen.extend(seq[(len(seq) - 1) * p // denominator][2] for p in numerators)

    for bank, items, q in (("ba15", (0, 4, 6, 7), 1), ("wn4v", ("off", "room_off"), 3)):
        for item in items:
            take(bank, item, (0, 1), 1)
        for control in CONTROL:
            take(bank, control, (q,), 4)
    take("fj1", "all", range(6), 5)
    require(len(chosen) == len(set(chosen)) == COUNT, "rpc_size")
    return sorted(chosen, key=lambda i: sha(encode(["wn10-d", *keys[i][:2]])))


def _replica(root, identity, ml, i, seal):
    path = root / direct.FILES[i - 1]
    raw = store.locked(path, pin(seal))
    saved = store.record(raw, "rpc_reference")
    require(encode(saved["identity"]) == encode(identity), "rpc_identity")
    slots, values = data.verified(root, identity["pin"], i)
    indices = selection([(b, n, len(pcm)) for b, n, _, pcm in slots])
    refs = [direct._original(ml, s, p) for s, p in zip(slots, values, strict=True)]
    rebuilt = direct._report(identity, slots, refs, saved["rows"], i, saved["rss_kib"])
    require(raw == encode(rebuilt) == store.locked(path, seal), "rpc_rebuild")
    chosen = []
    for k in indices:
        bank, pos, _, pcm = slots[k]
        chosen.append(Sample(bank, pos, pcm.tobytes(), tuple(rebuilt["rows"][k][1])))
    return rebuilt, chosen


def references(root, inputs, reviews):
    origin = direct._source()
    require(sha(encode(origin)) == ORIGINAL and len(reviews) == 2, "rpc_direct_version")
    ml, runtime = direct._worker()
    identity = dict(
        checkout=PRODUCER,
        source=origin,
        resources=runtime,
        pin=pin(inputs),
        prior=data.SIGNATURE,
    )
    a, samples = _replica(root, identity, ml, 1, reviews[0])
    b, other = _replica(root, identity, ml, 2, reviews[1])
    require(other == samples and origin == direct._source(), "rpc_samples")
    key = direct._check_pair([a, b])
    return samples, dict(
        checkout=PRODUCER,
        original=ORIGINAL,
        reviews=reviews,
        inputs=inputs,
        references_sha256=key,
        runtime=runtime,
        schedule_sha256=sha(encode([(s.bank, s.ordinal, s.samples) for s in samples])),
    )


def _weights(root):
    import signal_rpc as sr

    assets = root / "assets"
    large = SimpleNamespace(engine="large", mode="frozen", assets=assets)
    files = exp.artifact_files(large, {})
    pins = {}
    for name, digest in sr.wake_replay._PINS.items():
        folder = "review-models" if name == "probe-12.onnx" else "models/wakeword"
        files[name] = assets / folder / name
        pins[name] = digest
    for name, digest in data.prior.front.PINS.items():
        files[name] = assets / "char" / name
        pins[name] = digest
    require(all(p == exp.outside(p) for p in files.values()), "rpc_asset_paths")
    before = exp.stamps(files)
    groups = exp.fingerprint(files)
    require(
        groups
        == {
            "whisper-large-v3": sr.LARGE,
            **{k: dict(files=1, sha256=v) for k, v in pins.items()},
        }
        and before == exp.stamps(files),
        "rpc_weights",
    )
    return groups, before


def snapshot(root, inputs, reviews):
    """Use the actual worker sources, never pretend its checkout is WN10-R."""
    import onnxruntime as ort
    import signal_rpc as sr
    from nexa_ml import review, review_literal
    from onnxruntime.capi import onnxruntime_pybind11_state as binding

    ort.disable_telemetry_events()
    worker = direct.ML
    protocol = exp.LAB / "PRIVATE_LITERAL_RPC.md"
    startup = exp.LAB / "PRIVATE_LITERAL_START.md"
    prepare = exp.LAB / "PRIVATE_LITERAL_PREPARE.md"
    require(
        exp.digest(protocol) == PLAN
        and exp.digest(startup) == START
        and exp.digest(prepare) == PREPARE
        and review.ReviewLiteralProbe is review_literal.ReviewLiteralProbe
        and sha(encode(direct._source())) == ORIGINAL
        and all(
            Path(m.__file__).resolve().is_relative_to(worker)
            for m in (
                review,
                review_literal,
                sr.runtime,
                sr.server,
                sr.wake_replay,
                sr.pb,
                sr.rpc,
            )
        )
        and (
            review._REPLAY_MAX_S,
            review._REPLY_MARGIN_S,
            review._LITERAL_MAX_S,
            review._PREPARE_MAX_S,
        )
        == (2.0, 0.1, 0.9, 1.6),
        "rpc_source",
    )
    files = [
        protocol,
        startup,
        prepare,
        *exp.LAB.glob("private_literal_rpc*.py"),
        exp.LAB / "experiment.py",
        exp.LAB / "hybrid_run.py",
        exp.LAB / "signal_rpc.py",
        exp.LAB / "wake_complete_score.py",
        *worker.glob("*.py"),
        *(worker / "pb").glob("*.py"),
    ]
    seals = {p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in files}
    required = {
        data.FOLDER: root / data.FOLDER / data.INDEX,
        **{name: root / name for name in direct.FILES},
    }
    for path, seal in zip(required.values(), [inputs, *reviews], strict=True):
        store.locked(path, pin(seal))
    data.prior.front.paths(root)
    groups, stamps = _weights(root)
    meta = dict(
        sources_sha256=sha(encode(seals)),
        plan=PLAN,
        startup=START,
        prepare=PREPARE,
        models=groups,
        packages={
            k: version(k)
            for k in (
                "grpcio",
                "protobuf",
                "ctranslate2",
                "faster-whisper",
                "tokenizers",
            )
        },
        ort_binding_sha256=exp.digest(Path(binding.__file__)),
    )
    return meta, stamps | exp.stamps(required)
