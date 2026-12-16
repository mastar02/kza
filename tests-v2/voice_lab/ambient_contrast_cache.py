"""PC4-C amendment. Never replace PC3 evidence with the refreshed PC4 archive."""

import json
import math
import struct

import flow_pairs_bank
import flow_pairs_inputs
import rearm_proof_inputs as history
import rebind_reads as binder
from causal_cover_cache import probability
from experiment import require
from guard_pressure import SIDECAR
from hybrid_run import sha

SPEC = "158c0893d4413f7e64ea54a17f3c9fd18226f7b9075d622f598b11fad5ff2fc0"
ADAPTER_SPEC = "40fa360534f702a5943dba9446c304285c585522650344aebc674c700e3464ad"
HISTORICAL = "5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c"
FRESH = "8d3c6d722fb28a0cbff61ab7c48af5078a4dff10f26a8e16cc813a24dc4d89bb"
# Exactly the files, order and revision pair in AMBIENT_CONTRAST_ADAPTERS.md.
OLD_ADAPTERS = [
    "a2737f3e74ccdc50e12c4a61a3991f0c65490fb2f978baaabeb928955598deec",
    "ffa6f763da5f63ad0b01094123ce37a246d31307b3827d2a2badb5a21aa1f756",
    "4c3ec578fbd1bbbccdf49fc24dc1460d292d98b761adc2d268868a029ba25515",
]
NEW_ADAPTERS = [
    "afc5f38d54953563480b7c60974899b927ddcff44af12852246aa5162da0f59b",
    "4ba887bd17766933f4632095a096314ed5e370ef6797ab22fa4520d2485050d1",
    "e17243b72b062ba564ba1d5b1e054c3d16241ce1c4386a9d6d7c28c6b80812dd",
]
ARCHIVE = "rc44pc4cache1/scores.json"
SCORES = {"primary", "bank", "probe", "vad"}


def authenticated(saved, digest):
    require(
        saved.keys() == {"sha256", "bank"}
        and saved["bank"].keys() == {"key", "waves"}
        and saved["sha256"]
        == sha(
            json.dumps(
                saved["bank"],
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        )
        and history.archive_sha(saved["bank"]["key"], saved["bank"]["waves"]) == digest,
        "archive_envelope",
    )
    # The caller has also checked the complete file against this external
    # digest. archive_sha recomputes the inner Rust seal and its envelope.
    return saved["bank"]


def _ms(bits):
    require(type(bits) is int and 0 <= bits < 2**32, "timing_bits")
    value = struct.unpack("<f", struct.pack("<I", bits))[0]
    require(math.isfinite(value) and value >= 0, "timing_ms")
    return value


def _adapters(old, new):
    require(
        old["adapter"] == OLD_ADAPTERS
        and new["adapter"] == NEW_ADAPTERS
        and binder.same(old | {"adapter": NEW_ADAPTERS}, new),
        "different_key",
    )
    return [
        i
        for i, (a, b) in enumerate(zip(old["adapter"], new["adapter"], strict=True))
        if a != b
    ]


def compare(old, new):
    """Inputs authenticated independently. Preserve ordering and compare every bit."""
    adapters = _adapters(old["key"], new["key"])
    require(
        len(old["waves"]) == len(new["waves"]) == flow_pairs_bank.TOTAL, "archive_size"
    )
    previous, recent, changes = [], [], 0
    events = {}
    for a, b in zip(old["waves"], new["waves"], strict=True):
        signal = a["signal"]
        key = signal["id"]
        require(
            a.keys() == b.keys() == {"signal", "scores"}
            and binder.same(signal, b["signal"])
            and key not in events
            and len(signal["frames"]) == len(a["scores"]) == len(b["scores"]) > 0,
            "different_signal",
        )
        trace = []
        for x, y in zip(a["scores"], b["scores"], strict=True):
            require(
                x.keys() == y.keys() == history.SCORES
                and all(
                    type(x[k]) is int and type(y[k]) is int and x[k] == y[k]
                    for k in SCORES
                ),
                "different_score",
            )
            left, right = x["native_wake_ms"], y["native_wake_ms"]
            previous.append(_ms(left))
            recent.append(_ms(right))
            changes += left != right
            # Feed binder.check_cache the refreshed producer's own complete
            # trace. Its clock may differ even though all scores are identical.
            trace.append(
                (probability(y["primary"]), probability(y["bank"]), recent[-1])
            )
        events[key] = dict(id=key, sha256=signal["wav"], frames=len(trace), trace=trace)
    return dict(
        pc3=dict(
            sha256=history.CACHE[history.PAIRS],
            key=old["key"],
            native_wake_sum_ms=math.fsum(previous),
        ),
        pc4=dict(sha256=FRESH, key=new["key"], native_wake_sum_ms=math.fsum(recent)),
        different_adapters=adapters,
        waves=len(events),
        frames=len(previous),
        native_wake_ms_different_bits=changes,
        scores_identical=True,
    ), events


def sidecar(side, events, key, pin):
    """Bind current policy and timings to PC4-A without altering PC3's pins."""
    require(
        side.keys() == SIDECAR
        and side["cache_sha256"] == FRESH
        and key["adapter"] == NEW_ADAPTERS
        and binder.same(side["stored"], key),
        "pc4_cache",
    )
    source = dict(runners=dict(zip(binder.ADAPTERS, key["adapter"], strict=True)))
    prior = dict(
        bank=dict(manifest_sha256=flow_pairs_inputs.MANIFEST),
        models=dict(onnxruntime=dict(sha256=key["ort"]), vad=dict(sha256=key["vad"])),
        dependencies=dict(arch=key["arch"]),
        capture=dict(
            threshold=0.4, primary_only=False, custom_wake=False, probe_min=None
        ),
    )
    binder.check_cache(side, prior, source, events, pin)
