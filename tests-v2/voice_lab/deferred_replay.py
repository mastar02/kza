"""HF359. Revisit idle crossings and count a possible late handoff separately.

Use only authenticated synthetic FT97-V inventories. An isolated crossing
is a retrospective upper bound, never a replay of the native endpoint.
A handoff signature is a necessary count pattern, not proof of preemption.
"""

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import deferred_crossing as probe
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import onset_evidence as original
import profile_stage as store
import wake_onset_gate as gate

INPUTS = {
    "ba1": [
        "5dbccd30a8dcc41d920226cfa482071b91a5f605dadc650b5f53cbef6462a492",
        [
            "0c132a158daba519bdf46ac6f5b1b2045934e9dee7766d8a48e66543737eb627",
            "329077bacadb614fa984c83aec0ce6f2fa0b16d09002ba62e87fceee32e11160",
            "6b39eac22447cf67850497a37baa3ee36c1cdaedd3ce15b1e4b7be34d78df0a3",
        ],
        "9b34829479ed2dd578fb62b6e62a306b828ba837607fbce38ea1141997e32365",
    ],
    "vd54": [
        "3d7f73da140dbb81d0c331e9d30f8435ae0344db402c0f5ff8ff6990f68ec817",
        [
            "558460fe84a0138f0782774164cb76961b1cf3e6d7c2d0e29704c64baa504620",
            "0dfe1accee70dd92be1385f385469cb2ab2487f52576fdfe6bcca3f7522dbb9c",
        ],
        "50312cad0ba2af2ee88b26ba6bc92fc1d72240b67314718a7ebf610a1ea86c7f",
    ],
    "vd86": [
        "8b334090ebe3013c21c1159dfb98b653c3f842610af4d6c8bc372d6100e0a6b1",
        [
            "e2f210160381338b8dbd087ea1e44cc795eb5513b67f21b3b0a87b4e362e8b13",
            "acebff3a0a3841148419e3d025e9b78336d6a4e79e1b9d618270cb60fc9c6607",
        ],
        "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253",
    ],
}
BRANCHES = ("at_fire", "during_wait")
COUNTS = (
    "absorbed",
    "rejected_host",
    "no_prior_vad",
    "not_later",
    "truncated",
    "rejected",
    "valid",
    "overlap",
    "dispatch_veto",
    "isolated",
)


def _identity():
    here = Path(__file__).resolve()
    identity = {
        name: exp.digest(Path(module.__file__))
        for name, module in (("probe", probe), ("gate", gate), ("evidence", original))
    }
    require(
        probe.gate is original.gate is gate
        and original.store is store
        and Path(probe.__file__).resolve().parent == here.parent
        and identity
        == dict(
            probe="be0db472c491e1096c9dc901fcc7893aa4ac527e91f77168fcad9963f3578dee",
            evidence="f50ce112245215ce2aad2c5c6910cb39c79bffde027fd37b4384daf9715fa872",
            gate="942a3930223ca96763ea86746b28796746008d74577143d977c5821a67baf412",
        ),
        "hf359_source",
    )
    return dict(identity, driver=exp.digest(here))


def _screen(crossing, event):
    return (
        crossing == "both"
        and event["detected"] == 2
        and event["dropped"] == 1
        and event["no_speech"] == 1
        and event["selected"] == 0
        and not event["clips"]
    )


def _eligible(slot, event, act, baseline):
    _, pcm, marks = slot
    levels = original._levels(pcm, marks, event, act)
    ticks = [
        gate.Tick(gate.f32(p), gate.f32(b), None, vad, rms, int(power))
        for (p, b, _), (vad, rms), power in zip(
            event["trace"], act["activity"], levels, strict=True
        )
    ]
    result = probe.inspect(ticks, event)
    _, _, banks, old = baseline
    require(
        result["bank_crossings"] == banks
        and result["candidates"] == len(old)
        and result["acoustic_pass"] == sum(k == "acoustic_pass" for _, k, _ in old)
        and result["onset_rejected"]
        == sum(
            k not in ("acoustic_pass", "no_prior_vad", "unfinished") for _, k, _ in old
        ),
        "hf359_origin",
    )
    absorbed = 0
    for name in BRANCHES:
        c = result[name]
        require(
            set(c) == set(COUNTS)
            and all(type(n) is int and n >= 0 for n in c.values())
            and c["absorbed"] >= c["rejected_host"] == sum(c[k] for k in COUNTS[2:7])
            and c["valid"] >= c["overlap"] + c["isolated"]
            and c["dispatch_veto"] == (c["valid"] if result["acoustic_pass"] else 0)
            and c["isolated"]
            == (0 if c["dispatch_veto"] else c["valid"] - c["overlap"]),
            "hf359_partition",
        )
        absorbed += c["absorbed"]
    require(absorbed + len(old) == banks, "hf359_crossings")
    return result


def _cell(ids, observations, base):
    eligible = [observations[i][0] for i in ids if observations[i][0] is not None]
    require(
        len(ids) == base["slots"]
        and len(eligible) == base["eligible"]
        and sum(x["bank_crossings"] for x in eligible) == base["high_frames"]
        and sum(x["candidates"] for x in eligible) == base["candidates"],
        "hf359_population",
    )
    result = dict(
        slots=len(ids),
        readable=base["readable"],
        eligible=len(eligible),
        rejected=sum(x["onset_rejected"] for x in eligible),
        passes=sum(x["acoustic_pass"] for x in eligible),
        crossings=base["high_frames"],
        candidates=base["candidates"],
        handoff_pattern=sum(observations[i][1] for i in ids),
    )
    for name in BRANCHES:
        counts = Counter({k: 0 for k in COUNTS})
        waves = counts.copy()
        for x in eligible:
            counts.update(x[name])
            waves.update(k for k in COUNTS if x[name][k] > 0)
        result[name] = dict(frames=counts, waves=waves)
    return result


def _aggregate(suite, slots, events, activities, baseline):
    size = original.COUNTS[suite]
    require(len(slots) == len(events) == len(activities) == size, "hf359_length")
    groups = defaultdict(list)
    observations = []
    for i, (slot, event, act) in enumerate(zip(slots, events, activities, strict=True)):
        row = original._inspect(slot, event, act)
        stats = _eligible(slot, event, act, row) if row[1] == "eligible" else None
        observations.append((stats, _screen(row[0], event)))
        for key in original._groups(suite, i, slot):
            groups[key].append(i)
    require(groups.keys() == baseline["groups"].keys(), "hf359_groups")
    return {
        k: _cell(ids, observations, baseline["groups"][k]) for k, ids in groups.items()
    }


def run(root, suite, pin=None):
    require(type(suite) is str and suite in INPUTS, "hf359_suite")
    store.private(root, folder=True)
    out = root / ("hf359-" + suite)
    if pin is None:
        require(not os.path.lexists(out), "hf359_exists")
    else:
        prior = original._sealed(out, original.bank._pin(pin))
    before = _identity()
    seal, activities, receipt = INPUTS[suite]
    slots, events, vad, summary = original.verified(
        root, suite, seal, activities, receipt
    )
    origin = root / ("ft97-" + suite)
    bound = original._sealed(origin, receipt)
    require(
        bound[1] == encode(summary)
        and summary["suite"] == suite
        and summary["synthetic_only"] is True,
        "hf359_baseline",
    )
    groups = _aggregate(suite, slots, events, vad, summary)
    raw = encode(
        dict(
            schema="nexa-hf359-v1",
            suite=suite,
            ft97=receipt,
            source=before,
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            functional_success_measured=False,
            primary="at_fire",
            groups=groups,
        )
    )
    require(
        before == _identity() and bound == original._sealed(origin, receipt),
        "hf359_changed",
    )
    if pin is None:
        store.store_new(root, out, {original.SUMMARY: raw})
    else:
        require(prior == original._sealed(out, pin) and prior[1] == raw, "hf359_drift")
    require(original._sealed(out, sha(raw))[1] == raw, "hf359_output")
    return sha(raw)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("suite", choices=tuple(INPUTS))
    parser.add_argument("--verify", action="append")
    old = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        [pin] = args.verify or [None]
        print(run(args.root, args.suite, pin))
        return 0
    except (Exception, KeyboardInterrupt):
        print("HF359 measurement failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())
