"""VD54-R. Native four-room trials bound to the two VD54-E synthetic generations."""

import asyncio
import os
from pathlib import Path
import re
import sys
import tempfile

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_child as child
import journey_identity as provenance
import journey_inputs as src
import journey_join as transport
import journey_run as fj
import profile_stage as storage
import voice_design_adapter as adapter
import voice_design_house as house

PLAN = "37f7850e7c519f96915cba3fd3b532a46e793594e42b2dbd3e8a19f2dd00ca81"
PINS = (
    "d52beaa4c0e23f8f4f2389533d00bfc47057679f4b888eaeeff5c1b0651f3073",
    "714f2ab090231ea252f535cc3f1b92b8910cf0ff8476516b0deb42fe4e98da47",
    "1d31e51d300a1840e5b11837e4bfbffd14e56c3894a4d183da544d876f96b583",
    "65ae579290f98187735b0b9b92a4e38b10c188dbbe33347d6998c19b73a90da9",
)
OUTPUTS = fj.OUTPUTS
BLOCKS = ("start", "other", "stop", "control_a", "control_b", "pilot")
SIZES = (30, 76, 12, 80, 38, 4)
ORDERS = ("forward", "reverse")
INITIALS = ("off_off", "on_off", "on_on", "on_off", "on_off", "on_off")
DEFAULTS = dict(
    block="pilot", order="forward", scene="solo", fault="none", model="silent"
)
SCHEMA = "nexa-synthetic-vd54-run-v1"


def _blocks(slots):
    require(type(slots) is list and len(slots) == 480, "vd54r_count")
    batches = [[], [], [], []]
    seen = set()
    for i in range(240):
        c, first, profile, samples, a = slots[i]
        r, last, far, t, b = slots[i + 240]
        require(
            c == r
            and (first, last) == ORDERS
            and profile == far == ("near", "far")[i % 2]
            and a == dict(b, wav=a.get("wav"))
            and (samples is None) == (t is None) == (i // 2 in (45, 72)),
            "vd54r_pair",
        )
        if samples is None:
            continue
        pin = a["pcm_sha256"]
        require(
            pin not in seen
            and provenance.digest(pin)
            and sha(samples) == sha(t)
            and a["status"] == "ok"
            and a["sha256"] == b["sha256"],
            "vd54r_duplicate",
        )
        seen.add(pin)
        label = c["expected"]
        require(
            type(c["request"]) is bool and c["request"] == (label != "none"),
            "vd54r_label",
        )
        group = {"on": 0, "room_on": 0, "room_off": 2, "none": 3}.get(label, 1)
        batches[group].append(i)
    require(len(seen) == 236, "vd54r_unique")
    blocks = batches[:3] + [batches[3][:80], batches[3][80:], [2, 3, 40, 41]]
    require(
        tuple(map(len, blocks)) == SIZES
        and set(blocks[-1]) <= set(blocks[1] + blocks[3]),
        "vd54r_blocks",
    )
    return blocks


def calendar(slots, options):
    require(
        type(options) is dict
        and options.keys() == DEFAULTS.keys()
        and all(type(x) is str for x in options.values())
        and options["order"] in ORDERS
        and options["block"] in BLOCKS,
        "vd54r_options",
    )
    k = BLOCKS.index(options["block"])
    group = _blocks(slots)[k]
    if options["order"] == "reverse":
        group = [240 + i for i in reversed(group)]
    cfg = {key: options[key] for key in ("scene", "model", "fault")}
    return house.schedule(
        [adapter.label(i) for i in group], dict(cfg, initial=INITIALS[k])
    )


def _origin():
    require(exp.digest(exp.LAB / "VOICE_DESIGN_JOURNEY.md") == PLAN, "vd54r_plan")
    files = {f.name: exp.digest(f) for f in sorted(exp.LAB.glob("voice_design_*.py"))}
    result = fj.source()
    provenance.source(result)
    return result, files


def _basis(source, files, target, order, options):
    provenance.source(source)
    provenance.binary(target, house.TEST)
    require(
        type(files) is dict
        and {
            "voice_design_adapter.py",
            "voice_design_house.py",
            "voice_design_journey.py",
        }
        <= files.keys()
        and all(
            type(k) is str
            and re.fullmatch(r"voice_design_[a-z_]+\.py", k)
            and provenance.digest(v)
            for k, v in files.items()
        ),
        "vd54r_sources",
    )
    return dict(
        schema=SCHEMA,
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        source=source,
        driver=files,
        binary=target,
        schedule=sha(encode(order)),
        cases=len(order),
        options=dict(options),
        plan=PLAN,
        assets=src.ASSETS,
        bank=list(PINS),
    )


def _read(slots, data, receipts, raw):
    require(
        all(
            type(b) is bytes and 0 < len(b) <= storage.LIMIT
            for b in (data, receipts, raw)
        ),
        "vd54r_bytes",
    )
    idx = storage.record(data, "vd54r_index")
    options = idx["options"]
    order = calendar(slots, options)
    fixed = _basis(idx["source"], idx["driver"], idx["binary"], order, options)
    provenance.native(idx["native"], fj.CLOCK)
    files = {OUTPUTS[0]: sha(receipts), OUTPUTS[1]: sha(raw)}
    require(
        data == encode(dict(fixed, native=idx["native"], files=files)), "vd54r_origin"
    )
    rows = house.rows(receipts, order)
    reads = storage.record(raw, "vd54r_rpc")
    require(raw == encode(reads), "vd54r_rpc")
    fj.check_calls(reads)
    # The alias, wire schema and byte order above are VD54-only. FJ1's
    # event join accepts its own tag. Only adapt the checked in-memory view.
    transport.join([dict(row, schema=src.SCHEMA) for row in rows], reads)
    provenance.asr(reads["identity"], idx["source"])
    return rows, reads, idx


def _output(root, out):
    require(
        isinstance(root, Path)
        and isinstance(out, Path)
        and out.parent == root
        and re.fullmatch(r"vd54r-[a-z0-9-]{1,55}", out.name),
        "vd54r_output",
    )
    storage.private(root, folder=True)


def verified(root, out, pin, slots=None):
    """Authenticate the historical index before adapting any receipt in memory."""
    with fj._evidence():
        _output(root, out)
        require(provenance.digest(pin), "vd54r_pin")
        before = fj._stamp(root, out)
        data = storage.locked(out / OUTPUTS[2], pin)
        if slots is None:
            slots = adapter.load(root, *PINS)
        result = _read(slots, data, *(storage.locked(out / k) for k in OUTPUTS[:2]))
        require(before == fj._stamp(root, out), "vd54r_changed")
        return result


async def _measure(root, binary, order):
    import journey_asr

    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        runtime = Path(tmp).resolve()
        original = runtime.stat()
        async with journey_asr.serve(root, runtime) as service:
            data = encode(order)
            storage.publish(runtime / "input.json", data)
            env = src.environment(root, runtime, sha(data))
            perf = await child.design(binary, runtime, env, len(order))
            async with asyncio.timeout(20):
                while True:
                    calls = service.snapshot()
                    if not calls["inflight"] and not calls["counts"]["pending"]:
                        break
                    await asyncio.sleep(0.05)
            fj.check_calls(calls)
        require(
            os.path.samestat(original, runtime.stat())
            and storage.locked(runtime / "input.json") == data,
            "vd54r_runtime",
        )
        raw = storage.locked(runtime / "receipts.jsonl")
        house.rows(raw, order)
        return perf, raw, encode(calls)


async def run(root, out, wt, binary, revision, pin, options, *, preflight=False):
    def attest():
        slots = adapter.load(root, *PINS)
        order = calendar(slots, options)
        src.native_assets(root)
        target = house.target(wt, binary, revision, pin)
        return slots, order, _basis(*_origin(), target, order, options)

    with fj._evidence():
        _output(root, out)
        require(not os.path.lexists(out) and type(preflight) is bool, "vd54r_new")
        slots, order, idx = attest()
        fixed = encode(idx)
        if preflight:
            return sha(fixed)
        perf, raw, reads = await _measure(root, binary, order)
        require(
            fixed == encode(idx) == encode(attest()[2])
            and sha(encode(order)) == idx["schedule"],
            "vd54r_drift",
        )
        files = {OUTPUTS[0]: raw, OUTPUTS[1]: reads}
        data = encode(
            dict(idx, native=perf, files={k: sha(v) for k, v in files.items()})
        )
        _read(slots, data, raw, reads)
        storage.store_new(root, out, dict(files, **{OUTPUTS[2]: data}))
        verified(root, out, sha(data), slots)
        return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wt", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--revision")
    p.add_argument("--pin")
    for k in DEFAULTS:
        p.add_argument("--" + k)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify")
    group.add_argument("--preflight", action="store_true")
    a = p.parse_args(argv)
    try:
        native = (a.wt, a.binary, a.revision, a.pin)
        if a.verify is not None:
            require(
                all(x is None for x in native)
                and all(getattr(a, k) is None for k in DEFAULTS),
                "vd54r_args",
            )
            verified(a.root, a.out, a.verify)
            pin = a.verify
        else:
            require(all(native), "vd54r_args")
            options = {
                k: default if getattr(a, k) is None else getattr(a, k)
                for k, default in DEFAULTS.items()
            }
            pin = asyncio.run(
                run(a.root, a.out, *native, options, preflight=a.preflight)
            )
    except (
        exp.Invalid,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        LookupError,
        ImportError,
        ArithmeticError,
        AttributeError,
    ) as error:
        name = str(error) if isinstance(error, exp.Invalid) else ""
        if name not in DIAGNOSTICS:
            name = "invalid"
        print("VD54-R", name, file=sys.stderr)
        return 2
    print(pin)
    return 0


DIAGNOSTICS = frozenset(
    """
vd54r_count vd54r_pair vd54r_duplicate vd54r_label vd54r_blocks vd54r_unique
vd54r_options vd54r_plan vd54r_sources vd54r_bytes vd54r_index vd54r_origin
vd54r_rpc vd54r_output vd54r_pin vd54r_changed vd54r_runtime vd54r_new
vd54r_drift vd54r_args vd54k_list vd54k_alignment vd54k_test vd54k_changed
fj_asr_environment fj_asr_identity fj_binary fj_binary_pin fj_drain fj_native
fj_timeout fj_rpc_counts fj_checkout fj_rpc_external fj_rpc_length fj_rpc_order
""".split()
)


if __name__ == "__main__":
    raise SystemExit(main())
