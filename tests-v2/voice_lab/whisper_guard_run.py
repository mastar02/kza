"""WLA7. Reconstruct two synthetic banks and run the typed interpreter twice."""

import logging
import os
from pathlib import Path
import sys
from types import MappingProxyType

import delivery_signal_runs as storage
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import profile_stage as stage
import transfer_router as router
import whisper_guard_audio as audio
import whisper_guard_inputs as inputs
import whisper_guard_table as table

ROUTER = "a30aef4744ff36175dd55dfb29cc9e9a7864e5d4d5fefab83aa1d62208c71453"
ALTERNATE = "fd16f11fbfd685447ed2263694f28c8e4df03efa6e4879a39dc49e8f14f3a84f"
FOLDER = "wla7-guard1"
ORIGINAL_INDEX = "ccbbd9aa2a6d43be3674615a8a3671659e26c2a6adf1f740d7e372ea97c05987"
INDEX = storage.INDEX
REPORT = "totals.json"


def _source(binary, pin):
    require(pin == ROUTER and identity.digest(pin), "wla7_binary")
    head, stamp = router._target(binary, pin)
    source = exp.source()
    modules = (
        sys.modules[__name__],
        inputs,
        audio,
        table,
        table.checks,
        table.checks.ft75,
        table.causal,
        table.causal.overlay,
        table.typed,
        table.prior,
        table.words,
        table.design,
        router,
        stage,
        storage,
    )
    paths = [Path(m.__file__).resolve(strict=True) for m in modules]
    paths.append(exp.LAB / "WHISPER_GUARD.md")
    require(
        source["git"] == head
        and len(set(paths)) == len(paths)
        and all(
            p.parent == exp.LAB and p.is_file() and not p.is_symlink() for p in paths
        ),
        "wla7_source",
    )
    return dict(
        source=source,
        router=pin,
        read=inputs.READ,
        score=inputs.SCORE,
        encoder=inputs.ENCODER,
        alternate=ALTERNATE,
        ipa=audio.IPA,
        ba_readers=audio.BA_READERS,
        vd_readers=audio.VD_READERS,
        code={p.name: exp.digest(p) for p in paths},
    ), stamp


def _load(root):
    # Both readers visit VD54-E. Release the recipe lock before audio.load
    # enters its own context, so the BA1 phase sees the live checkout.
    current = exp.source()
    with audio._vd_source(current):
        material = inputs.load(root)
    require(current == exp.source(), "wla7_drift")
    timings = audio.load(root, ALTERNATE)
    groups, bound = table.prepare(material, timings)
    return material[0], groups, bound


def _seal(data):
    cases, groups, bound = data
    positions = {
        b: {k: sorted(v) for k, v in group.items()} for b, group in groups.items()
    }
    return sha(encode((cases, positions, bound)))


def _inspect(binary, stamp, bound):
    texts = MappingProxyType(table.texts(bound))
    order = tuple(sorted(texts))
    require(order, "wla7_empty")
    result = {}
    for direction in (order, order[::-1]):
        for i in range(0, len(order), router._BATCH):
            batch = direction[i : i + router._BATCH]
            responses = router._run(binary, stamp, texts, batch)
            for expected, (digest, raw) in zip(batch, responses, strict=True):
                require(digest == expected, "wla7_order")
                row = table.prior._receipt(digest, raw)
                require(result.setdefault(digest, row) == row, "wla7_disagree")
    require(
        result.keys() == texts.keys() and texts == table.texts(bound), "wla7_changed"
    )
    return result


def _files(root, binary, pin):
    plan, stamp = _source(binary, pin)
    data = _load(root)
    prior = _seal(data)
    outcomes = _inspect(binary, stamp, data[2])
    typed = sha(encode(outcomes))
    body = encode(table.report(*data, outcomes))
    require(0 < len(body) <= stage.LIMIT, "wla7_size")
    require(
        typed == sha(encode(outcomes))
        and prior == _seal(data) == _seal(_load(root))
        and _source(binary, pin) == (plan, stamp),
        "wla7_drift",
    )
    index = encode(
        dict(
            schema="nexa-synthetic-wla7-guard-v1",
            pilot=False,
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            plan=plan,
            inputs=prior,
            route_count=len(outcomes),
            routes=typed,
            outputs={REPORT: sha(body)},
        )
    )
    return {INDEX: index, REPORT: body}


def _stored(folder, seal):
    return storage._stored(folder, seal, False, names=(REPORT,))


def _compare(original, files, current):
    """Keep the live plan and require the complete archived result, byte for byte."""
    before = stage.record(original[INDEX], "wla7_reference")
    after = stage.record(files[INDEX], "wla7_candidate")
    plan = before["plan"]
    candidate = after["plan"]
    producer = plan["source"]["git"]
    require(
        candidate["source"] == current == exp.source()
        and audio._origin(current, producer) == audio._origin(plan["source"], producer),
        "wla7_checkout",
    )
    # Only the two replay readers may differ. Keep the frozen table, router,
    # source inventory, material, ordered route digest and all output bytes.
    code = plan["code"].copy()
    for name in ("whisper_guard_audio.py", "whisper_guard_run.py"):
        code[name] = candidate["code"][name]
    expected = dict(before, plan=dict(plan, code=code, source=current))
    require(
        encode(expected) == files[INDEX] and original[REPORT] == files[REPORT],
        "wla7_mismatch",
    )
    return {**files, INDEX: encode(dict(after, reference_index=ORIGINAL_INDEX))}


def run(root, binary, pin, *, verify=None, compare=False):
    require(pin == ROUTER and (verify is None or identity.digest(verify)), "wla7_pins")
    node = stage.private(root, folder=True)
    require(type(compare) is bool, "wla7_mode")
    folder = root / FOLDER
    if compare:
        reference = _stored(folder, ORIGINAL_INDEX)
        current = exp.source()
        require(identity.revision(current["git"]), "wla7_checkout")
        folder = root / (FOLDER + "-" + current["git"])
    if verify is None:
        require(not os.path.lexists(folder), "wla7_new")
        saved = None
    else:
        saved = _stored(folder, verify)
    files = _files(root, binary, pin)
    require(os.path.samestat(node, stage.private(root, folder=True)), "wla7_root")
    if compare:
        files = _compare(reference, files, current)
        require(_stored(root / FOLDER, ORIGINAL_INDEX) == reference, "wla7_reference")
    seal = sha(files[INDEX])
    if saved is None:
        stage.store_new(root, folder, files)
    else:
        require(verify == seal and saved == files, "wla7_replay")
    require(_stored(folder, seal) == files, "wla7_integrity")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--verify")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Require the pinned WLA7 results and keep a separate receipt per commit.",
    )
    args = parser.parse_args(argv)
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        print(
            run(
                args.root,
                args.binary,
                args.pin,
                verify=args.verify,
                compare=args.compare,
            )
        )
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        print("wla7_invalid", file=sys.stderr)
        return 1
    except Exception:
        print("wla7_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())
