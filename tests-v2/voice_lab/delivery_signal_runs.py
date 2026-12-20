"""FT64. Run two synthetic command passes on one private local service at a time."""

import asyncio
from importlib import metadata
import logging
import os
from pathlib import Path
import sys

import delivery_echo_run as echo
import delivery_signal_probe as probe
import delivery_signal_verify as judge
import delivery_signal_words as words
import delivery_signals as signals
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_asr_worker as worker
import journey_identity as provenance
import journey_run as journey
import profile_stage as stage

WAVES = "c33c228275ff65b92ee1ef687481564bd6e446223073494d5d5ae8f16e14b854"
ENGINE = "0db8178a0d433f746af26b1cca1af6fad58a5649c70c67458f3971dd12c837ab"
PASSES = ("forward", "reverse")
INDEX = "index.json"
FILES = ("forward.json", "reverse.json", "metrics.json", "words.json")
NATIVE = "native"
PUBLIC_CODES = frozenset(
    "ft64_mode ft64_new ft64_pin ft64_signals ft64_plan ft64_identity ft64_changed "
    "ft64_files ft64_manifest ft64_artifacts ft64_replay ft64_integrity ft64_count "
    "ft64v_invalid ft64r_gpu ft64r_pcm ft64_volume ft64_size ft64_serialization".split()
)


def _identity(root, source):
    """Derive the expected identity without opening a lane or requiring a GPU."""
    from nexa_ml.whisper_slot import COMMAND_SLOT_ID

    settings = worker.config(root)
    packages = {
        name: metadata.version(name)
        for name in (*worker.nbest.PINS, "grpcio", "protobuf", "numpy", "tokenizers")
    }
    result = dict(
        model_id=worker.MODEL,
        device=settings.command_stt_device,
        compute_type=settings.command_stt_compute_type,
        weights=dict(worker.si.TURBO),
        environment=dict(worker.ENV),
        packages=packages,
        sources=worker.sources(),
        slot=COMMAND_SLOT_ID,
        max_pending=settings.max_pending,
        vad_filter=settings.command_vad_filter,
        language=settings.stt_language,
        default_beam=settings.command_beam_size,
        max_audio_seconds=settings.max_audio_seconds,
    )
    provenance.asr(result, source)
    require(sha(encode(result)) == ENGINE, "ft64_identity")
    return result, worker.si.weights(root)


def _source():
    source = journey.source()
    provenance.source(source)
    mods = (
        echo,
        probe,
        judge,
        words,
        signals,
        signals.echo,
        signals.bank,
        signals.offline,
        signals.activity_pcm,
        signals.signal,
        sys.modules[__name__],
    )
    files = [Path(module.__file__).resolve() for module in mods]
    files.append(exp.LAB / "DELIVERY_SIGNALS.md")
    require(all(p.parent == exp.LAB and p.is_file() for p in files), "ft64_location")
    return source, {p.name: exp.digest(p) for p in files}


def _waves(data):
    cases, ledger, baseline, items, views = data
    labels = [
        [k, [(name, sha(pcm.tobytes())) for name, pcm in group.items()]]
        for k, group in views.items()
    ]
    require(
        list(cases) == list(ledger) == list(baseline) == list(items)
        and len(views) == 312
        and len(signals.NAMES) == 11
        and list(views) == echo.selected(cases, items, False)
        and all(
            tuple(group) == signals.NAMES
            and ledger[k]["key"] == sha(group[NATIVE].tobytes())
            for k, group in views.items()
        )
        and sha(encode(cases)) == echo.CASES
        and sha(encode(list(items.items()))) == echo.INVENTORY
        and sha(encode(ledger)) == signals.echo.replay.LEDGER
        and sha(encode(baseline)) == signals.offline.BASELINE
        and sha(encode(labels)) == WAVES,
        "ft64_signals",
    )


def _schedule(data, pilot):
    cases, _, _, items, views = data
    keys = echo.selected(cases, items, pilot)
    require(len(keys) == (11 if pilot else 312), "ft64_count")
    jobs = []
    for index, k in enumerate(keys):
        pivot = index % len(signals.NAMES)
        for name in signals.NAMES[pivot:] + signals.NAMES[:pivot]:
            jobs.append((k, name, views[k][name]))
    return keys, jobs


def _begin(root, pilot):
    node = stage.private(root, folder=True)
    source, code = _source()
    identity, stamps = _identity(root, source)
    data = signals.load(root)
    _waves(data)
    keys, jobs = _schedule(data, pilot)
    header = dict(
        schema="ft64-runs-v1",
        synthetic_only=True,
        pilot=pilot,
        source=source,
        code=code,
        identity=identity,
        waves=WAVES,
        cases=echo.CASES,
        items=echo.INVENTORY,
        n=len(keys),
        views=list(signals.NAMES),
        calls=len(jobs),
        orders=list(PASSES),
        scheduled=sha(encode([(k, v) for k, v, _ in jobs])),
    )
    return (node, stamps), header, data, keys, jobs


def _end(root, first, header, data):
    node, stamps = first
    _waves(data)
    source, code = _source()
    identity, other = _identity(root, source)
    require(
        os.path.samestat(node, stage.private(root, folder=True))
        and stamps == other
        and encode(identity) == encode(header["identity"])
        and encode(source) == encode(header["source"])
        and code == header["code"],
        "ft64_changed",
    )


def _folder(root, pilot):
    return root / ("ft64-pilot1" if pilot else "ft64-run1")


def _stored(folder, seal, pilot, *, names=FILES):
    require(provenance.digest(seal), "ft64_pin")
    node = stage.private(folder, folder=True)
    entries = {k: folder / k for k in (INDEX, *names)}
    require({p.name for p in folder.iterdir()} == entries.keys(), "ft64_files")
    stamps = exp.stamps(entries)
    index = stage.locked(entries[INDEX], seal)
    manifest = stage.record(index, "ft64_manifest")
    require(
        type(manifest) is dict
        and manifest.get("pilot") is pilot
        and index == encode(manifest)
        and type(manifest.get("outputs")) is dict
        and manifest["outputs"].keys() == set(names),
        "ft64_manifest",
    )
    files = {INDEX: index}
    for name, digest in manifest["outputs"].items():
        require(provenance.digest(digest), "ft64_checksum")
        files[name] = stage.locked(entries[name], digest)
    require(
        stamps == exp.stamps(entries)
        and os.path.samestat(node, stage.private(folder, folder=True))
        and {p.name for p in folder.iterdir()} == entries.keys(),
        "ft64_artifacts",
    )
    return files


def _ordered(keys, readings):
    require(
        readings.keys() == set(keys)
        and all(g.keys() == set(signals.NAMES) for g in readings.values()),
        "ft64_replies",
    )
    return {k: {n: readings[k][n] for n in signals.NAMES} for k in keys}


def _load_pass(raw):
    value = stage.record(raw, "ft64_record")
    require(type(value) is dict and encode(value) == raw, "ft64_serialization")
    return value


async def _series(root, header, data, keys, jobs, cached):
    output, passes, metrics = {}, {}, {}
    for order in PASSES:
        path = order + ".json"
        schedule = jobs.copy() if order == "forward" else jobs[::-1]
        if cached is None:
            record = await probe.capture(root, schedule)
            raw = encode(record)
        else:
            raw = cached[path]
        require(0 < len(raw) <= stage.LIMIT, "ft64_volume")
        observed = _load_pass(raw)
        readings, measured = judge.verify(schedule, observed, header["identity"])
        passes[order] = _ordered(keys, readings)
        metrics[order] = measured
        output[path] = raw
    if header["pilot"]:
        # The pilot checks the two transports. Never score an abridged grid as BA1.
        table = dict(
            pilot=True,
            n=len(keys),
            positions=len(jobs),
            different=sum(
                encode(passes["forward"][k][name]) != encode(passes["reverse"][k][name])
                for k, name, _ in jobs
            ),
        )
    else:
        table = words.report(*data[:4], passes)
    output["words.json"] = encode(table)
    output["metrics.json"] = encode(metrics)
    require(all(0 < len(output[name]) <= stage.LIMIT for name in FILES), "ft64_size")
    output[INDEX] = encode(dict(header, outputs={p: sha(b) for p, b in output.items()}))
    return output, passes


def _mode(pilot, preflight, verify):
    require(
        type(pilot) is bool
        and type(preflight) is bool
        and (verify is None or (not preflight and provenance.digest(verify))),
        "ft64_mode",
    )


async def _process(root, *, pilot, preflight, verify):
    _mode(pilot, preflight, verify)
    stage.private(root, folder=True)
    folder = _folder(root, pilot)
    cached = None if verify is None else _stored(folder, verify, pilot)
    if not preflight and cached is None:
        require(not os.path.lexists(folder), "ft64_new")
    first, header, data, keys, jobs = _begin(root, pilot)
    probe._plan(jobs)
    if preflight:
        _end(root, first, header, data)
        return sha(encode(header)), None
    if cached is not None:
        manifest = stage.record(cached[INDEX], "ft64_index")
        manifest.pop("outputs")
        require(encode(header) == encode(manifest), "ft64_plan")
    output, passes = await _series(root, header, data, keys, jobs, cached)
    _end(root, first, header, data)
    seal = sha(output[INDEX])
    if cached is None:
        stage.store_new(root, folder, output)
    else:
        require(verify == seal and cached == output, "ft64_replay")
    require(_stored(folder, seal, pilot) == output, "ft64_integrity")
    return seal, (*data[:4], passes)


def run(root, *, pilot=False, preflight=False, verify=None):
    return asyncio.run(_process(root, pilot=pilot, preflight=preflight, verify=verify))[
        0
    ]


def load(root, seal):
    """Reconstruct both complete reading grids before a downstream experiment."""
    require(provenance.digest(seal), "ft64_pin")
    return asyncio.run(_process(root, pilot=False, preflight=False, verify=seal))[1]


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        print(
            run(
                args.root,
                pilot=args.pilot,
                preflight=args.preflight,
                verify=args.verify,
            )
        )
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid as exc:
        if (
            len(exc.args) == 1
            and type(exc.args[0]) is str
            and exc.args[0] in PUBLIC_CODES
        ):
            print(exc.args[0], file=sys.stderr)
        else:
            print("ft64_invalid", file=sys.stderr)
        return 1
    except Exception:
        print("ft64_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())
