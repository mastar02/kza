"""SS98-U. Check the native control and compare one complete synthetic arm.

No inference, transcription, simulation or contact with the home. The launcher
checks the executable itself. This reader can only check its declaration.
"""

import os
from pathlib import Path
import sys

from boundary_audit import read
import experiment as exp
from experiment import Invalid, require
import fresh_measure as native
from hybrid_run import encode, sha
import onset_evidence as onset
import prefix_measure as prefix
import profile_stage as store
import separation_bank as adapter
import separation_cross as cross
import voice_design_bank as bank


def _sources():
    return {
        name: exp.digest(exp.LAB / (name + ".py"))
        for name in (
            "separation_measure",
            "separation_cross",
            "separation_bank",
            "measure",
            "boundary_audit",
            "fresh_measure",
            "fresh_detection",
            "voice_design_bank",
            "voice_design_adapter",
            "voice_design_capture",
            "voice_design_intervals",
            "signal_views",
            "dual_phase_events",
            "boundary_trace",
            "journey_inputs",
            "prefix_measure",
            "profile_stage",
            "onset_evidence",
            "hybrid_run",
            "experiment",
        )
    }


def _plan(suite, streams):
    # VD86 already binds both originals from this exact build through FT97.
    # BA1's reference used FT85 with its experimental flag off. Demand a
    # clean replay with the VD86 executable before making that comparison.
    require(type(suite) is str and suite in ("ba1", "vd86"), "ss98_suite")
    names = list(adapter.ORDERS)
    if suite == "ba1":
        names.extend(prefix.SPLITS)
    require(type(streams) in (list, tuple) and len(streams) == len(names), "ss98_pins")
    return dict(zip(names, map(bank._pin, streams), strict=True))


def _capture_stamp(folder, names):
    stamp, files = bank._snapshot(folder)
    require(
        files.keys() == {"build", *(n + ".jsonl" for n in names)}
        and store.locked(folder / "build") == native.BUILD,
        "ss98_build",
    )
    return stamp, files


def _snapshot(root, suite, baseline, source, folder):
    return (
        _capture_stamp(folder, adapter.ORDERS),
        _capture_stamp(root / "ss98-ba1-reference", prefix.SPLITS)
        if suite == "ba1"
        else None,
        adapter.adapter._snapshot(source),
        adapter._stamps(root, suite, baseline),
        _sources(),
    )


def _stream(folder, name, pin):
    path = folder / (name + ".jsonl")
    store.private(path)
    raw = read(path, cross.LIMIT)
    require(sha(raw) == pin, "ss98_capture")
    return raw


def _control(root, suite, slots, baseline, pins, anchor):
    if suite == "vd86":
        # adapter.verified has already rebuilt these two streams. Bind the
        # original IDs and both digests explicitly to the sealed VD86 result.
        _, seal, _ = adapter._proof(root, suite, anchor)
        _, _, raw, _ = onset._input(root, suite, seal)
        obj = store.record(raw, "ss98_original")
        result = obj["result"]
        expected = cross._keys(baseline)
        require(
            obj["executable_declared_by_launcher"]
            == dict(revision=native.REVISION, sha256=native.BINARY)
            and result["repeats_match"] is True
            and all(
                result["captures"][order][k] == v
                for order in adapter.ORDERS
                for k, v in expected.items()
            ),
            "ss98_not_native",
        )
        return "vd86_verified_both_orders"
    events = []
    for split in prefix.SPLITS:
        group = {c["id"]: c for c, _, _ in slots if c["split"] == split}
        signals = {c["id"]: x for c, x, _ in slots if c["split"] == split}
        raw = _stream(root / "ss98-ba1-reference", split, pins[split])
        events.extend(prefix._events(raw, group, signals))
    require(
        [r["id"] for r in events] == [r["id"] for r in baseline]
        and cross._keys(events) == cross._keys(baseline),
        "ss98_not_native",
    )
    return "ft85_verified_against_vd86_build"


def _identity(original, candidate):
    # Identical input bytes with a different opaque alias must produce the
    # same non-clock fields on every frame, even if nothing was delivered.
    old, new = [], []
    for a, b in zip(original, candidate, strict=True):
        require((a is None) == (b is None), "ss98_alignment")
        if a is not None and a["sha256"] == b["sha256"]:
            old.append(a)
            new.append(dict(b, id=a["id"]))
    require(cross._keys(old) == cross._keys(new), "ss98_unchanged")
    return len(old)


def verified(root: Path, suite, arm, baseline, filtered, streams, verify=None):
    """Reconstruct aligned slots, native events, filtered PCM, events and report."""
    try:
        source = adapter._out(root, suite, arm, baseline)
        pins = _plan(suite, streams)
        bank._pin(filtered)
        folder = root / (source.name + "-capture")
        out = root / (source.name + "-measure")
        if verify is not None:
            prior = onset._sealed(out, bank._pin(verify))
        before = _snapshot(root, suite, baseline, source, folder)
        slots, events, views, index = adapter.verified(
            root, suite, arm, baseline, filtered
        )
        control = _control(root, suite, slots, events, pins, baseline)
        rows, report = cross.validated(
            suite,
            slots,
            events,
            views,
            *(_stream(folder, name, pins[name]) for name in adapter.ORDERS),
        )
        data = dict(
            schema="nexa-synthetic-ss98-measure-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            input_plan=adapter.PLAN,
            suite=suite,
            arm=arm,
            inputs=dict(baseline=baseline, filtered=filtered, streams=pins),
            source=before[-1],
            executable_declared_by_launcher=dict(
                revision=native.REVISION, sha256=native.BINARY
            ),
            decisions=index["counts"],
            identical_wave_positions=_identity(events, rows),
            native_control=control,
            result=report,
        )
        require(
            before == _snapshot(root, suite, baseline, source, folder), "ss98_change"
        )
        if verify is not None:
            require(
                prior == onset._sealed(out, verify) and prior[1] == encode(data),
                "ss98_summary",
            )
        return slots, events, views, rows, data
    except (KeyError, TypeError, IndexError, ValueError, OSError, ArithmeticError):
        raise Invalid("ss98_measure") from None


def evaluate(root, suite, arm, baseline, filtered, streams, verify=None):
    data = verified(root, suite, arm, baseline, filtered, streams, verify)[-1]
    if verify is not None:
        return verify
    raw = encode(data)
    pin = sha(raw)
    folder = root / f"ss98-{suite}-{arm}-measure"
    store.store_new(root, folder, {onset.SUMMARY: raw})
    require(onset._sealed(folder, pin)[1] == raw, "ss98_publish")
    return pin


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("suite", choices=adapter.SIZE)
        p.add_argument("arm", choices=adapter.model.WEIGHTS)
        p.add_argument("baseline")
        p.add_argument("filtered")
        p.add_argument("streams", nargs="+")
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [pin] = args.verify or [None]
        print(
            evaluate(
                args.root,
                args.suite,
                args.arm,
                args.baseline,
                args.filtered,
                args.streams,
                pin,
            )
        )
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("ss98_measure_failure", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
