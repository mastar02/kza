"""AR413. Verify the sealed synthetic sessions at real speed against AR369.

Only a synthetic WAV bank and the fixed, preselected chronology are accepted.
This reader never starts a model, sends an RPC or opens a hardware device.
"""

import os
from pathlib import Path
import sys

import array_clock_parse as parse
import array_clock_score as score
import array_clock_signal as signal
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_inputs import git
import profile_stage as store
import voice_design_bank as bank

ACQUISITION = "f23bc0db799599865cd00c450956bb8aab26380c"
EXECUTABLE = "744ef54e96b5fef3ae369eaa98c8103883850a83fd05d58bc9c7429e84190ba6"
SCOPE = "bda380a57259a735c58e03933f64ec93859a13f55cf267ff480c634f8f6c8c54"
PROTOCOL = "ed2dfabb7a1690404fea1fbf6c503896587bd46229e903e2ded5502f98e19eb5"
OLD = {
    "plan.json": "6db8839a263cb5129d4a22030b079242b22ec763f285c2ddbfea46d812d07819",
    "observed.jsonl": "b5d9cff5ebac25b13f31ba36a4a5403e3c30be0325c5a91fd280b55a5d5e8cca",
    "trajectories.jsonl": "879554db199fe591253acec54ed2298336bc0fc943f9f53fd525cb2c39a70b5d",
}
CAPTURE = "ar413-paced"
REPORT = "ar413-analysis"
NAME = "summary.json"
GROUPS = tuple(f"{slot:02d}.jsonl" for slot in range(24))


def _source():
    head = exp.source()["git"]
    changed = git(exp.ROOT, "diff", "--no-renames", "--name-only", ACQUISITION, head)
    modules = {
        f"{prefix}array_clock_{k}.py"
        for k in ("parse", "signal", "run")
        for prefix in ("", "test_")
    }
    plan = exp.LAB / "ARRAY_CLOCK.md"
    require(
        Path.cwd() == exp.ROOT
        and git(exp.ROOT, "merge-base", ACQUISITION, head) == ACQUISITION
        and set(changed.splitlines())
        == {str((exp.LAB / f).relative_to(exp.ROOT)) for f in modules}
        and plan.resolve(strict=True) == plan
        and exp.digest(plan) == PROTOCOL,
        "ar413_code",
    )
    for tag, module in (
        ("parse", parse),
        ("signal", signal),
        ("score", score),
        ("run", sys.modules[__name__]),
    ):
        file = exp.LAB / f"array_clock_{tag}.py"
        require(
            file == file.resolve(strict=True) == Path(module.__file__), "ar413_module"
        )
    return dict(
        driver=head,
        acquisition=ACQUISITION,
        binary=EXECUTABLE,
        protocol=PROTOCOL,
        prior=OLD,
        scope=SCOPE,
        modules={
            f: exp.digest(exp.LAB / f)
            for f in sorted(modules | {"array_clock_score.py"})
        },
    )


def _index(raw):
    index = store.record(raw, "ar413_index")
    require(
        type(index) is dict
        and type(index.get("files")) is dict
        and index["files"].keys() == set(GROUPS),
        "ar413_groups",
    )
    files = {k: bank._pin(index["files"][k]) for k in GROUPS}
    require(
        encode(
            dict(
                schema="ar413-synthetic-clock-v1",
                source=ACQUISITION,
                scope=SCOPE,
                binary=EXECUTABLE,
                files=files,
            )
        )
        == raw,
        "ar413_binding",
    )
    return files


def _past(root):
    prior = root / "ar369-first"
    plan = store.record(
        store.locked(prior / "plan.json", OLD["plan.json"]), "ar413_plan"
    )

    def read(name):
        raw = store.locked(prior / name, OLD[name])
        return [store.record(b, "ar413_old") for b in raw.splitlines()]

    old = read("observed.jsonl")
    traces = read("trajectories.jsonl")
    streams = {t["pcm_sha256"]: t for t in traces}
    require(
        len(streams) == len(traces)
        and len(old) == len(plan["trials"]) == 1392
        and all(e["index"] == i for i, e in enumerate(old)),
        "ar413_prior",
    )
    proofs = {}
    for i in score.INDICES:
        t = plan["trials"][i]
        hashes = old[i]["hashes"]
        body = signal.expected(
            root / "tune", plan["samples"][t["sample"]], t, hashes, streams
        )
        proofs[i] = (old[i], body, [streams[h] for h in hashes])
    return proofs


def _batch(group, raw, proofs):
    lines = raw.split(b"\n")
    require(
        len(lines) == 7 and lines.pop() == b"" and b"\r" not in raw, "ar413_partial"
    )
    cards = []
    for line, arm in zip(lines, parse.calendar(group), strict=True):
        row = store.record(line, "ar413_line")
        rec, meta = parse.parse(row, arm, *proofs[arm["index"]])
        cards.append((rec, dict(**arm, **meta)))
    return cards


def _measure(root, pin, source):
    prior = root / "ar369-first"
    folder = root / CAPTURE
    first = bank._snapshot(prior), bank._snapshot(folder)
    require(
        first[0][1].keys() == OLD.keys()
        and first[1][1].keys() == {*GROUPS, "index.json"},
        "ar413_inventory",
    )
    index = store.locked(folder / "index.json", pin)
    files = _index(index)
    proofs = _past(root)
    rows, clocks = [], []
    for i, key in enumerate(GROUPS):
        for row, meta in _batch(i, store.locked(folder / key, files[key]), proofs):
            rows.append(row)
            clocks.append(meta)
    metrics = score.report(rows)
    require(
        first == (bank._snapshot(prior), bank._snapshot(folder))
        and store.locked(folder / "index.json", pin) == index,
        "ar413_change",
    )
    # Per-arm metadata are timing counts only. Keep positive and negative
    # margins and per-room publications in this synthetic-only receipt.
    return encode(
        dict(
            schema="ar413-analysis-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            independent_validation=False,
            production_authorized_by_report=False,
            clock_measured=True,
            hardware_measured=False,
            retrospective=True,
            input=pin,
            source=source,
            report=metrics,
            rows=rows,
            clocks=clocks,
        )
    )


def run(root, acquisition, verify=None):
    parent = store.private(root, folder=True)
    out = root / REPORT
    if verify is None:
        require(not os.path.lexists(out), "ar413_exists")
    else:
        stamp = bank._snapshot(out)
        require(stamp[1].keys() == {NAME}, "ar413_files")
        saved = store.locked(out / NAME, bank._pin(verify))
    source = _source()
    raw = _measure(root, bank._pin(acquisition), source)
    require(
        0 < len(raw) <= store.LIMIT
        and source == _source()
        and os.path.samestat(parent, store.private(root, folder=True)),
        "ar413_modified",
    )
    pin = sha(raw)
    if verify is None:
        store.store_new(root, out, {NAME: raw})
    else:
        require(
            saved == raw and pin == verify and stamp == bank._snapshot(out),
            "ar413_verify",
        )
    require(
        bank._snapshot(out)[1].keys() == {NAME}
        and store.locked(out / NAME, pin) == raw,
        "ar413_store",
    )
    return pin


class Parser(exp.Parser):
    def error(self, message):
        raise exp.Invalid("ar413_arguments")


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("acquisition")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--acquire", action="count", default=0)
    mode.add_argument("--verify", action="append")
    mask = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        [pin] = args.verify or [None]
        require(args.acquire == int(pin is None), "ar413_mode")
        print(run(args.root, args.acquisition, pin))
        return 0
    except (Exception, KeyboardInterrupt):
        print("AR413 experiment failed", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
