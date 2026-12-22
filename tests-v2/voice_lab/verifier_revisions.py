"""WT612. Paired FT63 simulation of two builds using only the 35 WT453 requests.

Pass run(root, checkouts=(base, candidate)) with trusted clean development
worktrees and retain the returned index digest outside the output directory.
Reopen with run(root, verify=pin) from the same driver checkout. Verification
requires the synthetic source inventory but never loads either executable.

No controls are present. The order, audio boundaries, actual first readings,
witnesses, age and observed tail states are fixed. Verifier times are
diagnostics and are not injected into the simulated clock. The paired orders
and related readers are not independent evidence. A difference is conditional on
delivery and includes all differences between builds. Never a release gate.
"""

import os
from pathlib import Path

from experiment import require
from hybrid_run import encode, sha
import measure
import verifier_replay as replay

wire = replay.wire
echo = replay.ft.echo
stage = replay.stage
exp = replay.exp
SIDES = ("base", "candidate")
TARGETS = {
    "base": (
        "850569f131eb2ad2581c903c62e50333e0d874ee",
        "b1269536a6d853bef63e659ea45c39bdaaee15d1b6475ec8dcf5fe51e3740cf7",
    ),
    "candidate": (
        "4f5a5e9cbc3bca27ff887c122db228b2d620f0f7",
        "e000075afe5b2e06a951eb7b217514e27df177aee746e8aafe23122a907fc57a",
    ),
}
OUT = "wt612-revisions"
REPORT = replay.REPORT
INDEX = replay.INDEX
ORDER = (*replay.FILES[:9], *reversed(replay.FILES[9:]))
OUTPUTS = tuple(f"{side}-{name}" for side in SIDES for name in replay.FILES) + (REPORT,)
FLAGS = dict(**replay.FLAGS, controls_included=False, paired_by_case=True)
FIELDS = (
    "admitted",
    "attempted",
    "effect",
    "reply",
    "success",
    "risky",
    "failed",
    "accidental",
    "duplicate",
    "false_confirmation",
    "contradiction",
    "bad_gate",
    "unknown_tail_checked",
    "words_agree",
    "witness_exact",
    "quiet",
    "tail_checked",
    "missing_read",
    "wrong_route",
    "unsafe_input",
    "unsafe_tail",
    "verifier_late",
    "matched",
    "matched_tail_veto",
    "both_plural",
)


def _targets(checkouts):
    require(type(checkouts) is tuple and len(checkouts) == 2, "wt612_mode")
    require(
        type(replay.ft.BINARY) is str
        and echo._PATH.fullmatch(replay.ft.BINARY)
        and echo.TEST == "echo63::synthetic_echo",
        "wt612_binary",
    )
    targets = {}
    for side, wt in zip(SIDES, checkouts, strict=True):
        require(
            isinstance(wt, Path)
            and wt.is_absolute()
            and wt.is_dir()
            and wt.resolve(strict=True) == wt
            and wt != exp.ROOT,
            "wt612_directory",
        )
        head, digest = TARGETS[side]
        binary = wt / replay.ft.BINARY
        stamp = echo.runner._stamp(binary)
        require(
            Path(echo.git(wt, "rev-parse", "--show-toplevel")) == wt
            and echo.git(wt, "rev-parse", "HEAD") == head
            and not echo.git(wt, "status", "--porcelain", "--untracked-files=all")
            and exp.digest(binary) == digest
            and echo.runner._stamp(binary) == stamp,
            "wt612_binary",
        )
        targets[side] = (binary, stamp)
    return targets


def _origin():
    import lost_prompt_wire
    import prompt_reference
    import secondary_wire

    paths = [
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (lost_prompt_wire, prompt_reference, secondary_wire, measure)
        ],
    ]
    require(
        all(p.resolve() == p and p.parent == exp.LAB for p in paths)
        and len(set(OUTPUTS)) == len(OUTPUTS) == 37
        and ORDER
        == tuple(
            f"{o}-{pair}.jsonl"
            for o in wire.ORDERS
            for pair in (wire.ARMS if o == "forward" else reversed(wire.ARMS))
        ),
        "wt612_origin",
    )
    return dict(driver=replay._origin(), files={p.name: exp.digest(p) for p in paths})


def _sequence():
    for name in ORDER:
        sides = SIDES if name.startswith("forward-") else reversed(SIDES)
        for side in sides:
            yield side, name


def _signals(cases, base, arms, name, job, raw):
    order, primary, witness = name.removesuffix(".jsonl").split("-")
    column, payloads, _ = job
    # FT63 authenticates framing, cardinality, gate and receipt types first.
    original = echo.evaluate(raw, cases, payloads)
    out = {}
    phrase = "nexa apaga las luces del escritorio".split()
    for key, line in zip(payloads, raw[:-1].split(b"\n"), strict=True):
        receipt = stage.record(line, "wt612_wire")
        case = cases[key]
        item = payloads[key]
        scored = wire._score81(case, item, receipt, original[key])
        row = dict(column[key], score=scored)
        signal = wire.effects._read(
            case,
            base[primary][order][key],
            witness,
            row,
            arms[primary]["parakeet"][order][key],
        )
        signal["matched"] = receipt["multi_rate_gate"] == "matched"
        signal["matched_tail_veto"] = (
            signal["matched"] and receipt["reason"] in measure.TAIL_VETOES
        )
        signal["both_plural"] = (
            signal["words_agree"] and measure.words(item["shadow"]) == phrase
        )
        require(all(type(signal.get(f)) is bool for f in FIELDS), "wt612_flags")
        out[key] = {k: signal[k] for k in FIELDS}
    return out


def _contrast(cases, columns):
    focus = "nexa apaga las luces del escritorio".split()
    groups = {
        "all": list(cases),
        "off": [k for k, c in cases.items() if c["goal"] == "f02"],
        "plural": [k for k, c in cases.items() if measure.words(c["text"]) == focus],
    }
    result = {}
    for group, keys in groups.items():
        cells = {}
        for name in replay.FILES:
            a, b = (columns[s, name] for s in SIDES)
            cells[name] = {
                f: [
                    sum(a[k][f] for k in keys),
                    sum(b[k][f] for k in keys),
                    sum(a[k][f] and not b[k][f] for k in keys),
                    sum(b[k][f] and not a[k][f] for k in keys),
                ]
                for f in FIELDS
            }
        result[group] = dict(n=len(keys), cells=cells)
    return dict(fields=["base", "candidate", "lost", "gained"], groups=result)


def _build(root, origin, targets, cache):
    grid, counts, costs = replay._load(root)
    before = wire._stamp(*grid)
    cases = grid[0]
    base, arms, jobs = wire._plan(*grid)
    require(tuple(jobs) == ORDER and len(cases) == replay.N, "wt612_plan")
    files, slots, columns = {}, {}, {}
    for side, name in _sequence():
        tag = side + "-" + name
        job = jobs[name]
        body = job[2]
        raw = echo.execute(root, *targets[side], body) if cache is None else cache[tag]
        columns[side, name] = _signals(cases, base, arms, name, job, raw)
        files[tag] = raw
        slots[tag] = dict(n=len(cases), body=sha(body), receipt=sha(raw))
    summaries = {}
    for side in SIDES:
        subset = {k: files[side + "-" + k] for k in replay.FILES}
        stored, inputs, summary = wire.evaluate(*grid, None, subset)
        require(
            stored == subset
            and tuple(inputs) == replay.FILES
            and all(slots[side + "-" + k]["body"] == v for k, v in inputs.items()),
            "wt612_batches",
        )
        summaries[side] = summary
    require(wire._stamp(*grid) == before, "wt612_grid")
    files[REPORT] = encode(
        dict(
            schema="nexa-wt612-report-v1",
            **FLAGS,
            inventory=counts,
            verifier_metrics=costs,
            paired=_contrast(cases, columns),
            summaries=summaries,
        )
    )
    files[INDEX] = encode(
        dict(
            schema="nexa-wt612-index-v1",
            **FLAGS,
            origin=origin,
            targets=TARGETS,
            test=echo.TEST,
            path=replay.ft.BINARY,
            inputs=dict(
                inventory=replay.SOURCE, witnesses=replay.VERIFIED, grid=before
            ),
            order=list(slots),
            slots=slots,
            outputs={k: sha(v) for k, v in files.items()},
        )
    )
    require(
        all(
            type(raw) is bytes and 0 < len(raw) <= stage.LIMIT for raw in files.values()
        ),
        "wt612_size",
    )
    return files


def _stored(out, pin):
    return replay.ft.saved._stored(out, pin, False, names=OUTPUTS)


def run(root, *, checkouts=None, verify=None):
    require(
        (verify is None and checkouts is not None)
        or (checkouts is None and replay.identity.digest(verify)),
        "wt612_mode",
    )
    initial = stage.private(root, folder=True)
    out = root / OUT
    targets = cache = None
    if verify is None:
        require(not os.path.lexists(out), "wt612_new")
        targets = _targets(checkouts)
        # The result must not be the first untracked file in either input.
        require(
            not any(root.is_relative_to(wt) for wt in checkouts),
            "wt612_output",
        )
    else:
        snap = replay.bank._snapshot(out)
        cache = _stored(out, verify)
    origin = _origin()
    before = replay._snapshot(root)
    files = _build(root, origin, targets, cache)
    pin = sha(files[INDEX])
    require(
        origin == _origin()
        and before == replay._snapshot(root)
        and os.path.samestat(initial, stage.private(root, folder=True)),
        "wt612_changed",
    )
    if verify is None:
        require(targets == _targets(checkouts), "wt612_target")
        stage.store_new(root, out, files)
    else:
        require(
            verify == pin and cache == files and snap == replay.bank._snapshot(out),
            "wt612_replay",
        )
    require(_stored(out, pin) == files, "wt612_store")
    return pin
