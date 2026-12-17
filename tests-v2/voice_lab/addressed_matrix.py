"""BA15-M. Run only the sealed TR1 simulator or verify an existing matrix.

The caller authenticates the BA15 acquisition, two capture passes, decoder
inputs, source metadata and earlier blockers. Each house condition keeps
its own 1,152 waves. Per-candidate blockers compare to current, never to
the other candidate. The global veto includes the preceding stages.
"""

import os
import re
import subprocess
import sys

import addressed_consistency as repeat
import addressed_effects as effects
import bridge_proof_inputs as capture
import live_matrix as base
import profile_execute as executor
import profile_stage as stage
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha
from ma1_score import ERRORS
from rebind_reads import same

ARMS = base.ARMS
CANDIDATES = ("observe", "veto")
PRIMARY = ("on_off", "silent")
REPORT = base.REPORT
HEX = re.compile("[a-f0-9]{64}")
CODE = re.compile("[a-z0-9]+(?:_[a-z0-9]+)*")


def order():
    """Move the primary condition first, mirror all 36 combinations."""
    forward = [key[1:] for key in base.order() if key[0] == "forward"]
    forward.sort(key=lambda key: key[:2] != PRIMARY)
    require(
        forward[:3] == [(*PRIMARY, a) for a in ARMS]
        and tuple(ARMS) == ("current", *CANDIDATES),
        "ba15m_order",
    )
    return [("forward", *k) for k in forward] + [
        ("reverse", *k) for k in reversed(forward)
    ]


def _codes(values):
    return (
        type(values) is list
        and all(type(k) is str and CODE.fullmatch(k) for k in values)
        and values == sorted(set(values))
    )


def _columns(batch):
    """Preflight every synthetic binding before launching the first replay."""
    require(type(batch) is tuple and len(batch) == 3, "ba15m_batch")
    cases, events, reads = batch
    effects._groups(cases)
    for table in (events, reads):
        require(type(table) is dict and table.keys() == set(ARMS), "ba15m_arms")
    columns = {}
    for arm in ARMS:
        stream, rows = events[arm], reads[arm]
        require(
            type(stream) is dict
            and type(rows) is list
            and all(k == e["id"] and len(e["clips"]) <= 1 for k, e in stream.items()),
            "ba15m_stream",
        )
        capture.validate_events(stream, cases)
        # BA14 adapts one legacy clock. Here the supplied clock must already
        # be the correct one. Never substitute it in a signed BA15 column.
        require(same(base._column(rows, stream), rows), "ba15m_column_clock")
        body = base._content(rows)
        repeat._column(body)
        columns[arm] = body
    return columns


def _stage(folder, columns, brain, commit):
    grid = order()
    inputs, outputs = base._files(grid)
    for arm, body in columns.items():
        publish(folder / inputs[arm], body)
    seals = {}
    for index, key in enumerate(grid, 1):
        _, initial, mode, arm = key
        src, dest = folder / inputs[arm], folder / outputs[key]
        require(
            stage.locked(src) == columns[arm] and not os.path.lexists(dest),
            "ba15m_target",
        )
        base._brain(brain, commit)
        executor.trial(brain, src, dest, initial, mode)
        require(stage.locked(src) == columns[arm], "ba15m_changed")
        raw = stage.locked(dest)
        repeat.checked(columns[arm], raw, initial, mode)
        seals[dest.name] = sha(raw)
        if index % 12 == 0:
            print("ba15_mock", index, file=sys.stderr, flush=True)
    base._brain(brain, commit)
    return seals


def _score(batch, rows, initial, mode, blocks):
    table = effects.summarize(*batch, rows, initial=initial, profile=mode)
    require(
        table["schema"] == "nexa-synthetic-addressed-effects-v1"
        and table["initial"] == initial
        and table["profile"] == mode
        and table["waves"] == 1152
        and table["synthetic_only"] is True
        and all(
            table[k] is False
            for k in (
                "independent_validation",
                "production_authorized_by_report",
                "physical_actions_measured",
                "internal_checks_measured",
            )
        ),
        "ba15m_scope",
    )
    for arm in CANDIDATES:
        reasons = table["paired"][arm + "_vs_current"]["blocked_by"]
        require(_codes(reasons), "ba15m_blockers")
        # The paired scorer detects individual losses even when the total
        # improves. Check its two aggregate progress gates independently.
        for group, n in (("requests", 192), ("local_off", 64)):
            old, new = (table["arms"][a][group] for a in ("current", arm))
            require(
                all(
                    part["n"] == n
                    and type(part["first_full_hit"]) is int
                    and 0 <= part["first_full_hit"] <= n
                    for part in (old, new)
                )
                and (
                    ("no_full_gain_" + group in reasons)
                    == (new["first_full_hit"] <= old["first_full_hit"])
                ),
                "ba15m_progress",
            )
        blocks[arm].update(reasons)
    return table


def _compare(batch, columns, folder, outputs, seals):
    repeated, results = {}, {}
    divergent = 0
    blocks = {a: set() for a in CANDIDATES}
    conditions = dict.fromkeys((i, m) for _, i, m, _ in outputs)
    require(len(conditions) == 12, "ba15m_conditions")
    for initial, mode in conditions:
        timings = {}
        rows = {p: {} for p in base.PASSES}
        affected = set()
        for arm, body in columns.items():
            pair = []
            for label in base.PASSES:
                name = outputs[label, initial, mode, arm]
                raw = stage.locked(folder / name, seals[name])
                pair.append(raw)
                rows[label][arm] = repeat.checked(body, raw, initial, mode)
            times = repeat.compare(body, *pair, initial, mode)
            divergent += times["divergent"]
            if times["divergent"]:
                affected.update(CANDIDATES if arm == "current" else (arm,))
            timings[arm] = times
        repeated.setdefault(initial, {})[mode] = timings
        for arm in affected:
            blocks[arm].add("repeat_receipt")
        measurements = {
            label: _score(batch, rows[label], initial, mode, blocks)
            for label in base.PASSES
        }
        if not same(measurements["forward"], measurements["reverse"]):
            # If no semantic receipt changed, a nondeterministic score
            # casts doubt on both contrasts. Keep both output tables.
            for arm in affected or CANDIDATES:
                blocks[arm].add("repeat_score")
        elif not affected:
            measurements["reverse"] = None
        results.setdefault(initial, {})[mode] = measurements
    return dict(
        repeated=repeated,
        divergent=divergent,
        measurements=results,
        reverse_null_means_identical=True,
        blocked_by_candidate={a: sorted(b) for a, b in blocks.items()},
        blocked_by=sorted(set.union(*blocks.values())),
    )


def _inspect(folder, batch, columns, version, seals, source, prior, *, replay):
    inputs, outputs = base._files(order())
    names = set(inputs.values()) | set(outputs.values())
    expected = names | {REPORT} if replay else names
    require(
        len(names) == 75
        and type(seals) is dict
        and seals.keys() == set(outputs.values())
        and all(type(s) is str and HEX.fullmatch(s) for s in seals.values())
        and {p.name for p in folder.iterdir()} == expected,
        "ba15m_files",
    )
    pins = {}
    for arm, name in inputs.items():
        body = stage.locked(folder / name)
        require(body == columns[arm], "ba15m_column")
        pins[name] = sha(body)
    outcome = _compare(batch, columns, folder, outputs, seals)
    data = encode(
        dict(
            schema="nexa-synthetic-addressed-matrix-v1",
            suite="ba15",
            version=version,
            brain=base.BRAIN[version],
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            source=source,
            prior_blockers=prior,
            input_sha256=pins,
            output_sha256=seals,
            schedule=list(outputs.values()),
            outcome=outcome,
            blockers=sorted(set(prior) | set(outcome["blocked_by"])),
        )
    )
    require(len(data) < stage.LIMIT, "ba15m_size")
    # Recheck early files after the last condition has finished. Otherwise
    # a late edit could leave a valid index beside unreplayable evidence.
    require({p.name for p in folder.iterdir()} == expected, "ba15m_files")
    for name, pin in (pins | seals).items():
        stage.locked(folder / name, pin)
    return data


def run(root, version, batch, source, prior, *, brain=None, verify=None):
    """Return the index SHA. A verification never launches a worker."""
    require(
        type(version) is str
        and version in base.BRAIN
        and (brain is None) != (verify is None),
        "ba15m_mode",
    )
    require(
        type(source) is dict and source and _codes(prior),
        "ba15m_source",
    )
    try:
        stage.private(root, folder=True)
        out = root / f"ba15-house-{version}"
        commit = base.BRAIN[version]
        provenance = encode([source, prior])
        if brain is not None:
            require(not os.path.lexists(out), "ba15m_existing")
            base._brain(brain, commit)
            columns = _columns(batch)
            with stage.pending(root, out) as folder:
                seals = _stage(folder, columns, brain, commit)
                data = _inspect(
                    folder, batch, columns, version, seals, source, prior, replay=False
                )
                require(encode([source, prior]) == provenance, "ba15m_changed")
                publish(folder / REPORT, data)
                require(stage.locked(folder / REPORT) == data, "ba15m_write")
        else:
            require(type(verify) is str and HEX.fullmatch(verify), "ba15m_seal")
            stage.private(out, folder=True)
            previous = stage.locked(out / REPORT, verify)
            stored = stage.record(previous, "ba15m_index")
            require(
                encode([stored["source"], stored["prior_blockers"]]) == provenance,
                "ba15m_provenance",
            )
            columns = _columns(batch)
            data = _inspect(
                out,
                batch,
                columns,
                version,
                stored["output_sha256"],
                source,
                prior,
                replay=True,
            )
            require(
                previous == data and encode([source, prior]) == provenance,
                "ba15m_replay",
            )
        require(stage.locked(out / REPORT) == data, "ba15m_write")
        return sha(data)
    except Invalid:
        raise
    except (*ERRORS, subprocess.SubprocessError):
        raise Invalid("ba15m_evidence") from None
