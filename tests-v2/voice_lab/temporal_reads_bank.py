"""HX927. All published intervals in paired synthetic HX869 streams.

The occurrence table preserves multiplicity across cuts, modes and arms.
Only the recognizers see a deduplicated inventory. Reopen the pinned source
waves instead of persisting a second copy of any PCM.
"""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import temporal_endpoint_compare as ep

PLAN = "556b58409fa472e2234b3f0d459ed961a651ee34345644cf69c65f41d2e77c9e"
ARMS = ("silent", "geometry", "budget")


def _source():
    names = (
        "TEMPORAL_READS.md",
        "temporal_reads_bank.py",
        "bridge_proof_inputs.py",
        "guard_takeover.py",
        "function_journey.py",
    )
    code = {**ep._origin(), **{k: exp.digest(exp.LAB / k) for k in names}}
    require(code[names[0]] == PLAN, "hx927_plan")
    return code


@dataclass(frozen=True, repr=False, slots=True)
class Bank:
    """Owned mutable tables. Seal binding() and recheck it at each handoff."""

    cases: dict
    positions: list
    deliveries: dict
    rows: list
    evidence: dict

    def manifest(self):
        """Order is part of the binding, including positions with no delivery."""
        return dict(
            schema="nexa-synthetic-hx927-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            waves=len(self.cases),
            positions=len(self.positions),
            publications=len(self.deliveries),
            unique_clips=len(self.rows),
            cases_sha256=sha(encode(list(self.cases.items()))),
            positions_sha256=sha(encode(self.positions)),
            deliveries_sha256=sha(encode(list(self.deliveries.items()))),
            rows_sha256=sha(encode(self.rows)),
            evidence=deepcopy(self.evidence),
        )

    def binding(self):
        return sha(encode(self.manifest()))


def _pcm(raw, start, end):
    ep.closing_inputs.unique(raw, start, end)
    require(end % 640 == 0 and end - start <= 112000, "hx927_cut")
    units = raw[2 * start : 2 * end]
    values = np.frombuffer(units, dtype="<i2").astype("<f4") / np.float32(32768)
    require(
        values.dtype.str == "<f4"
        and values.size == end - start
        and (values * np.float32(32768)).astype("<i2").tobytes() == units,
        "hx927_scale",
    )
    return sha(values.tobytes())


def _pair(data, cases, base, plan, split, count, arm):
    stem = f"{arm}-{split}-g{count}"
    results, costs = {}, {}
    scheduled = ep.receipts._schedule(plan, split, arm)[1]
    for order in ep.DIRECTIONS:
        run, ticks, costs[order] = ep._capture(
            *data[order], stem, split, arm, count, order == "inverse", plan, cases, base
        )
        require(
            list(run) == list(cases) == list(ticks) == list(scheduled)
            and encode(ticks) == encode(scheduled),
            "hx927_ticks",
        )
        results[order] = run
    trial, other = results["forward"], results["inverse"]
    stable = {k: ep.observation(e) for k, e in trial.items()}
    require(
        encode(stable) == encode({k: ep.observation(e) for k, e in other.items()}),
        "hx927_repeat",
    )
    counts = ep.scoring.report(cases, base, trial, scheduled)["all"]
    if arm == "silent":
        require(
            counts["changed"] == counts["pulsed"] == 0 and not counts["veto"],
            "hx927_silent",
        )
    return (
        results,
        scheduled,
        dict(
            observation=sha(encode(stable)),
            resources=costs,
            waves=counts["n"],
            publications=counts["trial"]["publications"],
            veto=counts["veto"],
        ),
    )


def _register(cases, waves, mode, arm, pair, ticks, positions, deliveries, sources):
    """Preserve all ordinals before collapsing equal PCM for ASR."""
    for key, case in cases.items():
        first = pair["forward"][key]
        last = pair["inverse"][key]
        refs = []
        for ordinal, (clip, other) in enumerate(
            zip(first["clips"], last["clips"], strict=True), 1
        ):
            start, end = clip["start"], clip["end"]
            digest = _pcm(waves[key], start, end)
            row = [digest, key, case["sha256"], case["samples"], start, end]
            previous = sources.setdefault(digest, row)
            require(previous[-1] - previous[-2] == end - start, "hx927_size")
            item = dict(
                id=key,
                mode=mode,
                arm=arm,
                ordinal=ordinal,
                wave_sha256=case["sha256"],
                digest=digest,
                clip=clip,
                inverse_shadow_ms=other["shadow_ms"],
            )
            ref = sha(encode(item))
            require(ref not in deliveries, "hx927_duplicate")
            deliveries[ref] = item
            refs.append(ref)
        positions.append(
            dict(
                id=key,
                mode=mode,
                arm=arm,
                tick=ticks[key],
                observation=sha(encode(ep.observation(first))),
                clips=refs,
            )
        )


def _catalog(root, data, plans, prepared, progress):
    cases_all, positions, deliveries, sources, proof = {}, [], {}, {}, {}
    require(
        list(dict(prepared.splits)) == list(ep.SPLITS)
        and len(prepared.splits) == len(ep.SPLITS),
        "hx927_split",
    )
    for split, snapshot in prepared.splits:
        doc = ep._json_input(json.loads, snapshot)
        require(
            type(doc) is list and len(doc) == 3 and all(type(v) is dict for v in doc),
            "hx927_input",
        )
        cases, baseline, digests = doc
        require(
            len(cases) == ep.SPLITS[split]
            and cases.keys().isdisjoint(cases_all)
            and list(cases) == list(digests)
            and baseline.keys() == {*ep.MODES, "original"},
            "hx927_split",
        )
        cases_all.update(cases)
        waves = ep._waveforms(root, split, cases, digests)
        for mode, count in ep.MODES.items():
            for arm in ARMS:
                stem = f"{arm}-{split}-g{count}"
                pair, ticks, proof[stem] = _pair(
                    data, cases, baseline[mode], plans[split], split, count, arm
                )
                _register(
                    cases, waves, mode, arm, pair, ticks, positions, deliveries, sources
                )
                if progress is not None:
                    try:
                        progress(stem, proof[stem]["publications"], len(sources))
                    except (OSError, ValueError, RuntimeError, TypeError):
                        raise Invalid("hx927_progress") from None
    require(
        len(positions) == len(cases_all) * len(ARMS) * len(ep.MODES)
        and len(deliveries) == sum(v["publications"] for v in proof.values())
        and 2 <= len(sources) <= 4608,
        "hx927_coverage",
    )
    return cases_all, positions, deliveries, list(sources.values()), proof


def prepare(root: Path, campaigns: dict, pins: dict, *, progress=None) -> Bank:
    """Require event parity except shadow_ms, retaining both measured clocks.

    ssl_guard.prepare also reopens the BA1 wave inventory at the final check.
    """
    try:
        require(
            isinstance(root, Path)
            and root.is_absolute()
            and root == exp.outside(root)
            and root.is_dir(),
            "hx927_root",
        )
    except OSError:
        raise Invalid("hx927_root") from None
    try:
        require(
            type(campaigns) is type(pins) is dict
            and all(
                type(k) is str and type(v) is str
                for d in (campaigns, pins)
                for k, v in d.items()
            )
            and (progress is None or callable(progress)),
            "hx927_parameters",
        )
        names, seals = campaigns.copy(), pins.copy()
        code = _source()
        data = ep._inventories(root, names, seals)
        known, plans, prior = ep._prior(root)
        prepared = ep.ssl_guard.prepare(root)
        cases, positions, deliveries, rows, proof = _catalog(
            root, data, plans, prepared, progress
        )
    except (OSError, json.JSONDecodeError, UnicodeError):
        raise Invalid("hx927_input") from None
    try:
        require(
            campaigns == names
            and pins == seals
            and code == _source()
            and prepared == ep.ssl_guard.prepare(root)
            and data == ep._inventories(root, names, seals)
            and all(
                p.resolve() == p and p.stat().st_nlink == 1 and exp.digest(p) == pin
                for p, pin in known.items()
            ),
            "hx927_drift",
        )
    except (OSError, json.JSONDecodeError, UnicodeError):
        raise Invalid("hx927_drift") from None
    return Bank(
        cases,
        positions,
        deliveries,
        rows,
        dict(
            source=code,
            campaigns=names,
            pins=seals,
            captures=proof,
            masks=ep.receipts._SOURCE,
            baseline=ep.ssl_guard._DONE,
            ks840=ep.SOURCE,
            ks849=ep.PRIOR,
            external_veto=prior,
        ),
    )
