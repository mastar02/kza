"""WK233-W. Whole-wave transfer to the sealed, synthetic WN4-V2 replicas.

Timing is measured for every group. Only direct requests earn timely credit.
Negations and cancellations also address Nexa, unlike quotations, rival names
and unnamed speech. The first crossing uses the SC2 sample clock. Extra runs
above the P12 gate are diagnostic. Each arm produces at most one observation.
"""

from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np

import adapt_grid as grid
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import wake_address_bank as held

HELD = "5db0ca33138475cf4d5f331b89fbb161df050dfd25bad006ff296ed2238ac098"
PRODUCER = "3dee23213f5716f84f08a25214fd53bde2636248"
ROLES = held.acoustic.ROLES
FAMILIES = held.acoustic.FAMILIES
PROFILES = held.acoustic.PROFILES


def _catalog(waves):
    require(type(waves) is tuple and len(waves) == 384, "wk233w_size")
    cases = {}
    for case, pcm in waves:
        require(
            type(case) is held.Case
            and type(case.voice) is int
            and case.voice in range(4)
            and case.role in ROLES
            and case.family in FAMILIES
            and case.profile in PROFILES
            and case.addressed is (case.role in ROLES[:3])
            and type(case.original_samples) is int
            and held.acoustic.LOW <= case.original_samples <= held.acoustic.HIGH
            and type(case.onset) is type(case.end) is int
            and 0 <= case.onset < case.end <= held.acoustic.SAMPLES
            and case.end - case.onset <= case.original_samples,
            "wk233w_case",
        )
        f, r, p = (
            FAMILIES.index(case.family),
            ROLES.index(case.role),
            PROFILES.index(case.profile),
        )
        require(
            case.key == sha(f"WN4-V/{case.voice}/{f}/{r}/{p}".encode())
            and case.key not in cases,
            "wk233w_key",
        )
        require(
            type(pcm) is bytes and len(pcm) == held.acoustic.SAMPLES * 2, "wk233w_pcm"
        )
        cases[case.key] = dict(**asdict(case), pcm_sha256=sha(pcm))
    require(sha(encode(list(cases))) == held.ORDER, "wk233w_order")
    require(len({c["pcm_sha256"] for c in cases.values()}) == 384, "wk233w_duplicate")
    return cases


def _pair(raw, observe, stream, head):
    # One P12 scan. Consecutive high scores form one run. Do not reset
    # either detector at the reference onset or after a premature hit.
    runs, high = 0, False

    def count(window):
        nonlocal runs, high
        score = head(window)
        above = score >= grid.wake.GATE_F32
        runs += int(above and not high)
        high = above
        return score

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
    pcm = np.frombuffer(samples.tobytes(), dtype=np.float32)
    return dict(**grid._pair(pcm, observe, stream, count), p12_gate_runs=runs)


def _group(keys, cases, first, rows):
    result = grid._group(keys, cases, first, rows)
    runs = [rows[k]["p12_gate_runs"] for k in keys]
    result["p12_gate_runs"] = dict(
        total=sum(runs),
        repeated_waves=sum(n > 1 for n in runs),
        extra=sum(max(0, n - 1) for n in runs),
    )
    baseline = grid._states(keys, "p12", cases, first)
    for arm in grid.ARMS:
        now = grid._states(keys, arm, cases, first)
        gained = now["timely"] - baseline["timely"]
        lost = baseline["timely"] - now["timely"]
        earlier = {
            k for k in now["any"] & baseline["any"] if first[k][arm] < first[k]["p12"]
        }
        result[arm].update(
            timely_from_missing=len(gained - baseline["any"]),
            timely_from_premature=len(gained & baseline["premature"]),
            timely_from_late=len(gained & baseline["late"]),
            timely_to_missing=len(lost - now["any"]),
            timely_to_premature=len(lost & now["premature"]),
            timely_to_late=len(lost & now["late"]),
            unsafe_advance=sum(
                k in now["premature"] or not cases[k]["addressed"] for k in earlier
            ),
        )
    return result


def _blockers(groups, arm):
    direct = groups["direct"][arm]
    all_rows = groups["all"][arm]
    checks = dict(
        no_direct_gain=direct["timely_gained"] <= direct["timely_lost"],
        lost_timely_direct=direct["timely_lost"],
        new_unaddressed=groups["unaddressed"][arm]["any_added"],
        new_premature=all_rows["premature_added"],
        new_late=all_rows["late_added"],
        unsafe_advance=all_rows["unsafe_advance"],
    )
    return [name for name, triggered in checks.items() if triggered]


def _summarize(cases, rows):
    require(rows.keys() == cases.keys(), "wk233w_rows")
    first = {k: grid._crossings(rows[k]) for k in cases}
    evidence = hashlib.sha256()
    for k, case in cases.items():
        evidence.update(encode([k, case["pcm_sha256"], rows[k]]))

    def panel(test):
        return _group([k for k, c in cases.items() if test(c)], cases, first, rows)

    def by(field, levels, *, requests=False):
        return {
            str(level): panel(
                lambda c: c[field] == level and (not requests or c["role"] == "direct")
            )
            for level in levels
        }

    groups = dict(
        all=panel(lambda _: True),
        **by("role", ROLES),
        addressed=panel(lambda c: c["addressed"]),
        directed_veto=panel(lambda c: c["role"] in ("negated", "cancel")),
        unaddressed=panel(lambda c: not c["addressed"]),
        above_eight_seconds=panel(lambda c: c["original_samples"] > 128_000),
        within_eight_seconds=panel(lambda c: c["original_samples"] <= 128_000),
        off_request=panel(lambda c: c["role"] == "direct" and c["family"] == "off"),
    )
    return dict(
        schema="nexa-synthetic-wk233-held-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        bank=dict(manifest_sha256=HELD, producer=PRODUCER, order_sha256=held.ORDER),
        cases=len(cases),
        results_sha256=evidence.hexdigest(),
        groups=groups,
        by_family=by("family", FAMILIES),
        by_direct_family=by("family", FAMILIES, requests=True),
        by_profile=by("profile", PROFILES),
        by_voice=by("voice", range(4)),
        blockers={arm: _blockers(groups, arm) for arm in grid.ARMS[1:]},
    )


def evaluate(root: Path, observe, reverse: bool) -> dict:
    """Score the entire held grid. Only the traversal of whole waves may change."""
    require(type(reverse) is bool and callable(observe), "wk233w_arguments")
    require(
        (grid.HZ, grid.FRAME, grid.PAST, grid.FUTURE, grid.TAIL, grid.wake.fit.WINDOW)
        == (16000, 1280, 5, 15, 12800, 12)
        and grid.wake.GATE_F32 == float(np.float32(0.9))
        and (held.acoustic.HZ, held.acoustic.FRAME) == (grid.HZ, grid.FRAME),
        "wk233w_contract",
    )
    try:
        require(
            isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
            "wk233w_root",
        )
        waves = held.verified(root, HELD, PRODUCER)
        cases = _catalog(waves)
        assets = root / "assets"
        fixed = grid.wake.fixed_inputs(assets, False)
        paths = fixed[0]
        stream = grid.wake.Stream(paths)
        head = grid.wake.detector(paths[grid.wake.REFERENCE])
        rows = {}
        for case, raw in reversed(waves) if reverse else waves:
            rows[case.key] = _pair(raw, observe, stream, head)
        # Release the first 300 MiB before rebuilding the two replicas.
        del waves
        require(
            _catalog(held.verified(root, HELD, PRODUCER)) == cases
            and grid.wake.fixed_inputs(assets, False) == fixed,
            "wk233w_changed",
        )
        return _summarize(cases, rows)
    except Invalid:
        raise
    except Exception:
        raise Invalid("wk233w_failed") from None
