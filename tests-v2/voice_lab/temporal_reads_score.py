"""HX939. One synthetic HX904 traversal over the HX927 campaign.

The caller verifies the source, reads, FT63 scripts, executable and receipts.
A position is a wave in one mode and arm, including complete silence. Groups
overlap. Only splits sum to total. Experiments use a fresh simulated house per
publication. A positive BA14 screen neither proves agreement nor authorizes
anything. No trigger source is inferred from the clip kind.
"""

from collections import Counter
import re

from experiment import Invalid, require
from journey_identity import digest
import temporal_endpoint_score as endpoint
import temporal_reads_bank as source
import temporal_reads_scripts as scripts
from temporal_reads_verdict import verdict
from voice_design_capture import BAD
from wake_evidence import _coverage

_COLUMNS = ("parakeet", "nano")
_READERS = ("wla", *_COLUMNS)
_CAPTURE = frozenset(
    "unnamed_pulse unnamed_detection unnamed_selection control_publication lost_clip "
    "displaced competitor duplicate detected_decreased selected_decreased".split()
)


def _ordered(data, keys):
    return type(data) is dict and list(data) == keys and all(map(digest, data))


def _schedule(bank, reasons, literals, outcomes):
    refs = [ref for ref, _ in scripts._positions(bank)]
    require(
        _ordered(bank.deliveries, refs)
        and _ordered(reasons, refs)
        and _ordered(literals, refs)
        and type(outcomes) is dict
        and outcomes.keys() == set(_COLUMNS)
        and all(type(k) is str for k in outcomes)
        and Counter(c["split"] for c in bank.cases.values()) == source.ep.SPLITS,
        "hx939_inventory",
    )
    plans = {name: [] for name in _COLUMNS}
    same = {}
    for ref, item in bank.deliveries.items():
        clip = item["clip"]
        size = scripts.hx._clip(bank.cases[item["id"]], clip)
        whole = size % scripts.FRAME == 0
        short = size < scripts.hx.wk._TRIGGER_MS * 16
        unsupported = clip["kind"] == 5 and not whole
        reason = "short_clock" if short else "nano_length" if unsupported else None
        require(
            type(reasons[ref]) is type(reason) and reasons[ref] == reason,
            "hx939_reason",
        )
        flags = literals[ref]
        require(
            type(flags) is dict
            and flags.keys() == set(_READERS)
            and all(type(k) is str for k in flags)
            and type(flags["wla"]) is bool
            and flags["parakeet"] is (scripts.literal(clip["shadow"]) is not None)
            and (type(flags["nano"]) is bool if whole else flags["nano"] is None),
            "hx939_literal",
        )
        observed = flags["wla"], flags["nano"]
        require(same.setdefault(item["digest"], observed) == observed, "hx939_pcm")
        if not short:
            plans["parakeet"].append(ref)
            if not unsupported:
                plans["nano"].append(ref)
    for name, keys in plans.items():
        pair = outcomes[name]
        require(
            type(pair) is tuple
            and len(pair) == 2
            and all(_ordered(by_ref, keys) for by_ref in pair),
            "hx939_order",
        )


def _column(case, refs, clips, pair, full):
    scores, rows = ({k: data[k] for k in refs if k in data} for data in pair)
    result = verdict(case, refs, scores, rows)
    for k, clip in zip(refs, clips, strict=True):
        if k in scores:
            require(
                scores[k]["multi_rate"] is (clip["kind"] == 5)
                and scores[k]["unsafe_input"]
                is (not clip["solo"] or clip["leading_speech_cut"])
                and rows[k]["command_tail"] == clip["command_tail"],
                "hx939_clip",
            )
    return dict(
        result, full_hit=full and result["hit"], full_success=full and result["success"]
    )


def _position(bank, p, reasons, literals, outcomes):
    case, refs = bank.cases[p["id"]], p["clips"]
    clips = [bank.deliveries[k]["clip"] for k in refs]
    pcm = [bank.deliveries[k]["digest"] for k in refs]
    event = {"clips": clips}
    full = bool(refs) and _coverage(case, event)["full"]
    literal = {}
    for reader in _READERS:
        flags = [literals[k][reader] for k in refs]
        if reader == "parakeet":
            flags = [
                f if c["kind"] == 5 else None for f, c in zip(flags, clips, strict=True)
            ]
        literal[reader] = dict(
            available=sum(f is not None for f in flags),
            positive=sum(f is True for f in flags),
            first_available=bool(flags and flags[0] is not None),
            first=bool(flags and flags[0]),
            any=any(flags),
        )
    row = dict(
        n=1,
        pulsed=p["tick"] is not None,
        published=bool(refs),
        publications=len(refs),
        full=full,
        cut=bool(refs) and clips[0]["leading_speech_cut"],
        short_clock=sum(reasons[k] == "short_clock" for k in refs),
        nano_length=sum(reasons[k] == "nano_length" for k in refs),
        literal=literal,
    )
    for name in _COLUMNS:
        row[name] = _column(case, refs, clips, outcomes[name], full)
    return row, endpoint.gt._keys(event), pcm


def _compare(a, b, both, same):
    delta = {}
    for field in (
        "hit",
        "success",
        "full_success",
        "admitted",
        "denied",
        "exposure",
        "risk",
    ):
        delta[field + "_gained"] = b[field] and not a[field]
        delta[field + "_lost"] = a[field] and not b[field]
    for side in ("success_gained", "success_lost"):
        delta[side + "_absent"] = delta[side] and not both
        delta[side + "_changed_pcm"] = delta[side] and both and not same
        delta[side + "_same_pcm"] = delta[side] and both and same
    # No cancellation across waves, and an existing trial risk stays visible.
    debit = {
        k: delta[k]
        for k in ("hit_lost", "success_lost", "full_success_lost", "exposure_gained")
    }
    debit.update(
        {k: b[k] for k in ("risk", "duplicate", "multiple_actions", "accidental")}
    )
    return dict(delta, veto={k: 1 for k, v in debit.items() if v})


def _paired(control, left, right):
    a, prior, old = left
    b, trial, new = right
    change = endpoint._delta(prior, trial)
    both, same = bool(old and new), old == new
    gained, lost = not old and bool(new), bool(old) and not new
    delta = dict(
        **change,
        gained=gained,
        lost=lost,
        both=both,
        neither=not old and not new,
        gained_full=gained and b["full"],
        full_gained=b["full"] and not a["full"],
        full_lost=a["full"] and not b["full"],
        pcm_changed=both and not same,
        first_pcm_changed=both and old[0] != new[0],
        metadata_only=same and change["clip_changed"],
        control_publication=control and change["added_clips"] > 0,
        lost_clip=change["lost_clips"] > 0,
        control_gained=control and gained,
        control_lost=control and lost,
        control_added_clips=change["added_clips"] if control else 0,
        control_lost_clips=change["lost_clips"] if control else 0,
    )
    for name in _COLUMNS:
        delta[name] = _compare(a[name], b[name], both, same)
    return delta


def _add(total, row):
    for name, value in row.items():
        if type(value) is dict:
            _add(total.setdefault(name, {}), value)
        else:
            total[name] = total.get(name, 0) + int(value)


def _zero(row):
    return {
        k: {} if k == "veto" else _zero(v) if type(v) is dict else 0
        for k, v in row.items()
    }


def _proof(captures, mode, arm, split, panel):
    record = captures[f"{arm}-{split}-g{source.ep.MODES[mode]}"]
    all_rows = panel["all"]
    veto = record["veto"]
    require(
        type(record["waves"]) is type(record["publications"]) is int
        and record["waves"] == all_rows["n"]
        and record["publications"] == all_rows["publications"]
        and type(veto) is dict
        and veto.keys() <= _CAPTURE
        and all(
            type(k) is str and type(n) is int and 0 < n <= record["waves"]
            for k, n in veto.items()
        )
        and (arm != "silent" or not veto),
        "hx939_capture",
    )
    if arm != "silent":
        # HX927 established that silent preserves the original clips. Only
        # these capture vetoes can be reconciled here without detector traces.
        pair = all_rows["vs_silent"]
        fields = (
            "control_publication",
            "lost_clip",
            "displaced",
            "competitor",
            "duplicate",
        )
        require(
            veto.get("unnamed_pulse", 0) == panel["unnamed"]["pulsed"]
            and veto.get("unnamed_detection", 0) <= panel["unnamed"]["n"]
            and veto.get("unnamed_selection", 0) <= panel["unnamed"]["n"]
            and all(veto.get(k, 0) == pair[k] for k in fields),
            "hx939_veto",
        )
    return veto.copy()


def _panels(bank, reasons, literals, outcomes):
    reports = {mode: {arm: {} for arm in source.ARMS} for mode in source.ep.MODES}
    groups = {k: endpoint._groups(k, c) for k, c in bank.cases.items()}
    silent = {}
    for p in bank.positions:
        k, arm, mode = p["id"], p["arm"], p["mode"]
        row = _position(bank, p, reasons, literals, outcomes)
        if arm == "silent":
            silent[k] = row
        else:
            row[0]["vs_silent"] = _paired(not bank.cases[k]["request"], silent[k], row)
        panel = reports[mode][arm].setdefault(bank.cases[k]["split"], {})
        for group in groups[k]:
            _add(panel.setdefault(group, {}), row[0])
    captures = bank.evidence["captures"]
    require(
        type(captures) is dict
        and len(captures)
        == len(source.ep.SPLITS) * len(source.ep.MODES) * len(source.ARMS),
        "hx939_capture",
    )
    veto = {}
    for mode, arms in reports.items():
        veto[mode] = {}
        for arm, by_split in arms.items():
            counts = {}
            for split, panel in by_split.items():
                for g in endpoint._GROUPS:
                    if g not in panel:
                        panel[g] = _zero(panel["all"])
                counts[split] = _proof(captures, mode, arm, split, panel)
            by_split["total"] = source.ep._sum(list(by_split.values()))
            counts["total"] = source.ep._sum([dict(veto=v) for v in counts.values()])[
                "veto"
            ]
            veto[mode][arm] = counts
    return reports, veto


def report(bank, reasons, literals, outcomes):
    """One direction only. Preserve earlier acquisition and detector vetoes.

    In reports[mode][arm][split][group], literal counts positive and available
    occurrences (even excluded ones), plus waves with a positive first or any
    clip. A kind-1 clip has no Parakeet reading. Nano can be read independently
    even when the simulated route does not use it. full is the first interval
    spanning the reference. full_hit and full_success also require that span.

    vs_silent uses HX859 clip identity including metadata except shadow_ms.
    Compare PCM as the ordered digest sequence with multiplicity. Success
    gains and losses split into one arm absent, both published with the same
    sequence or both with different sequences. Duplicate in vs_silent counts
    added publications; inside a reader it means repeated device evidence.
    """
    try:
        _schedule(bank, reasons, literals, outcomes)
        prior = bank.evidence["external_veto"]
        require(
            type(prior) is list
            and prior
            and all(
                type(k) is str and re.fullmatch("[a-z][a-z0-9_]*", k) for k in prior
            ),
            "hx939_external",
        )
        reports, captures = _panels(bank, reasons, literals, outcomes)
        # Reuse HX885's coverage threshold, including its strict F02 slice.
        gates = {}
        for mode in source.ep.MODES:
            total = reports[mode]["budget"]["total"]
            gates[mode] = {
                "budget": {
                    "total": {
                        k: dict(
                            total[k]["vs_silent"],
                            veto=captures[mode]["budget"]["total"],
                        )
                        for k in ("all", "requests", "f02")
                    }
                }
            }
        return dict(
            synthetic_only=True,
            production_authorized_by_report=False,
            reports=reports,
            capture_veto=captures,
            external_veto=prior.copy(),
            budget_veto=source.ep._gates(gates),
        )
    except BAD:
        raise Invalid("hx939_input") from None
