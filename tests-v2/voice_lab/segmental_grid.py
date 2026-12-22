"""WK264-E. First crossings on complete synthetic HF2 and WN4-V2 waves."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

import adapt_eval as sc2
import adapt_grid as grid
import adapt_score
import experiment as exp
from experiment import Invalid, require
import fresh_run as hf2
import fresh_score
from hybrid_run import encode, sha
import temporal_held as wn4
import wake_contrast as wake

CANDIDATES = ("segmental", "union")
ARMS = ("p12", *CANDIDATES)


def _observe(raw, observe, *, original=None):
    """Independent immutable storage. No reference, anchor or partial tail."""
    require(
        type(raw) is bytes and raw and len(raw) % (2 * grid.FRAME) == 0, "wk264_pcm"
    )
    samples = np.frombuffer(raw, "<i2").astype("<f4") / np.float32(32768)
    data = samples.tobytes()
    if original is not None:
        require(data == original.tobytes(), "wk264_hf_pcm")
    pcm = np.frombuffer(data, "<f4")
    try:
        tick = observe(pcm)
    except Exception:
        raise Invalid("wk264_observer") from None
    require(
        pcm.dtype == samples.dtype
        and pcm.shape == samples.shape
        and pcm.flags.c_contiguous
        and not pcm.flags.writeable
        and pcm.tobytes() == data,
        "wk264_changed_pcm",
    )
    require(
        tick is None or type(tick) is int and 1 <= tick <= len(pcm) // grid.FRAME,
        "wk264_tick",
    )
    return pcm, tick


def _first(p12, segmental):
    return dict(
        p12=p12,
        segmental=segmental,
        union=min((t for t in (p12, segmental) if t is not None), default=None),
    )


def _fresh(root, observe, reverse):
    path = root / "rc36hf2eval1/compare.json"
    baseline = sc2.artifact(path, sc2.ORIGINAL)
    require(
        baseline["bank"] == dict(manifest_sha256=sc2.BANK, waves_sha256=hf2.WAVES)
        and baseline["cases"] == 512,
        "wk264_hf_reference",
    )
    bank = root / "rc36hf2bank1/bank"
    inputs = root / "assets", root / "rc35lma/mel.weights", bank, sc2.BANK
    sequence = tuple(hf2.fw.grid())
    require(len(sequence) == len({c.key for c in sequence}) == 512, "wk264_hf_keys")
    state = hf2.inventory(*inputs)
    waves = state[2]
    meta = {c.key: waves[c.key]["metadata"] for c in sequence}
    rows = baseline["rows"]
    require(fresh_score._fields(rows, meta), "wk264_hf_rows")
    validated = fresh_score.summarize(meta, {k: rows[k] for k in meta})["by_id"]
    cases = {
        k: dict(
            role=c["group"],
            family=c["intent"],
            profile=c["profile"],
            pair=c["pair"],
            voice=c["voice"],
            onset=c["onset"],
            end=c["end"],
            name_onset=c["name_onset"],
            name_end=c["name_end"],
            pcm_sha256=c["pcm_sha256"],
        )
        for k, c in meta.items()
    }
    hits = {}
    for case in reversed(sequence) if reverse else sequence:
        k = case.key
        pcm = hf2.signal(bank / (k + ".wav"), case, waves[k])
        require(
            type(pcm) is np.ndarray
            and pcm.shape == (meta[k]["samples"],)
            and pcm.dtype == np.float32
            and pcm.flags.c_contiguous
            and not pcm.flags.writeable
            and np.isfinite(pcm).all()
            and np.min(pcm) >= -1
            and np.max(pcm) < 1,
            "wk264_hf_pcm",
        )
        raw = (pcm * 32768).astype("<i2").tobytes()
        require(sha(raw) == cases[k]["pcm_sha256"], "wk264_hf_pcm")
        _, tick = _observe(raw, observe, original=pcm)
        hits[k] = _first(validated[k]["arms"]["p12"]["first"], tick)
    require(
        sc2.artifact(path, sc2.ORIGINAL) == baseline
        and hf2.inventory(*inputs) == state,
        "wk264_hf_changed",
    )
    return cases, hits


def _p12(pcm, stream, head):
    frames = len(pcm) // grid.FRAME
    scanned = 0

    def count(vectors):
        nonlocal scanned
        scanned += 1
        return head(vectors)

    vectors = stream(pcm)
    require(len(vectors) == frames, "wk264_p12_length")
    tick = wake.scan(vectors, count)["first"]
    require(scanned == frames - wake.fit.WINDOW + 1, "wk264_p12_length")
    return tick


def _held(root, observe, reverse):
    waves = wn4.held.verified(root, wn4.HELD, wn4.PRODUCER)
    cases = wn4._catalog(waves)
    assets = root / "assets"
    fixed = wake.fixed_inputs(assets, False)
    stream = wake.Stream(fixed[0])
    head = wake.detector(fixed[0][wake.REFERENCE])
    hits = {}
    for case, raw in reversed(waves) if reverse else waves:
        pcm, tick = _observe(raw, observe)
        hits[case.key] = _first(_p12(pcm, stream, head), tick)
    del waves
    require(
        wn4._catalog(wn4.held.verified(root, wn4.HELD, wn4.PRODUCER)) == cases
        and wake.fixed_inputs(assets, False) == fixed,
        "wk264_wn_changed",
    )
    return cases, hits


def _panel(name, keys, cases, hits):
    """All timing classes are per wave. Only a request can earn timely credit."""
    role = "request" if name == "hf2" else "direct"
    requests = {k for k in keys if cases[k]["role"] == role}
    off = {k for k in requests if cases[k]["family"] == "off"}
    controls = keys - requests
    states = {a: grid._states(keys, a, cases, hits) for a in ARMS}
    arms, paired = {}, {}
    base = states["p12"]
    for arm, now in states.items():
        arms[arm] = dict(
            crossed=len(now["any"]),
            missing=len(keys - now["any"]),
            premature=len(now["premature"]),
            late=len(now["late"]),
            in_window=len(now["timely"]),
            timely_requests=len(requests & now["timely"]),
            timely_off=len(off & now["timely"]),
            control_exposures=len(controls & now["any"]),
        )
        if arm == "p12":
            continue

        def pair(scope, state):
            return adapt_score._matrix(
                (k in base[state], k in now[state]) for k in scope
            )

        advanced = {
            k for k in now["any"] & base["any"] if hits[k][arm] < hits[k]["p12"]
        }
        added = now["any"] - base["any"]
        if name == "hf2":
            unsafe = sum(
                k in now["premature"]
                or (
                    cases[k]["name_onset"] is not None
                    and hits[k][arm] * grid.FRAME <= cases[k]["name_onset"]
                )
                for k in advanced | added
            )
        else:
            unsafe = sum(
                k in now["premature"] or not cases[k]["addressed"] for k in advanced
            )
        paired[arm] = dict(
            crossed=pair(keys, "any"),
            timely_requests=pair(requests, "timely"),
            timely_off=pair(off, "timely"),
            control_exposures=pair(controls, "any"),
            premature=pair(keys, "premature"),
            late=pair(keys, "late"),
            new_timely=len(added & now["timely"] & requests),
            new_timely_off=len(added & now["timely"] & off),
            advanced=len(advanced),
            unsafe_advance=unsafe,
        )
    return dict(
        n=len(keys),
        requests=len(requests),
        off=len(off),
        controls=len(controls),
        arms=arms,
        paired=paired,
    )


def _rivals(cases, hits):
    pairs = {}
    for k, c in cases.items():
        if c["role"] in ("request", "phonetic"):
            pair = c["voice"], c["pair"], c["profile"]
            peers = pairs.setdefault(pair, {})
            require(c["role"] not in peers, "wk264_hf_pairs")
            peers[c["role"]] = k
    require(
        len(pairs) == 192
        and all(p.keys() == {"request", "phonetic"} for p in pairs.values()),
        "wk264_hf_pairs",
    )
    timely = {a: grid._states(cases, a, cases, hits)["timely"] for a in ARMS}
    clean = {
        a: [
            p["request"] in timely[a] and hits[p["phonetic"]][a] is None
            for p in pairs.values()
        ]
        for a in ARMS
    }
    return dict(
        n=len(pairs),
        timely_request_without_rival={a: sum(clean[a]) for a in ARMS},
        paired={
            a: adapt_score._matrix(zip(clean["p12"], clean[a], strict=True))
            for a in CANDIDATES
        },
    )


def _blockers(name, arm, summary, groups):
    change = summary["paired"][arm]
    timely = change["timely_requests"]
    net = timely["gained"] - timely["lost"]
    if name == "hf2":
        checks = dict(
            fewer_than_five_new=net < 5,
            no_new_timely_off=not change["new_timely_off"],
            **{
                "new_" + group: groups[group]["paired"][arm]["crossed"]["gained"]
                for group in adapt_score.CONTROLS
            },
        )
    else:
        checks = dict(
            no_direct_gain=net <= 0,
            new_unaddressed=groups["unaddressed"]["paired"][arm]["crossed"]["gained"],
        )
    checks.update(
        timely_lost=timely["lost"],
        unsafe_advance=change["unsafe_advance"],
        new_premature=change["premature"]["gained"],
        new_late=change["late"]["gained"],
    )
    return [k for k, blocked in checks.items() if blocked]


def _report(name, cases, hits):
    require(
        cases.keys() == hits.keys() and len(cases) == {"hf2": 512, "wn4": 384}[name],
        "wk264_grid",
    )
    quotas = (
        dict(request=192, phonetic=192, named_nonorder=64, mention=64)
        if name == "hf2"
        else dict.fromkeys(wn4.ROLES, 64)
    )
    require(Counter(c["role"] for c in cases.values()) == quotas, "wk264_quota")
    evidence = hashlib.sha256()
    for k, c in cases.items():
        evidence.update(encode([name, k, c, hits[k]]))

    def panel(keys):
        return _panel(name, set(keys), cases, hits)

    def by(field):
        return {
            group: panel(k for k, c in cases.items() if c[field] == group)
            for group in sorted({c[field] for c in cases.values()})
        }

    summary = panel(cases)
    groups = by("role")
    if name == "wn4":
        groups["unaddressed"] = panel(k for k, c in cases.items() if not c["addressed"])
        groups["directed_veto"] = panel(
            k for k, c in cases.items() if c["role"] in ("negated", "cancel")
        )
    return dict(
        schema="nexa-synthetic-wk264-grid-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        cases=len(cases),
        bank=name,
        results_sha256=evidence.hexdigest(),
        summary=summary,
        groups=groups,
        by_profile=by("profile"),
        **(dict(rival_pairs=_rivals(cases, hits)) if name == "hf2" else {}),
        blockers={a: _blockers(name, a, summary, groups) for a in CANDIDATES},
    )


def evaluate(root: Path, name: str, observe, reverse: bool) -> dict:
    """Observe each sealed whole wave once. Only traversal order may vary."""
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and type(name) is str
        and name in ("hf2", "wn4")
        and type(reverse) is bool
        and callable(observe),
        "wk264_arguments",
    )
    require(
        (grid.HZ, grid.FRAME, grid.TAIL, wake.fit.WINDOW) == (16000, 1280, 12800, 12)
        and wake.GATE_F32 == float(np.float32(0.9))
        and (hf2.fw.HZ, hf2.fw.FRAME, fresh_score.GRACE)
        == (grid.HZ, grid.FRAME, grid.TAIL)
        and (wn4.held.acoustic.HZ, wn4.held.acoustic.FRAME) == (grid.HZ, grid.FRAME),
        "wk264_contract",
    )
    try:
        require(exp.outside(root) == root, "wk264_root")
        read = _fresh if name == "hf2" else _held
        return _report(name, *read(root, observe, reverse))
    except Invalid:
        raise
    except Exception:
        raise Invalid("wk264_failed") from None
