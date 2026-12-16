"""BA3-C. Recompute gates, exposure, paired losses and cost from synthetic evidence."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict

import numpy as np

import ctc_crops as ipa
import fresh_score
import measure
import name_controls as names
import wake_contrast as wake
import wake_contrast_v2 as padded
from experiment import require
from hybrid_run import encode

RULE = ipa.Rule(0.025, 8, 0.25)
FRAME = 1280


def named(key, voice, ending, tag, view, samples):
    if view == "removed":
        role = "twin"
    elif view in ("clipped_name", "partial"):
        role = "truncated"
    else:
        role = "request" if tag == "Nexa" else "negative"
    onset = 0 if view == "partial" else names.PAD * 16
    end = samples - 640 * 16
    require(end > onset, "nominal_extent")
    group = "rival" if tag in names.NAMES[1:] else tag
    return dict(
        id=key,
        bank="names",
        voice=voice,
        profile="nominal",
        view=view,
        role=role,
        group=group,
        tag=tag,
        intent=("on", "off", "time", "keep")[ending],
        onset=onset,
        end=end,
        samples=samples,
        name_onset=None,
        name_end=None,
    )


def fresh(case, meta):
    group = case.group
    role = "negative" if group in ("phonetic", "mention") else group
    return dict(
        id=case.key,
        bank="hf2",
        voice=case.voice,
        profile=case.profile,
        view="whole",
        role=role,
        group=group,
        tag=f"item_{case.item:02}",
        pair=case.pair,
        intent=case.intent,
        **{k: meta[k] for k in ("onset", "end", "samples", "name_onset", "name_end")},
    )


def crossing(bits, samples, extra):
    first_position = 1 if extra else wake.fit.WINDOW
    total = (samples + FRAME - 1) // FRAME + (padded.TAIL if extra else 0)
    require(
        type(bits) is list
        and len(bits) == total - first_position + 1
        and len(bits) > 0
        and (extra or samples % FRAME == 0)
        and all(type(n) is int and 0 <= n < 2**32 for n in bits),
        "p12_length",
    )
    values = np.asarray(bits, dtype="<u4").view("<f4")
    require(np.all((values >= 0) & (values <= 1)), "p12_range")
    hits = np.flatnonzero(values >= wake.GATE_F32)
    return first_position + int(hits[0]) if len(hits) else None


def accepted(record):
    require(
        type(record) is dict and set(record) == {"base", "anchored", "rival", "coda"},
        "ctc_fields",
    )
    e = ipa.Evidence(**record)
    require(
        type(e.coda) in (list, tuple)
        and len(e.coda) == len(ipa.GAPS)
        and all(
            type(v) is float and math.isfinite(v) and 0 <= v <= 1 + 1e-9
            for v in (e.base, e.anchored, e.rival, *e.coda)
        )
        and list(e.coda) == sorted(e.coda)
        and e.coda[-1] <= e.anchored + 1e-9
        and e.anchored <= e.base + 1e-9,
        "ctc_probability",
    )
    return RULE(e)


def _clock(pair):
    require(
        type(pair) is list
        and len(pair) == 2
        and all(type(n) is int and 0 <= n < 2**63 for n in pair),
        "clock",
    )


def check_runtime(info):
    require(
        type(info) is dict and set(info) == {"runtime", "p12_load", "ipa_load"},
        "runtime",
    )
    runtime = info["runtime"]
    keys = {"numpy", "onnxruntime", "provider", "threads", "arch", "python"}
    require(
        type(runtime) is dict
        and set(runtime) == keys
        and runtime["provider"] == "CPUExecutionProvider"
        and type(runtime["threads"]) is int
        and runtime["threads"] == 2
        and all(
            isinstance(runtime[k], str) and 0 < len(runtime[k]) <= 128
            for k in keys - {"threads"}
        ),
        "cpu_only",
    )
    _clock(info["p12_load"])
    _clock(info["ipa_load"])


def decision(meta, observation):
    require(
        type(observation) is dict
        and set(observation) == {"scores", "evidence", "p12_ns", "ipa_ns"},
        "observation",
    )
    for key in ("p12_ns", "ipa_ns"):
        _clock(observation[key])
    n = meta["samples"]
    first = crossing(observation["scores"], n, meta["bank"] == "names")
    permitted = accepted(observation["evidence"])
    event = fresh_score._event(meta, first)
    joint = event["timing"] if permitted else "missing"
    if joint == "missing":
        available = "missing"
    else:
        available = (
            "in_window"
            if max(n, first * FRAME) <= meta["end"] + fresh_score.GRACE
            else "late"
        )
    return dict(
        first=first,
        p12=event["timing"],
        ipa=permitted,
        joint=joint,
        earliest=available,
        mark=event["name"] if meta["bank"] == "hf2" else "unmarked",
    )


def _groups(meta):
    role = meta["role"]
    yield "all"
    yield role
    yield "voice_" + str(meta["voice"])
    yield "profile_" + meta["profile"]
    yield "group_" + meta["group"] + "_" + meta["view"]
    yield "class_" + meta["tag"] + "_" + meta["view"]
    yield role + "_voice_" + str(meta["voice"])
    yield role + "_profile_" + meta["profile"]
    if role == "request":
        intent = meta["intent"]
        yield "intent_" + intent
        yield (
            "order"
            if intent in ("on", "off")
            else ("keep" if intent == "keep" else "query")
        )


def _counts(facts):
    crossed = facts["first"] is not None
    ipa = facts["ipa"]
    joint = facts["joint"] != "missing"
    counts = dict(
        n=1,
        p12=crossed,
        ipa=ipa,
        joint=joint,
        p12_only=crossed and not ipa,
        ipa_only=ipa and not crossed,
        neither=not ipa and not crossed,
        timely_lost=facts["p12"] == "in_window" and not ipa,
    )
    for arm in ("p12", "joint", "earliest"):
        for timing in ("premature", "in_window", "late", "missing"):
            counts[arm + "_" + timing] = facts[arm] == timing
    for arm, hit in (("p12", crossed), ("joint", joint)):
        if hit:
            counts[arm + "_name_" + facts["mark"]] = 1
    return counts


def _cost(values):
    elapsed = [v[0] / 1e6 for v in values]
    cpu = [v[1] / 1e6 for v in values]
    audio_ms = sum(v[2] / 16 for v in values)
    return dict(
        wall_ms=measure.percentiles(elapsed),
        cpu_ms=measure.percentiles(cpu),
        sum_wall_ms=round(sum(elapsed), 3),
        sum_cpu_ms=round(sum(cpu), 3),
        audio_ms=audio_ms,
        rtf=round(sum(elapsed) / audio_ms, 6) if values else None,
    )


class Summary:
    def __init__(self):
        self.groups = defaultdict(lambda: defaultdict(Counter))
        self.clocks = defaultdict(list)
        self.issues = defaultdict(list)
        self.calls = []
        self.hf = {}
        self.twins = {}
        self.pairs = defaultdict(dict)
        self.seen = set()
        self.sequence = hashlib.sha256()

    def add(self, meta, raw, observation):
        key, bank = meta["id"], meta["bank"]
        require(
            type(raw) is bytes
            and len(raw) == 2 * meta["samples"]
            and key not in self.seen,
            "signal",
        )
        self.seen.add(key)
        facts = decision(meta, observation)
        if bank == "names":
            self.sequence.update(len(raw).to_bytes(8, "little"))
            self.sequence.update(raw)
            self.calls.append((meta["tag"], meta["view"], facts))
            mark = hashlib.sha256(raw).digest()
            signature = hashlib.sha256(
                encode([observation["scores"], observation["evidence"]])
            ).digest()
            if meta["view"] == "removed":
                require(mark in self.twins, "missing_twin")
            require(
                self.twins.setdefault(mark, signature) == signature, "different_twins"
            )
        else:
            self.hf[key] = (meta["samples"] // FRAME, facts["first"])
            if meta["group"] in ("request", "phonetic"):
                pair = self.pairs[meta["voice"], meta["pair"], meta["profile"]]
                require(meta["group"] not in pair, "duplicate_pair")
                pair[meta["group"]] = facts
        counts = _counts(facts)
        for group in _groups(meta):
            self.groups[bank][group].update(counts)
        label = bank + "_" + meta["role"]
        if counts["timely_lost"]:
            self.issues[label + "_timely_vetoed"].append(key)
        if counts["joint"] and meta["role"] != "request":
            self.issues[label + "_residual"].append(key)
        p, c = observation["p12_ns"], observation["ipa_ns"]
        for prefix in ("overall", bank):
            self.clocks[prefix + "_p12"].append((*p, meta["samples"]))
            self.clocks[prefix + "_ipa"].append((*c, meta["samples"]))
            if counts["p12"]:
                self.clocks[prefix + "_ipa_on_hits"].append((*c, meta["samples"]))
        return facts

    def _paired(self):
        # Timely request vs. any rival hit for the *same* command body.
        require(
            len(self.pairs) == 192
            and all(set(p) == {"request", "phonetic"} for p in self.pairs.values()),
            "hf2_pairs",
        )
        output = {}
        for arm in ("p12", "joint"):
            rows = Counter(
                (p["request"][arm] == "in_window", p["phonetic"][arm] != "missing")
                for p in self.pairs.values()
            )
            output[arm] = dict(
                n=192,
                request_only=rows[True, False],
                rival_only=rows[False, True],
                both=rows[True, True],
                neither=rows[False, False],
            )
        return output

    def finish(self, calibrated, hf2, sequence):
        require(
            self.sequence.hexdigest() == sequence and self.hf == hf2,
            "reference_mismatch",
        )
        detailed = {}
        for arm in ("p12", "ipa", "joint"):

            def hit(row, arm=arm):
                return row[arm] if arm == "ipa" else row[arm] != "missing"

            detailed[arm] = names.summarize(self.calls, hit)
        earlier = detailed["ipa"].copy()
        earlier["twin_name_hit"] = earlier.pop("whole_name_recall")
        require(
            encode(earlier) == encode({k: calibrated[k] for k in earlier}),
            "ipa_reference_drift",
        )
        blocked = []
        for bank, counts in (
            ("names", dict(all=528, request=12, negative=252, truncated=192, twin=72)),
            ("hf2", dict(all=512, request=192, negative=256, named_nonorder=64)),
        ):
            groups = self.groups[bank]
            require(all(groups[k]["n"] == n for k, n in counts.items()), "grid")
            if groups["request"]["timely_lost"]:
                blocked.append(bank + "_lost_timely")
            if groups["negative"]["joint"] >= groups["negative"]["p12"]:
                blocked.append(bank + "_no_strict_reduction")
            require(
                all(v["joint"] <= v["p12"] for v in groups.values()), "new_exposure"
            )
        return dict(
            groups=self.groups,
            blockers=blocked,
            issues=self.issues,
            controls=detailed,
            hf2_pairs=self._paired(),
            distinct_name_pcm=len(self.twins),
            cost={
                bank + "_" + arm: _cost(self.clocks.get(bank + "_" + arm, []))
                for bank in ("overall", "names", "hf2")
                for arm in ("p12", "ipa", "ipa_on_hits")
            },
        )
