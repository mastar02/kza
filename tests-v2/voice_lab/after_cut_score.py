"""HF31-D. Compare two sealed synthetic BA15 captures, without ASR or dispatch."""

from collections import Counter
from pathlib import Path
import struct
import sys

import numpy as np

import addressed_inputs as ba
import ambient_contrast_inputs as pc4
import experiment as exp
import live_cache as cache
import profile_stage as stage
import rebind_reads as binder
from experiment import Invalid, require
from guard_pressure import SIDECAR
from hybrid_run import encode, sha
from name_cover import BANK_MIN

A = "c05fb96a33de010d9fbf9c8ff45ced850ebdb735"
B = "fc695bb2afcbfca007b898c784b25200dc306a51"
CACHE = "ff3e79cdf014ed208e81896783df4c7ebf6ea6348c5d4f80a8b106b095084167"
MODES = ("cut", "intact", "cut-pilot", "intact-pilot")
KINDS = ("Command", "Ambient", "FollowUp", "RecoveredCommand", "MultiRateWake")
WAKE = ("Command", "MultiRateWake")
FRAME = pc4.FRAME
ORIGIN = 55 * FRAME
FIELDS = ("id", "sha256", "category", "profile", "request", "onset", "end")
CLIP = pc4.CLIP | {"wake_score", "shadow_nonempty"}
OBS = set(pc4.COUNTS) | {"first", "clips", "elapsed_ms", "primary", "bank"}


def _prefix(cut):
    levels = [32] * 8 + [3072 if cut else 32] * 9 + [2048] * 15
    levels += [6144] + [1536] * 6 + [32] * 16
    return np.repeat(np.asarray(levels, dtype="<i2"), FRAME).tobytes()


def _pilot(i):
    voice, group = i // 288, i // 48 % 6
    return i % 4 == (voice + group) % 4 and i // 4 % 12 == (3 * voice + group) % 12


def _inputs(root):
    folder = root / ba.BANK
    ba.bank.verify(root, folder, ba.MANIFEST)
    cases = ba.live.stream.mapping(cache.read(folder, "manifest.jsonl", ba.MANIFEST))
    archive = cache._archive(root / ba.NATIVE, ba.BANK + ".json", CACHE)
    key = archive["key"]
    clock = ba.live._clock(archive)
    require(
        key["manifest"] == ba.MANIFEST
        and key["ort"] == ba.ORT
        and key["vad"] == ba.VAD
        and key["adapter"] == cache.format_v1.NEW_ADAPTERS
        and key["probe"] == binder.PROBE
        and list(clock) == list(cases)
        and len(cases) == ba.CASES
        and sum(map(len, clock.values())) == ba.FRAMES,
        "ba15_inventory",
    )
    return (
        cases,
        archive,
        {
            k: dict(id=k, sha256=cases[k]["sha256"], frames=len(t), trace=t)
            for k, t in clock.items()
        },
    )


def _capture(folder, revision, mode, events, key):
    stage.private(folder, folder=True)
    require(stage.locked(folder / "revision") == (revision + "\n").encode(), "revision")
    raw = stage.locked(folder / f"{mode}.jsonl")
    meta = stage.locked(folder / f"{mode}.jsonl.cache.json")
    side = stage.record(meta, "cache_json")
    require(
        side.keys() == SIDECAR
        and side["cache_sha256"] == CACHE
        and binder.same(side["stored"], key),
        "cache_identity",
    )
    source = dict(runners=dict(zip(binder.ADAPTERS, key["adapter"], strict=True)))
    prior = dict(
        bank=dict(manifest_sha256=ba.MANIFEST),
        models=dict(onnxruntime=dict(sha256=ba.ORT), vad=dict(sha256=ba.VAD)),
        dependencies=dict(arch=key["arch"]),
        capture=dict(
            threshold=0.4, primary_only=False, custom_wake=False, probe_min=None
        ),
    )
    binder.check_cache(side, prior, source, events, sha(raw))
    lines = raw.splitlines()
    require(raw.endswith(b"\n") and len(lines) == ba.CASES, "capture_size")
    return [stage.record(line, "capture_json") for line in lines], dict(
        revision=revision, capture_sha256=sha(raw), sidecar_sha256=sha(meta)
    )


def _bounds(clip, joined):
    """Recover the coordinates only for validation when a clip crosses sample zero."""
    start, end = clip["start"], clip["end"]
    if start is None and end is None:
        n = clip["samples"]
        require(type(n) is int and 0 < n <= len(joined) // 2, "mixed_length")
        pcm = np.frombuffer(joined, "<i2").astype("<f4") / np.float32(32768)
        matches = [
            i
            for i in range(47 * FRAME, ORIGIN, FRAME)
            if ORIGIN < i + n <= pcm.size
            and sha(pcm[i : i + n].tobytes()) == clip["pcm_sha256"]
        ]
        require(len(matches) == 1, "mixed_clip")
        return matches[0], matches[0] + n
    require(type(start) is type(end) is int and 0 <= start < end, "wav_bounds")
    return ORIGIN + start, ORIGIN + end


def _clips(obs, case, trace, joined, cut):
    first = obs["first"]
    require(
        type(first) is dict
        and first.keys() == CLIP
        and first["kind"] == "Command"
        and first["start"] == 17 * FRAME
        and first["end"] == 47 * FRAME
        and first["leading_speech_cut"] is cut
        and first["wake_score"] == BANK_MIN
        and first["uncontested_wake"] is True
        and first["ambiguous_source"] is False
        and first["has_parent"] is False
        and first["after_snapshot"] is False
        and first["shadow_nonempty"] is False
        and first["continues_segment"] is False,
        "forced_command",
    )
    # Reuse PC4's exact frame-aligned PCM, clipping, ordinal, parent and drain checks.
    original = [{k: first[k] for k in pc4.CLIP} | {"kind": 1}]
    for c in obs["clips"]:
        require(
            type(c) is dict and c.keys() == CLIP | {"covered_samples", "full_span"},
            "clip_fields",
        )
        k = c["kind"]
        a, b = _bounds(c, joined)
        overlap = max(0, min(case["end"], b - ORIGIN) - max(case["onset"], a - ORIGIN))
        require(
            type(c["covered_samples"]) is int
            and c["covered_samples"] == overlap
            and c["full_span"] is (overlap == case["end"] - case["onset"])
            and c["has_parent"] is (c["parent"] is not None)
            and (k == "Command" or c["has_parent"] is (k == "FollowUp"))
            and c["shadow_nonempty"] is (k == "MultiRateWake")
            and (k == "Ambient" or c["continues_segment"] is False)
            and type(c["wake_score"]) is float
            and k in KINDS,
            "clip_evidence",
        )
        if k in ("FollowUp", "Ambient"):
            require(
                c["wake_score"] == 0
                and not c["uncontested_wake"]
                and not c["ambiguous_source"]
                and (k != "FollowUp" or b - a <= 62 * FRAME),
                "non_wake",
            )
        else:
            channel = int(k == "MultiRateWake")
            require(
                b - a <= 112000
                and c["wake_score"] >= (BANK_MIN if channel else binder.THRESHOLD)
                and any(
                    t[channel] == c["wake_score"]
                    for t in trace[max(0, a - ORIGIN) // FRAME : (b - ORIGIN) // FRAME]
                ),
                "wake_source",
            )
        original.append(
            {f: c[f] for f in pc4.CLIP} | dict(kind=KINDS.index(k) + 1, start=a, end=b)
        )
    pc4.clips(joined, original)


def _observation(i, case, row, mode, trace, joined):
    header = {k: case[k] for k in FIELDS} | dict(
        schema="nexa-hf31c-v1", mode=mode, index=i, frames=len(trace)
    )
    require(
        "observation" in row
        and binder.same({k: v for k, v in row.items() if k != "observation"}, header),
        "row_identity",
    )
    obs = row["observation"]
    if mode.endswith("-pilot") and not _pilot(i):
        require(obs is None, "pilot_leak")
        return None
    require(
        type(obs) is dict
        and obs.keys() == OBS
        and type(obs["clips"]) is list
        and len(obs["clips"]) <= len(trace)
        and all(
            type(obs[k]) is int and 0 <= obs[k] <= len(trace) + 1 for k in pc4.COUNTS
        )
        and 1 <= obs["selected"] <= obs["detected"]
        and all(
            type(obs[k]) is float and obs[k] == max(t[j] for t in trace)
            for j, k in enumerate(("primary", "bank"))
        ),
        "observation",
    )
    times = obs["elapsed_ms"]
    require(
        type(times) is list
        and len(times) == 3
        and all(type(t) is int for t in times)
        and 600 <= times[0] < 1500
        and 2100 <= times[1] <= times[2] < 11000,
        "cadence",
    )
    _clips(obs, case, trace, joined, mode.startswith("cut"))
    published = 1 + sum(
        c["kind"] not in ("Ambient", "FollowUp") and not c["after_snapshot"]
        for c in obs["clips"]
    )
    require(
        published <= obs["selected"] <= published + obs["dropped"]
        and obs["no_speech"] + obs["incomplete"] + obs["selected"] <= obs["detected"],
        "wake_balance",
    )
    return {k: v for k, v in obs.items() if k != "elapsed_ms"}


def _independent(c):
    return c["kind"] in WAKE and not c["has_parent"]


def _metrics(obs):
    clips = obs["clips"]
    fresh = [c for c in clips if _independent(c)]
    return dict(
        independent=bool(fresh),
        command=any(c["kind"] == "Command" for c in fresh),
        multi_rate=any(c["kind"] == "MultiRateWake" for c in fresh),
        complete=any(
            c["full_span"]
            and c["uncontested_wake"]
            and not c["ambiguous_source"]
            and not c["leading_speech_cut"]
            for c in fresh
        ),
        first_parent=any(c["parent"] == 0 for c in clips),
        leading_cut=any(c["leading_speech_cut"] for c in clips),
        dropped=bool(obs["dropped"]),
        no_publication=not clips,
    )


def _groups(case):
    yield case["category"]
    if case["request"]:
        if case["expected"] == "off":
            yield "local_off"
        if case["pair"] == 0:
            yield "off_literal"
    else:
        yield "controls"
        yield "named_controls" if case["named"] else "unaddressed_controls"


def _additions(i, case, a, b):
    """Keep new parent-free clips even when another clip already covered this WAV."""

    def interval(c):
        return c["kind"], c["start"], c["end"], c["pcm_sha256"]

    old = Counter(interval(c) for c in a if _independent(c))
    linked = {interval(c) for c in a if c["has_parent"]}
    prior = bool(old)
    for c in b:
        if not _independent(c):
            continue
        key = interval(c)
        if old[key]:
            old[key] -= 1
            continue
        yield dict(
            index=i,
            id=case["id"],
            sha256=case["sha256"],
            category=case["category"],
            first_independent_wave=not prior,
            previously_linked=key in linked,
            wav_slice=c["start"] is not None,
            **{
                k: c[k]
                for k in (
                    "kind",
                    "ordinal",
                    "start",
                    "end",
                    "samples",
                    "pcm_sha256",
                    "covered_samples",
                    "full_span",
                    "leading_speech_cut",
                    "ambiguous_source",
                    "uncontested_wake",
                    "shadow_nonempty",
                )
            },
        )


def _report(waves):
    groups, changed, new, lost = {}, {}, [], []
    transitions = {
        k: dict(gained=[], lost=[])
        for k in ("independent", "complete", "command", "multi_rate")
    }
    for i, case, a, b in waves:
        before, after = _metrics(a), _metrics(b)
        for name, directions in transitions.items():
            if before[name] != after[name]:
                directions["gained" if after[name] else "lost"].append(i)
        for name in _groups(case):
            group = groups.setdefault(name, {"waves": 0})
            group["waves"] += 1
            for key, old in before.items():
                value = group.setdefault(key, dict(a=0, b=0, gained=0, lost=0))
                value["a"] += old
                value["b"] += after[key]
                value["gained"] += after[key] and not old
                value["lost"] += old and not after[key]
        if not case["request"]:
            new.extend(_additions(i, case, a["clips"], b["clips"]))
            lost.extend(_additions(i, case, b["clips"], a["clips"]))
        for field in pc4.COUNTS:
            if a[field] != b[field]:
                changed.setdefault(field, []).append(i)
        for field in CLIP | {"covered_samples", "full_span"}:
            if [c[field] for c in a["clips"]] != [c[field] for c in b["clips"]]:
                changed.setdefault(field, []).append(i)
    return dict(
        groups=groups,
        changed_indices=changed,
        transitions=transitions,
        new_control_clips=new,
        lost_control_clips=lost,
    )


def compare(root, mode, a, b, repeat=None):
    """The optional second acquisition is supplied as B then A, never pooled."""
    paths = [a, b, *(repeat or [])]
    require(
        mode in MODES and len(paths) in (2, 4) and len(set(paths)) == len(paths),
        "comparison",
    )
    cases, archive, events = _inputs(root)
    captures, pins = [], []
    for folder, rev in zip(paths, (A, B, B, A)):
        rows, seals = _capture(folder, rev, mode, events, archive["key"])
        captures.append(rows)
        pins.append(seals)
    prefix = _prefix(mode.startswith("cut"))
    waves = []
    for i, (case, wave) in enumerate(
        zip(cases.values(), archive["waves"], strict=True)
    ):
        event = events[case["id"]]
        raw = cache.read(root / ba.BANK, case["id"] + ".wav", case["sha256"])[44:]
        # Every wave, including pilot exclusions and no-publication controls.
        ba.evidence.signal(wave, event, raw)
        joined = prefix + raw
        obs = [
            _observation(i, case, rows[i], mode, event["trace"], joined)
            for rows in captures
        ]
        if len(obs) == 4:
            require(binder.same(obs[:2], [obs[3], obs[2]]), f"replica_disagreement_{i}")
        if obs[0] is not None:
            waves.append((i, case, *obs[:2]))
    require(len(waves) == (24 if mode.endswith("-pilot") else ba.CASES), "population")
    identity = dict(
        mode=mode, revisions=[A, B], manifest_sha256=ba.MANIFEST, cache_sha256=CACHE
    )
    return dict(
        schema="nexa-hf31d-v1",
        **identity,
        waves=len(waves),
        verified_waves=ba.CASES,
        evidence=pins,
        observation_sha256=sha(encode([identity, [(i, a, b) for i, _, a, b in waves]])),
        **_report(waves),
    )


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("lab", type=Path)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--repeat", nargs=2, type=Path, metavar=("B2", "A2"))
    args = p.parse_args(argv)
    try:
        result = compare(args.lab, args.mode, args.a, args.b, args.repeat)
        sys.stdout.buffer.write(encode(result))
    except (
        Invalid,
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
        struct.error,
    ) as exc:
        reason = str(exc) if isinstance(exc, Invalid) else "malformed_input"
        print(f"HF31-D invalid: {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
