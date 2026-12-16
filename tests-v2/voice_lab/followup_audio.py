"""OF6. Bind original synthetic WAV intervals to native follow-ups and neutral Turbo."""

from __future__ import annotations

from functools import lru_cache
import re
import stat
from pathlib import Path

import numpy as np

import endpoint_reads as ep
import experiment as exp
import measure
import speaker_reads as ks
from corpus import FRAME
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

TRIALS = {
    f"{'paced' if paced else 'fast'}{ms}": (paced, ms)
    for paced in (False, True)
    for ms in (160, 560, 1120)
}
ARMS = ("reference", *TRIALS)
ITEMS = {0: "named_on", 1: "named_off", 18: "bare_off", 56: "negated"}
KEYS = tuple(f"tune-{voice}-{i:03}-0" for voice in range(3) for i in ITEMS)
NATIVE = set(
    "schema id sha256 paced gap_ms origin frames vad_sha256 first_vad worst_lag_us clip".split()
)
CLIP = set(
    """
    start end pcm kind room epoch parent_match score solo ambiguous_source continues_segment
    leading_speech_cut rms_bits speech_ratio_bits tail received_ms resolved_ms
    monotonic_resolved_ms captured_ms bound_ms
""".split()
)
PROTOCOL = "00ee80d08f7505078099064e68b7c65681195f6b"


def _energy(pcm, case):
    a, b = case["onset"], case["end"]
    windows = pcm[a : a + (b - a) // 160 * 160].astype(np.float64).reshape(-1, 160)
    active = (windows**2).mean(axis=1) >= 0.006**2
    pairs = np.flatnonzero(active[1:] & active[:-1])
    if not len(pairs):
        return None
    return [a + int(pairs[0]) * 160, a + (int(pairs[-1]) + 2) * 160]


def _uint(value, top):
    return type(value) is int and 0 <= value <= top


@lru_cache(maxsize=54)
def _ratios(frames):
    # NonWakeSegment counts voice / (frames - pre-roll + 8 trimmed).
    return {
        int(np.float32(voice / (frames - prefix + 8)).view(np.uint32))
        for prefix in range(5)
        for voice in range(3, frames - prefix + 1)
    }


def _clip(pcm, case, row):
    clip = row["clip"]
    if clip is None:
        return []
    require(type(clip) is dict and clip.keys() == CLIP, "of6_clip")
    a, b = clip["start"], clip["end"]
    require(
        _uint(a, len(pcm))
        and _uint(b, len(pcm))
        and row["origin"] <= a < b
        and a % FRAME == b % FRAME == 0
        and 3 * FRAME <= b - a <= (62 - 8) * FRAME
        and row["first_vad"] is not None
        and row["origin"] + row["first_vad"] * FRAME < b
        and sha(pcm[a:b]) == clip["pcm"]
        and case["samples"] == len(pcm),
        "of6_pcm",
    )
    # Every input is exactly S16/32768. The sum of squares is exact in f64
    # for these lengths. Match frame_rms at the final f32 rounding.
    rms = np.float32(np.sqrt((pcm[a:b].astype(np.float64) ** 2).mean()))
    require(
        _uint(clip["rms_bits"], 2**32 - 1)
        and clip["rms_bits"] == int(rms.view(np.uint32))
        and _uint(clip["speech_ratio_bits"], 0x3F800000)
        and clip["speech_ratio_bits"] in _ratios((b - a) // FRAME)
        and clip["room"] == "living"
        and type(clip["kind"]) is int
        and clip["kind"] == 3
        and type(clip["epoch"]) is int
        and clip["epoch"] == 0
        and clip["parent_match"] is True
        and clip["solo"] is False
        and clip["ambiguous_source"] is False
        and clip["continues_segment"] is False
        and type(clip["score"]) is float
        and clip["score"] == 0.0
        and type(clip["leading_speech_cut"]) is bool
        and clip["tail"] in ("quiet", "continued", "unknown"),
        "of6_metadata",
    )
    bound = clip["bound_ms"]
    require(
        all(
            _uint(clip[k], 20_000)
            for k in (
                "captured_ms",
                "received_ms",
                "resolved_ms",
                "monotonic_resolved_ms",
            )
        )
        and clip["captured_ms"] <= clip["received_ms"] <= clip["resolved_ms"]
        # Compare clocks for the same receipt, never a fast replay's wall
        # time with its synthetic audio duration. Allow one audio frame.
        and abs(clip["resolved_ms"] - clip["monotonic_resolved_ms"]) <= 80
        and (
            bound is None
            or (type(bound) is int and -20_000 <= bound <= clip["captured_ms"])
        ),
        "of6_time",
    )
    return [
        dict(
            start=a,
            end=b,
            rms=float(rms),
            kind=3,
            score=0.0,
            solo=False,
            shadow="",
            shadow_ms=0,
            leading_speech_cut=clip["leading_speech_cut"],
            command_tail=clip["tail"],
        )
    ]


def _reference(pcm, case):
    a, b = case["onset"] - 4 * FRAME, case["end"] + 4 * FRAME
    rms = np.sqrt((pcm[a:b].astype(np.float64) ** 2).mean())
    return dict(
        start=a,
        end=b,
        rms=float(np.float32(rms)),
        kind=0,
        score=0.0,
        solo=False,
        shadow="",
        shadow_ms=0,
        leading_speech_cut=False,
        command_tail="unknown",
    )


def _events(bank, cases, native):
    require(tuple(cases) == KEYS and len(native) == len(KEYS) * len(TRIALS), "of6_grid")
    events = {k: [] for k in ARMS}
    order = iter(native)
    for key, case in cases.items():
        pcm = ep.pcm(ep.read(bank / (key + ".wav"), 2**20), case)
        require(
            key == case["id"]
            and case["onset"] == 30 * FRAME
            and case["end"] + 66 * FRAME <= len(pcm)
            and len(pcm) % FRAME == 0,
            "of6_wave",
        )
        energy = _energy(pcm, case)
        events["reference"].append(
            dict(
                id=key,
                sha256=case["sha256"],
                energy=energy,
                clips=[_reference(pcm, case)],
            )
        )
        for arm, (paced, gap) in TRIALS.items():
            row = next(order)
            require(type(row) is dict and row.keys() == NATIVE, "of6_shape")
            size = (len(pcm) - case["onset"] + gap * 16) // FRAME
            lag, first = row["worst_lag_us"], row["first_vad"]
            require(
                row["schema"] == "nexa.of6.v1"
                and row["id"] == key
                and row["sha256"] == case["sha256"]
                and row["paced"] is paced
                and type(row["gap_ms"]) is int
                and row["gap_ms"] == gap
                and type(row["origin"]) is int
                and row["origin"] == case["onset"] - gap * 16
                and type(row["frames"]) is int
                and row["frames"] == size
                and (first is None or _uint(first, size - 1))
                and re.fullmatch(ep.DIGEST, row["vad_sha256"])
                and (_uint(lag, 79_999) if paced else lag is None),
                "of6_native",
            )
            if paced:
                fast = events[f"fast{gap}"][-1]
                require(
                    (row["vad_sha256"], first)
                    == (fast["vad_sha256"], fast["first_vad"]),
                    "of6_trace",
                )
            events[arm].append(dict(**row, clips=_clip(pcm, case, row)))
    return events


def _inputs(root, capture):
    src, commit, seal = capture
    path = Path(src)
    require(
        root == exp.outside(root)
        and path.parent == root
        and re.fullmatch(r"of6-native-[a-z0-9-]{1,48}\.jsonl", path.name)
        and re.fullmatch("[0-9a-f]{40}", commit)
        and re.fullmatch(ep.DIGEST, seal),
        "of6_source",
    )
    data = ep.read(path, 2**20)
    require(sha(data) == seal and data.endswith(b"\n"), "of6_seal")
    bank = root / "tune"
    pin = ep.BANKS["tune"]
    require(
        bank.resolve() == bank and sha(ep.read(bank / "manifest.jsonl", 2**20)) == pin,
        "of6_bank",
    )
    manifest, meta = exp.validate_bank(bank)
    require(meta == dict(split="tune", cases=348, manifest_sha256=pin), "of6_manifest")
    cases = {k: manifest[k] for k in KEYS}
    events = _events(bank, cases, [parse(line) for line in data.splitlines()])
    return (
        bank,
        cases,
        events,
        dict(
            capture=dict(commit=commit, sha256=seal),
            manifest=pin,
            ort=ep.ORT,
            silero=ep.VAD,
        ),
    )


def _context(meta):
    result = ep.context("tune", meta)
    commit = meta["capture"]["commit"]
    tree = {}
    for name in (
        "src",
        "tests/command_tail.rs",
        "tests/command_tail/followup_audio.rs",
    ):
        path = "crates/nexa-audiod/" + name
        blob = exp.version(["git", "rev-parse", "--verify", commit + ":" + path])
        require(re.fullmatch("[0-9a-f]{40}", blob), "of6_git")
        if name != "tests/command_tail.rs":
            # OF5-P can contribute another test module in the outer harness.
            require(
                blob == exp.version(["git", "rev-parse", "--verify", "HEAD:" + path]),
                "of6_drift",
            )
        tree[path] = blob
    result.update(schema="nexa-followup-audio-v1", protocol=PROTOCOL, native=tree)
    result["dependencies"].update(
        {
            name: exp.digest(exp.LAB / name)
            for name in (
                "followup_audio.py",
                "FOLLOWUP_AUDIO.md",
                "speaker_reads.py",
                "speaker_reserve.py",
                "measure.py",
                "endpoint_reads.py",
            )
        }
    )
    return result


def _loss(a, b, clip):
    if clip is None:
        return None
    return [
        min(b, max(a, clip["start"])) - a,
        b - min(b, max(a, clip["end"])),
    ]


def _check(text, case):
    tokens = measure.words(text)
    expected = measure.words(case["text"])
    verbs = [w for w in expected if w in {"apaga", "prende", "prendas"}]
    require(len(verbs) == 1, "of6_reference_verb")
    verb = verbs[0]
    return dict(
        name=tokens[:1] == ["nexa"],
        verb=verb in tokens,
        exact=tokens == expected,
        no="no" in tokens,
    )


def _pairs(events, columns):
    by_arm = {}
    for arm in ARMS:
        rows = [parse(line) for line in columns[arm].splitlines()]
        require(
            [r["id"] for r in rows] == [e["id"] for e in events[arm] if e["clips"]],
            "of6_alignment",
        )
        by_arm[arm] = {r["id"]: r["reads"] for r in rows}
    return by_arm


def _flags(case, reference, reading):
    require(not case["request"] or case["named"], "of6_request")
    baseline = _check(reference["text"], case)
    got = _check(reading["text"], case)
    flags = dict(exact=got["exact"], verb=got["verb"])
    for field in ("exact", "verb", "name", "no"):
        flags["reference_" + field] = baseline[field]
    if case["named"]:
        flags["name"] = got["name"]
    else:
        flags["added_name"] = got["name"]
    if "no" in measure.words(case["text"]):
        flags["missing_no"] = not got["no"]
    for field in ("exact", "verb", "name", "no"):
        if field == "name" and not case["named"]:
            flags["new_added_name"] = not baseline[field] and got[field]
            continue
        if field == "no" and "missing_no" not in flags:
            continue
        flags[field + "_gain"] = not baseline[field] and got[field]
        flags[field + "_loss"] = baseline[field] and not got[field]
    if case["request"]:
        flags["request_name"] = got["name"]
        flags["request_name_loss"] = flags["name_loss"]
        flags["request_name_gain"] = flags["name_gain"]
    return flags


def _summary(cases, events, columns):
    pairs = _pairs(events, columns)
    groups = {"explore": {}, "validation": {}}
    slots = []
    for i, (key, case) in enumerate(cases.items()):
        group = "validation" if key.startswith("tune-2-") else "explore"
        energy = events["reference"][i]["energy"]
        for arm, (paced, gap) in TRIALS.items():
            event = events[arm][i]
            clip = event["clip"]
            info = groups[group].setdefault(
                arm,
                dict(
                    rows=0,
                    strict_bound=0,
                    timely_quiet=0,
                    both=0,
                    marked=0,
                    delivered_named=0,
                    delivered_named_request=0,
                    delivered_bare=0,
                    delivered_negated=0,
                    reads=[{}, {}],
                ),
            )
            info["rows"] += 1
            observed = _loss(case["onset"], case["end"], clip)
            energetic = None if energy is None else _loss(*energy, clip)
            slots.append(
                dict(
                    arm=arm,
                    id=key,
                    group=group,
                    item=ITEMS[int(key.split("-")[2])],
                    reads=[],
                    source_margins=None
                    if energy is None
                    else [energy[0] - case["onset"], case["end"] - energy[1]],
                    loss_samples=observed,
                    energy_loss_samples=energetic,
                    energy_start_samples=None
                    if energy is None
                    else energy[0] - event["origin"],
                    first_vad_end_ms=None
                    if event["first_vad"] is None
                    else 80 * (event["first_vad"] + 1),
                )
            )
            checks = dict(missing=clip is None, energy_unknown=energy is None)
            if paced:
                fast = events[f"fast{gap}"][i]["clip"]
                checks["delivery_difference"] = (fast is None) != (clip is None)
                checks["geometry_difference"] = bool(
                    fast
                    and clip
                    and any(fast[k] != clip[k] for k in ("pcm", "start", "end"))
                )
                checks["tail_difference"] = bool(
                    fast and clip and fast["tail"] != clip["tail"]
                )
            for j, label in enumerate(("start", "end")):
                checks[label + "_trimmed"] = bool(observed and observed[j])
                checks[label + "_energy_trimmed"] = bool(energetic and energetic[j])
            if clip:
                strict = (clip["bound_ms"] or 0) > 0
                timely = (
                    clip["tail"] == "quiet"
                    and max(clip["resolved_ms"], clip["monotonic_resolved_ms"]) < 8000
                )
                checks.update(
                    strict_bound=strict,
                    timely_quiet=timely,
                    both=strict and timely,
                    marked=clip["leading_speech_cut"],
                    delivered_named=case["named"],
                    delivered_named_request=case["request"],
                    delivered_bare=not case["named"],
                    delivered_negated="no" in measure.words(case["text"]),
                )
                slots[-1].update(
                    strict_bound=strict,
                    timely_quiet=timely,
                    start=clip["start"],
                    end=clip["end"],
                    tail=clip["tail"],
                )
                for j, reading in enumerate(pairs[arm][key]):
                    flags = _flags(case, pairs["reference"][key][j], reading)
                    slots[-1]["reads"].append(flags)
                    for name, hit in flags.items():
                        stats = info["reads"][j]
                        stats[name] = stats.get(name, 0) + int(hit)
            for name, hit in checks.items():
                info[name] = info.get(name, 0) + int(hit)
    return dict(groups=groups, slots=slots)


def _files(out):
    identity = ks.ks._directory(out)
    paths = {p.name: p for p in out.iterdir()}
    require(
        paths.keys() == {"report.json", *(k + ".jsonl" for k in ARMS)}, "of6_inventory"
    )
    for path in paths.values():
        mode = path.lstat()
        require(
            stat.S_ISREG(mode.st_mode)
            and stat.S_IMODE(mode.st_mode) == 0o600
            and mode.st_nlink == 1
            and mode.st_size <= ep.LIMIT,
            "of6_private",
        )
    body = ep.read(out / "report.json", 2**20)
    contents = {arm: ks._column(out, arm) for arm in ARMS}
    require(ks.ks._directory(out) == identity, "of6_directory")
    return contents, body


def _run(root, out, capture, seal):
    with ks._destination(root, out, seal, r"of6-reads-[a-z0-9-]{1,48}"):
        if seal is not None:
            columns, body = _files(out)
            require(sha(body) == seal, "of6_report")
        bank, cases, events, meta = _inputs(root, capture)
        initial = _context(meta)
        stamps = ep.br.si.weights(root)
        if seal is None:
            columns, telemetry = ks._decode(root, bank, cases, events)
        require(columns.keys() == set(ARMS), "of6_columns")
        _, totals = ep.compare(cases, events, bank, inputs=columns)
        files = {name: sha(data) for name, data in columns.items()}
        scored = dict(**initial, assessment=_summary(cases, events, columns))
        if seal is None:
            body = encode(dict(**scored, **telemetry, files=files))
        report = parse(body)
        require(
            encode(report) == body
            and len(body) <= 2**20
            and report["load"].keys() == {"before", "load_ms", "ready"}
            and ks.binder.timing(report["load"]["load_ms"])
            and all(type(sample[0]) is int for sample in report["samples"]),
            "of6_encoding",
        )
        ep.validate(body, scored, totals, files)
        # Bind native source, WAV, runner revision and weights again before release.
        require(
            _context(_inputs(root, capture)[3]) == initial
            and ep.br.si.weights(root) == stamps,
            "of6_drift",
        )
        if seal is None:
            out.mkdir(mode=0o700)
            for arm, data in columns.items():
                ep.publish(out / (arm + ".jsonl"), data)
            ep.publish(out / "report.json", body)
        require(_files(out) == (columns, body), "of6_recheck")
        return cases, events, columns, report


def load_verified(root: Path, out: Path, capture: tuple[Path, str, str], seal: str):
    """Return (cases, events, columns, report) with no model construction or decoding."""
    require(type(seal) is str and re.fullmatch(ep.DIGEST, seal), "of6_report_pin")
    return _run(root, out, capture, seal)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--capture", nargs=3, required=True, metavar=("FILE", "COMMIT", "SHA256")
    )
    p.add_argument("--verify", metavar="REPORT_SHA256")
    args = p.parse_args(argv)
    try:
        run = _run if args.verify is None else load_verified
        report = run(args.root, args.out, tuple(args.capture), args.verify)[-1]
        print(sha(encode(report)))
        return 0
    except exp.Invalid as error:
        print(
            "OF6 rejected",
            str(error) if re.fullmatch(r"[a-z0-9_]{1,48}", str(error)) else "invalid",
        )
    except Exception:
        print("OF6 rejected")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
