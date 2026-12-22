"""AR231. Measure objections in a replay of 280 held-out synthetic signals.

Rust reads only the registered WAVs. No microphone input, words, model vote,
alteration of a waveform in service or decision about a household device.
"""

from itertools import product
import os
from pathlib import Path
import re
import sys

import array_alternate as prev
import array_challenge as challenge
import array_reserve_pcm as signals
import array_reserve_score as score
import experiment as exp
import hybrid_run
from experiment import require
from hybrid_run import encode, sha, sample as load
import name_cover
import wake_onset_gate

PLAN = "fa68edf356d3569894a79ce38fca55b3e4cd43b0f913cf49414c3951490fb09e"
TEST = "synthetic_array_reserve"
OUTPUT = "ar231-acoustic"
FILES = prev.ARTIFACTS
ROLES = range(4)
DIRECT = ("near", "far", "pause", "overlap")
lab = prev.lab
store = prev.store
engine = prev.engine
N = 11200


def plan(cases):
    require(
        len(cases) == 280
        and score.PROFILES
        == signals.PROFILES
        == ("gain", "equal", "opposite", "echo", "skew"),
        "ar231_count",
    )
    samples, trials = [], []
    for i, key in enumerate(sorted(cases)):
        v, n = divmod(i, 140)
        p, k = divmod(n, 4)
        s = cases[key]
        require(
            s["id"] == key == f"holdout-{v}-{p:03}-{k}"
            and s["split"] == "holdout"
            and s["profile"] == DIRECT[k]
            and type(s["sha256"]) is str
            and re.fullmatch("[0-9a-f]{64}", s["sha256"])
            and all(type(s[field]) is int for field in ("samples", "onset", "end"))
            and s["samples"] % prev.FRAME == 0
            and s["request"] is (p < 15)
            and 16 * prev.FRAME <= s["onset"] < s["end"]
            and s["end"] + 66 * prev.FRAME <= s["samples"] <= 186880,
            "ar231_source",
        )
        samples.append(
            {field: s[field] for field in ("id", "sha256", "onset", "end", "samples")}
        )
        order = sorted(ROLES, key=lambda r: lab.fixed(f"{key}/{r}"))
        for profile, rotation, direction in product(
            signals.PROFILES, ROLES, (order, order[::-1])
        ):
            trials.append(
                dict(
                    sample=i,
                    profile=profile,
                    rotation=rotation,
                    order=direction,
                    seed=lab.fixed(key),
                )
            )
    require(len(trials) == N, "ar231_trials")
    return dict(
        profiles={k: lab.PROFILES["gain"] for k in signals.PROFILES},
        samples=samples,
        trials=trials,
    )


def _source(root):
    store.private(root, folder=True)
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "" and Path.cwd() == exp.ROOT,
        "ar231_cpu",
    )
    bank = root / "holdout"
    ref = engine.binder.BANKS["holdout"]
    require(
        bank.resolve(strict=True) == bank
        and exp.digest(bank / "manifest.jsonl") == ref,
        "ar231_manifest",
    )
    cases, identity = exp.validate_bank(bank)
    base, _, pins = engine.verify(
        root / "tune",
        root / "assets/models",
        root / "assets/lib/libonnxruntime.so",
        prev.VAD,
        prev.ORT,
    )
    require(
        identity["split"] == "holdout"
        and identity["manifest_sha256"] == ref
        and not {x["voice_sha256"] for x in cases.values()}
        & {x["voice_sha256"] for x in base.values()}
        and not {x["sha256"] for x in cases.values()}
        & {x["sha256"] for x in base.values()},
        "ar231_overlap",
    )
    modules = (
        sys.modules[__name__],
        signals,
        score,
        signals.arrival,
        signals.rebuild,
        prev,
        challenge,
        challenge.rule,
        name_cover,
        wake_onset_gate,
        exp,
        score.corpus,
        score.measure,
        hybrid_run,
        store,
        prev.bank,
    )
    files = [Path(m.__file__) for m in modules] + [
        exp.LAB / "ARRAY_RESERVE.md",
        exp.LAB / "ARRAY_OBJECTION.md",
    ]
    rust = lab.RUST.with_suffix("") / "measured"
    files += [rust / "alternate.rs", *(rust / "alternate").rglob("*.rs")]
    state = engine.source()
    for p in files:
        require(
            p.resolve(strict=True) == p and p.is_relative_to(exp.ROOT), "ar231_location"
        )
        state["runners"][p.relative_to(exp.ROOT).as_posix()] = exp.digest(p)
    require(
        exp.digest(exp.LAB / "ARRAY_RESERVE.md") == PLAN
        and exp.digest(exp.LAB / "ARRAY_OBJECTION.md") == challenge.PLAN
        and engine.binder.THRESHOLD == name_cover.native_score(0.4)
        and lab.ROOMS == ("escritorio", "living", "cocina", "hall")
        and challenge.rule.f32 is name_cover.native_score
        and challenge.rule._floor is wake_onset_gate._floor,
        "ar231_protocol",
    )
    return dict(
        schema="nexa-synthetic-ar231-v1",
        **prev.FLAGS,
        source=state,
        protocol=PLAN,
        bank=identity,
        assets=pins,
    ), cases


def _capture(root, out, binary, stamp, grid):
    config, trace, observed = [out / k for k in FILES]
    store.publish(config, encode(grid))
    env = {k: os.environ[k] for k in ("HOME", "PATH") if k in os.environ}
    env.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NEXA_ARRAY_PLAN=str(config),
        NEXA_ARRAY_TRACES=str(trace),
        NEXA_ARRAY_RESULTS=str(observed),
        NEXA_ARRAY_BANK=str(root / "holdout"),
        NEXA_ARRAY_MODELS=str(root / "assets/models"),
        ORT_DYLIB_PATH=str(root / "assets/lib/libonnxruntime.so"),
        RUST_BACKTRACE="0",
    )
    require(prev._runner(binary) == stamp, "ar231_replaced")
    require(
        exp.invoke([str(binary), "--ignored", "--exact", TEST, "--test-threads=1"], env)
        == 0,
        "ar231_native",
    )


def _read(path):
    # Native trajectories and 11,200 JSONL rows may exceed the report cap.
    store.private(path)
    return store.read(path, 64 << 20)


def _traces(body):
    records = prev._records(body, 5600)
    require(
        all(
            type(r) is dict
            and r.keys() == {"primary", "vad", "pcm_sha256"}
            and type(r["pcm_sha256"]) is str
            and type(r["primary"]) is list
            and len(r["primary"]) <= 146
            for r in records
        ),
        "ar231_trace_fields",
    )
    engine.traces(records)
    return {
        r["pcm_sha256"]: (
            [
                i
                for i, x in enumerate(r["primary"])
                if engine.probability(x) >= engine.binder.THRESHOLD
            ],
            [engine.probability(x) for x in r["vad"]],
        )
        for r in records
    }


def _publication(e, trial, sample, mixes):
    # The validator has already bound room and flags to the rotation.
    start, n = e["start"], e["samples"]
    winner = (lab.ROOMS.index(e["room"]) - trial["rotation"]) % 4
    require(
        type(start) is type(n) is int
        and start >= 0
        and start % 1280 == 0
        and 0 < n <= 112000
        and n % 640 == 0
        and start + n <= sample["samples"]
        and type(e["clipped"]) is bool,
        "ar231_interval",
    )
    peers = [sha(pcm[start : start + n].tobytes()) for pcm in mixes]
    require(e["peers"] == peers and e["sha256"] == peers[winner], "ar231_peers")
    target = mixes[winner].tobytes()
    part = target[4 * start : 4 * (start + n)]
    # Check every sample position, not just the native frame grid.
    pos = target.find(part)
    found = []
    while pos >= 0:
        if not pos % 4:
            found.append(pos // 4)
            require(len(found) <= 1, "ar231_unique")
        pos = target.find(part, pos + 1)
    require(found == [start], "ar231_position")
    begin, end = signals.tail(trial["profile"], winner)
    return dict(
        winner=winner,
        ambiguous=e["ambiguous"],
        clipped=e["clipped"],
        recovered=e["recovered"],
        solo=e["solo"],
        start=start,
        samples=n,
        sha256=peers[winner],
        full=start <= sample["onset"] + begin and sample["end"] + end <= start + n,
    )


def _slot(index, record, trial, sample, hashes, mixes, hits, vads):
    require(
        type(record) is dict
        and record.keys() == {"index", "hashes", "observed"}
        and type(record["index"]) is int
        and record["index"] == index
        and record["hashes"] == hashes,
        "ar231_order",
    )
    obs = record["observed"]
    require(
        type(obs) is dict
        and obs.keys() == {"signals", "counts", "publications"}
        and type(obs["publications"]) is list
        and len(obs["publications"]) <= sample["samples"] // 1280
        and all(
            type(e) is dict and e.keys() == set(prev.EVENT + prev.EXTRA)
            for e in obs["publications"]
        ),
        "ar231_fields",
    )
    brief = [{k: e[k] for k in prev.EVENT} for e in obs["publications"]]
    # gain supplies the nominal markers in all five profiles. They are not
    # the measured crossing and must never become the objection clock.
    lab.validate(dict(obs, publications=brief), dict(trial, profile="gain"), sample)
    counts = [obs["counts"][lab.ROOMS[(trial["rotation"] + r) % 4]] for r in ROLES]
    require(
        all(max(c.values()) <= sample["samples"] // 1280 for c in counts),
        "ar231_counters",
    )
    events = [_publication(e, trial, sample, mixes) for e in obs["publications"]]
    active = [bool(r["detected"]) for r in counts]
    require(all(active[e["winner"]] for e in events), "ar231_undetected")
    clock = all(
        row["detected"] == int(bool(t)) for row, t in zip(counts, hits, strict=True)
    ) and all(
        e["start"] <= hits[e["winner"]][0] * prev.FRAME < e["start"] + e["samples"]
        for e in events
    )
    slot = dict(
        id=sample["id"],
        profile=trial["profile"],
        rotation=trial["rotation"],
        order=prev.ORDERS[index % 2],
        detected=active,
        events=events,
        clock_ok=clock,
    )
    slot["objection"] = (
        challenge._observe(slot, mixes, hits, vads)[1] if clock else None
    )
    return slot


def _population(root, grid, records, cache):
    require(len(grid["trials"]) == len(records) == N, "ar231_records")
    used, rows = {}, []
    for i, (t, r) in enumerate(zip(grid["trials"], records, strict=True)):
        s = grid["samples"][t["sample"]]
        if i % 40 == 0:
            wave = load(root / "holdout" / (s["id"] + ".wav"), s)
        if i % 8 == 0:
            mixes = signals.mixes(s, wave, t["profile"], t["seed"])
            hashes = [sha(p.tobytes()) for p in mixes]
            require(
                all(
                    h in cache and len(cache[h][1]) * prev.FRAME == s["samples"]
                    for h in hashes
                ),
                "ar231_hashes",
            )
            hits, vads = zip(*(cache[h] for h in hashes), strict=True)
            used.update(dict.fromkeys(hashes))
        rows.append(_slot(i, r, t, s, hashes, mixes, hits, vads))
    require(list(used) == list(cache), "ar231_trace_order")
    return rows


def _inspect(root, folder, source, cases, binary):
    grid = plan(cases)
    files = {k: _read(folder / k) for k in FILES}
    require(files[FILES[0]] == encode(grid), "ar231_grid")
    cache = _traces(files[FILES[1]])
    entries = prev._records(files[FILES[2]], N)
    rows = _population(root, grid, entries, cache)
    report = score.report(cases, rows)
    return encode(
        dict(
            **source,
            runner=binary,
            files={k: sha(v) for k, v in files.items()},
            slots=sha(encode(rows)),
            trajectories=len(cache),
            stats=report,
        )
    )


def run(root, binary, pin, verify=None):
    store.private(root, folder=True)
    prev.bank._pin(pin)
    stamp = prev._runner(binary)
    require(prev._digest(binary, stamp) == pin, "ar231_binary")
    source, cases = _source(root)
    out = root / OUTPUT
    if verify is not None:
        prev.bank._pin(verify)

    def audit(folder):
        before = prev.bank._snapshot(folder)
        expected = set(FILES) | ({"summary.json"} if verify is not None else set())
        require(before[1].keys() == expected, "ar231_artifacts")
        result = _inspect(root, folder, source, cases, pin)
        require(
            _source(root) == (source, cases)
            and prev.bank._snapshot(folder) == before
            and prev._digest(binary, stamp) == pin,
            "ar231_drift",
        )
        return result

    if verify is None:
        with store.pending(root, out) as tmp:
            _capture(root, tmp, binary, stamp, plan(cases))
            raw = audit(tmp)
            store.publish(tmp / "summary.json", raw)
            require(store.locked(tmp / "summary.json") == raw, "ar231_write")
    else:
        prior = store.locked(out / "summary.json", verify)
        raw = audit(out)
        require(
            raw == prior == store.locked(out / "summary.json", verify), "ar231_mismatch"
        )
    return sha(raw)


def main(argv=None):
    p = exp.Parser(allow_abbrev=False, description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("binary_sha")
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        require(not args.verify or len(args.verify) == 1, "ar231_options")
        pin = run(
            args.root,
            args.native,
            args.binary_sha,
            args.verify[0] if args.verify else None,
        )
    except (
        exp.Invalid,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
    ) as exc:
        print(
            str(exc)
            if type(exc) is exp.Invalid and re.fullmatch("ar231_[a-z_]+", str(exc))
            else "ar231_invalid",
            file=sys.stderr,
        )
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
