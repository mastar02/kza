"""Recheck all six EA1 grids against the pinned synthetic inputs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import boundary_audit as io
import boundary_trace as trace
import experiment as exp
import late_pressure_inputs as lp
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from rebind_reads import ADAPTERS, PROBE, same

ANCHOR = {
    "cur-tune": "29e98e63f94eef0905126e69291c727ada54a5fc6b7e2c68fedf270969bb63f2",
    "cur-guard": "ab3bde9a2e4ee85e7f676d6972658da9defe16b28e766c6e4e70d4df6c9a5d44",
    "cur-holdout": "237495c5d9fb765f17c441cbcc9a3b7b5dd3e68e3b84d60ceb99d01a49fd42cc",
    "h90-tune": "49b9702d7084bd8908688fd088d037b21afef77481f846909e758492039bf0c2",
    "h90-guard": "c1717ee4a2ddf7e0d67efee5ab0408104342424a7be25f8e54bde0a734be396e",
    "h90-holdout": "40730cb80a7a65372dcb0d16c74aa9d80d5a4013aeb4acf73c11664589e6fc97",
}
INPUT = "ecc5e60422213b6da2360d467fb34376d447336797bd3695e64ba7bac1387c0c"
BASE = "9240839a2361ce71a334b2ac659f7165ce97235e0fa302cae3ebe054ca8cddcb"
MAX = 24 * 2**20


def inputs(root, args):
    paths = {}
    trials = {}
    for name, label, commit, pin in args:
        require(
            re.fullmatch("[a-z]", name)
            and name not in trials
            and re.fullmatch("rc[0-9]{2,3}ea1" + name + "c[0-9]{1,2}", label)
            and re.fullmatch("[a-f0-9]{40}", commit)
            and re.fullmatch("[a-f0-9]{64}", pin),
            "ea1_args",
        )
        path = root / label
        body = io.read(path / "output.pins", 4096)
        require(sha(body) == pin and (name != "a" or pin == BASE), "ea1_pin")
        names = ["commit", "inputs.sha"]
        if name == "a":
            names.extend(sorted(k + ".scores.json" for k in lp.SPLITS))
        for ext in (".jsonl", ".jsonl.cache.json"):
            names.extend(sorted(k + ext for k in ANCHOR))
        expected = b""
        pins = {}
        for f in names:
            data = io.read(path / f, MAX)
            pins[f] = sha(data)
            expected += f"{pins[f]}  {f}\n".encode()
            paths[name, f] = path / f
        require(
            expected == body
            and pins["commit"] == sha((commit + "\n").encode())
            and pins["inputs.sha"] == INPUT,
            "ea1_producer",
        )
        trials[name] = dict(label=label, commit=commit, seal=pin, files=pins)
    require(trials.keys() >= {"a", "b"} and len(trials) <= 8, "ea1_count")
    return paths, trials


def cache(root, split, path):
    raw = io.read(path, MAX)
    pack = parse(raw)
    bank = pack["bank"]
    key = bank["key"]
    require(
        sha(
            json.dumps(
                bank, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
        )
        == pack["sha256"]
        and key["manifest"] == lp.binder.BANKS[split]
        and key["format"] == lp.binder.CACHE
        and key["adapter"] == [exp.digest(exp.ROOT / f) for f in ADAPTERS]
        and key["primary"] == lp.binder.PRIMARY
        and key["probe"] == PROBE
        and key["bank"] is True
        and key["rate"] == 16000
        and key["frame"] == 1280,
        "ea1_cache",
    )
    cases, info = lp.proof.bank(root / split)
    require(len(bank["waves"]) == info["cases"] == lp.SPLITS[split], "ea1_bank")
    for (uid, case), record in zip(cases.items(), bank["waves"], strict=True):
        wav = root / split / (uid + ".wav")
        require(wav.stat().st_nlink == 1, "ea1_wav")
        lp.read_wave(wav, case, record)
    return list(cases.values()), key, sha(raw)


def binding(meta, requested, stored, pin, digest, data, write):
    minimum = 0.8999999761581421 if requested["probe"] else None
    require(
        meta["mode"] == ("write" if write else "read")
        and meta["schema"] == lp.binder.CACHE
        and meta["parakeet"] == "live"
        and same(meta["requested"], requested)
        and same(meta["stored"], stored)
        and meta["cache_sha256"] == pin
        and meta["capture_sha256"] == digest
        and len(data) == meta["cases"]
        and sum(t["frames"] for t in data) == meta["frames"]
        and same(
            meta["policy"],
            dict(
                probe_delay_ms=0,
                probe_min=minimum,
                settle_ms=0,
                threshold=lp.binder.THRESHOLD,
            ),
        ),
        "ea1_recipe",
    )


def compare(root, args):
    require(exp.outside(root) == root and root.is_dir(), "ea1_root")
    paths, trials = inputs(root, args)
    src = exp.source()
    results = {}
    for split in lp.SPLITS:
        manifest, key, pin = cache(root, split, paths["a", split + ".scores.json"])
        for mode in ("cur", "h90"):
            name = mode + "-" + split
            raw = io.read(root / ("rc25pre2-" + name) / "capture.jsonl", MAX)
            require(sha(raw) == ANCHOR[name], "ea1_historical")
            ref = list(map(parse, raw.splitlines()))
            arms = {}
            for k in trials:
                data = io.read(paths[k, name + ".jsonl"], MAX)
                meta = io.read(paths[k, name + ".jsonl.cache.json"], MAX)
                require(
                    sha(data) == trials[k]["files"][name + ".jsonl"]
                    and sha(meta) == trials[k]["files"][name + ".jsonl.cache.json"],
                    "ea1_rows",
                )
                arms[k] = list(map(parse, data.splitlines()))
                binding(
                    parse(meta),
                    key if mode == "h90" else dict(key, probe=None),
                    key,
                    pin,
                    sha(data),
                    arms[k],
                    k == "a" and mode == "h90",
                )
            results[name] = trace.compare(manifest, ref, arms)
    require(
        src == exp.source() and (paths, trials) == inputs(root, args), "ea1_changed"
    )
    return dict(
        schema="nexa-ea1-report-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=src,
        historical=ANCHOR,
        trials=trials,
        grids=results,
    )


def run(root, args, out, seal=None):
    require(
        root == out.parent
        and exp.outside(out) == out
        and not out.is_symlink()
        and re.fullmatch(r"ea1-[a-z0-9-]+\.json", out.name),
        "ea1_output",
    )
    if seal is None:
        require(not out.exists(), "ea1_exists")
    else:
        require(sha(io.read(out, MAX)) == seal, "ea1_seal")
    data = encode(compare(root, args))
    require(len(data) <= MAX, "ea1_size")
    if seal is None:
        publish(out, data)
    require(
        io.read(out, MAX) == data and (seal is None or sha(data) == seal), "ea1_drift"
    )
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", action="append", nargs=4, required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.arm, a.out, a.verify))
    except Invalid as exc:
        code = exc.args[0] if len(exc.args) == 1 else None
        print(
            code
            if type(code) is str and re.fullmatch("ea1_[a-z_]{1,40}", code)
            else "invalid"
        )
        return 2
    except Exception:
        print("ea1_failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
