"""FT67. Frozen phonetic wake test on the first pause of synthetic BA1.

Score every distinct existing crop in both orders before joining any labels.
A margin comparison cannot retroactively authorize an unverified delivery.
"""

import os
from pathlib import Path
import resource
import sys

from activity_pcm import _units
import delivery_edges as edges
import delivery_margins as margins
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_run as journey
import p12_increment as phonetic
import p12_increment_inputs as ipa
import profile_stage as stage

EVIDENCE = "5115407b74a93846b76ea70926268e58e36770db764af2eef8d3ff978790a7c6"
COUNT = 4459
FOLDER = "ft67-ipa1"
INDEX = "index.json"
ORDERS = ("forward.json", "reverse.json")
REPORT = "totals.json"


def _samples(pcm):
    require(type(pcm) is dict and len(pcm) == COUNT, "ft67_distinct")
    result = []
    for key, p in pcm.items():
        raw = _units(p, publication=False).astype("<i2").tobytes()
        require(sha(p.tobytes()) == key and 2 * p.size == len(raw), "ft67_pcm")
        result.append(ipa.Sample(key, raw))
    return result


def _inventory(root):
    cases, ledger, base, pcm, layout = edges.load(root)
    samples = _samples(pcm)
    clips = [(s.key, sha(s.pcm), len(s.pcm) // 2) for s in samples]
    require(
        sha(encode([cases, ledger, base, clips, list(layout.items())])) == EVIDENCE
        and list(cases) == list(layout) == list(base) == list(ledger)
        and {
            v["key"]
            for row in layout.values()
            for v in row["views"].values()
            if v is not None
        }
        == pcm.keys(),
        "ft67_inputs",
    )
    return cases, base, layout, samples


def _source(root):
    paths = ipa.checked_models(root)
    source = exp.source()
    files = [
        Path(m.__file__).resolve()
        for m in (ipa, phonetic, phonetic.ipa, edges, margins, sys.modules[__name__])
    ]
    require(all(p.is_file() and p.parent == exp.LAB for p in files), "ft67_files")
    return paths, dict(
        schema="ft67-ipa-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source,
        code={p.name: exp.digest(p) for p in files},
        inputs=EVIDENCE,
        fit=ipa.FIT,
        models=phonetic.ipa.PINS,
        rule=vars(ipa.RULE),
        count=COUNT,
        provider="CPUExecutionProvider",
        threads=2,
        order=list(ORDERS),
    )


def _locked(path, pin):
    require(identity.digest(pin), "ft67_pin")
    raw = stage.locked(path, pin)
    data = stage.record(raw, "ft67_json")
    require(encode(data) == raw, "ft67_bytes")
    return data


def _restore(folder, pin, plan):
    stage.private(folder, folder=True)
    names = (*ORDERS, REPORT)
    paths = {k: folder / k for k in (*names, INDEX)}
    before = exp.stamps(paths)
    require(set(paths.values()) == set(folder.iterdir()), "ft67_files")
    index = _locked(paths[INDEX], pin)
    seals = index["outputs"]
    require(
        type(seals) is dict
        and seals.keys() == set(names)
        and encode(index["plan"]) == encode(plan),
        "ft67_plan",
    )
    rows = {k: _locked(paths[k], seals[k]) for k in names}
    require(
        before == exp.stamps(paths) and set(paths.values()) == set(folder.iterdir()),
        "ft67_storage",
    )
    return [rows[k] for k in ORDERS], index["peak_rss_kib"], rows[REPORT]


def _metrics(cases, base, layout, samples, runs):
    changes = phonetic.contrast(samples, *runs)
    return dict(changes=changes, **margins.report(cases, base, layout, *runs))


def _files(plan, runs, peak, totals):
    require(type(peak) is int and peak > 0, "ft67_memory")
    files = {k: encode(row) for k, row in zip(ORDERS, runs, strict=True)}
    files[REPORT] = encode(totals)
    files[INDEX] = encode(
        dict(
            plan=plan,
            peak_rss_kib=peak,
            outputs={k: sha(raw) for k, raw in files.items()},
        )
    )
    require(all(0 < len(v) <= stage.LIMIT for v in files.values()), "ft67_size")
    return files


def run(root, *, preflight=False, verify=None):
    require(
        type(preflight) is bool
        and (verify is None or (not preflight and identity.digest(verify))),
        "ft67_mode",
    )
    node = stage.private(root, folder=True)
    folder = root / FOLDER
    require(preflight or verify is not None or not os.path.lexists(folder), "ft67_new")
    paths, plan = _source(root)
    data = _inventory(root)
    if preflight:
        require((paths, plan) == _source(root), "ft67_preflight")
        return sha(encode(plan))
    samples = data[-1]
    if verify is None:
        runs = [
            phonetic.pass_once(samples, paths, reverse) for reverse in (False, True)
        ]
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            peak = (peak + 1023) // 1024
    else:
        runs, peak, prior = _restore(folder, verify, plan)
    totals = _metrics(*data, runs)
    files = _files(plan, runs, peak, totals)
    pin = sha(files[INDEX])
    # Rebuild the full inventory after inference, including the unused
    # references and incomplete margins. labels are outside the model.
    del data, samples
    _inventory(root)
    require(
        (paths, plan) == _source(root)
        and os.path.samestat(node, stage.private(root, folder=True)),
        "ft67_drift",
    )
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(verify == pin and encode(prior) == files[REPORT], "ft67_verify")
    require(
        encode(_restore(folder, pin, plan)) == encode([runs, peak, totals]),
        "ft67_check",
    )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        with journey._evidence():
            print(run(args.root, preflight=args.preflight, verify=args.verify))
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        print("ft67_invalid", file=sys.stderr)
    except Exception:
        print("ft67_failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
