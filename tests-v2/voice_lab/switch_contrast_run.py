"""WK356. Contrast fixed lexical decisions on synthetic BA15 first deliveries.

Use GR5 to reconstruct the catalogue, separate VD54 CPU environments to
acquire and re-open the Sherpa reports, then WT102 to verify all receipts
and score. Supply the expected digests independently in the plan order.
No routing, playback, HA, online model lookup or private input.
"""

import os
from pathlib import Path
import re
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import switch_contrast_audio as a

ORIGIN = "80e82b51e0aae8a2e4d43b0cc3c6f6440495cdca"
ACQUISITION = "5d50f9fe0ae3b285c303a8e161ea56bcd6c82d16"
BASE = "ec5d8093bcb7ca9fdfcae92e4322c5d6317aea33"
HISTORY = "f3a0bf7cf5299269e76120531f97af406243dc4c4c683bd6c22fd7a5f9301b47"
PREVIOUS = "802a2711c26b4b599346bb8ead52974509d70b5dca5e9d8cfcfcba662297720f"
CALENDAR = "9eddf90504f562f790904820b0d8c4725bbe046922337fe4f4082a9f0fc253cb"
CATALOG = "wk356-catalog"
SHERPA = "wk356-sherpa-"
OUT = "wk356-results"
NAMES = ("cohere", "nano")
TITLES = (
    CATALOG,
    *(a.PAGES + order + "-" + arm for order, arm in a.STEPS),
    *(SHERPA + k for k in NAMES),
)
FILES = {
    "switch_contrast_audio.py": "94b119881126cb408a7ac47b782f828934d12c183858b6630b0a1f1adcf9f083",
    "switch_contrast_inputs.py": "e5ce352f2370cb4962001392aa75503d33a248b876b87de8035726e1abe6cd2b",
    "switch_contrast_score.py": "f32a433f43afb715c138a4a4669b7b9035d8c73cf0bec6d8a2cb0b29da7d2952",
    "switch_contrast_sherpa.py": "f8dcbb0d5fe0b10781745af251b2de5ef98512bfdbb3781e971669ad544399a2",
    "lost_switch_words.py": "469e3daffc04a57ca472d795dd4d6a9322f6f54962dbeaf336278d86d5a13587",
}


def _start(root):
    state = a._source()
    require(
        Path(__file__).parent == a.HERE
        and a._git("merge-base", BASE, state["driver"]) == BASE
        and all(exp.digest(a.HERE / k) == v for k, v in FILES.items()),
        "wk356_files",
    )
    stage.locked(root / "wn13-score1/index.json", HISTORY)
    stage.locked(root / "wk352-switch/summary.json", PREVIOUS)
    return dict(
        **state, run=exp.digest(Path(__file__)), previous=PREVIOUS, history=HISTORY
    )


def _publish(root, name, pin, build):
    stage.private(root, folder=True)
    out = root / name
    if pin is None:
        require(not os.path.lexists(out), "wk356_existing")
        prior = None
    else:
        prior = a._open(out, pin)
    start = _start(root)
    pcm = a.load(root)
    raw = build(start, pcm, prior)
    require(start == _start(root), "wk356_driver")
    a._check(pcm, {k: x.size for k, x in a.load(root).items()})
    return a._finish(root, out, raw, prior)


def _catalog_doc(source, rows):
    return encode(
        dict(
            schema="nexa-wk356-catalog-v1",
            **a.STATUS,
            source=source,
            calendar=CALENDAR,
            origin=ORIGIN,
            rows=rows,
        )
    )


def _field(doc, key, kind, reason):
    require(type(doc) is dict and type(doc.get(key)) is kind, reason)
    return doc[key]


def catalog(root, verify=None):
    import literal_delivery_compare as parent
    import literal_delivery_inputs as w
    import switch_contrast_inputs as ref

    def build(source, pcm, _):
        before = parent._source()
        require(
            before["analysis"] == ORIGIN
            and w is ref.wn13
            and w.gr is ref.gr
            and w.gr.INTERVALS == CALENDAR,
            "wk356_environment",
        )
        bank = w.gr.inventory(root)
        raw = stage.locked(root / w.INDEX, a.MANIFEST)
        require(
            list(pcm) == bank.keys
            and len(bank.keys) == len(bank.pcm)
            and all(
                pcm[k].tobytes() == x.tobytes()
                for k, x in zip(bank.keys, bank.pcm, strict=True)
            )
            and encode(w.manifest(bank.keys, bank.pcm))
            == encode(
                _field(
                    stage.record(raw, "wk356_input"), "manifest", dict, "wk356_input"
                )
            ),
            "wk356_bank_pcm",
        )
        rows = ref.rows(bank)
        require(parent._source() == before, "wk356_bank_change")
        return _catalog_doc(source, rows)

    return _publish(root, CATALOG, verify, build)


def _witness_doc(source, name, pcm, payload):
    import switch_contrast_sherpa as witness

    context = _field(payload, "context", dict, "wk356_witness")
    run = _field(payload, "run", dict, "wk356_witness")
    expected = dict(
        schema="nexa-synthetic-wk356-sherpa-v1",
        name=name,
        context=context,
        rows_sha256=a.ROWS,
        run=run,
        run_sha256=sha(encode(run)),
    )
    require(
        type(name) is str
        and name in NAMES
        and sha(encode(context)) == witness.CONTEXT[name]
        and encode(payload) == encode(expected),
        "wk356_witness",
    )
    first, metrics = witness.vd._check_inference(name, run, pcm)
    back, _ = witness.vd._review(name, run["passes"][1], pcm, reversed(pcm))
    texts = {
        k: [d[i]["text"] for i in pcm]
        for k, d in (("forward", first), ("reverse", back))
    }
    raw = encode(
        dict(
            schema="nexa-wk356-witness-v1",
            **a.STATUS,
            source=source,
            payload=payload,
            metrics=metrics,
            texts=texts,
        )
    )
    return raw, texts, metrics


def sherpa(root, name, verify=None):
    import switch_contrast_sherpa as witness

    require(type(name) is str and name in NAMES, "wk356_name")

    def build(source, pcm, prior):
        payload = (
            witness.acquire(root, name, pcm)
            if prior is None
            else _field(
                stage.record(prior, "wk356_saved"), "payload", dict, "wk356_saved"
            )
        )
        texts, metrics = witness.verify(root, name, pcm, payload)
        raw, again, cost = _witness_doc(source, name, pcm, payload)
        require(encode([texts, metrics]) == encode([again, cost]), "wk356_projection")
        return raw

    return _publish(root, SHERPA + name, verify, build)


def _cell(raw, spec, pcm, order, arm):
    d = stage.record(raw, "wk356_ct2")
    expected = dict(
        driver=ACQUISITION,
        plan=a.PLAN,
        code=FILES["switch_contrast_audio.py"],
        pcm=a.MANIFEST,
    )
    payload = _field(d, "payload", dict, "wk356_ct2")
    require(
        raw == a._receipt(expected, spec, pcm, order, arm, payload), "wk356_rebuilt"
    )
    lookup = {v["key"]: v["text"] for v in payload["rows"]}
    require(
        len(lookup) == len(payload["rows"]) == len(pcm) and lookup.keys() == pcm.keys(),
        "wk356_read_keys",
    )
    clocks = dict(
        load_ns=payload["load_ns"],
        rss_kib=payload["rss_kib"],
        all=d["all"],
        first=d["first"],
        rest=d["rest"],
    )
    return [lookup[k] for k in pcm], clocks


def _pins(pins):
    require(
        type(pins) in (tuple, list)
        and len(pins) == len(TITLES) == 9
        and all(type(x) is str and re.fullmatch(r"[a-f0-9]{64}", x) for x in pins)
        and len(set(pins)) == len(pins),
        "wk356_pins",
    )
    return dict(zip(TITLES, pins, strict=True))


def _contrast(source, pcm, read, spec, pins):
    import switch_contrast_score as score

    raw = read(CATALOG)
    rows = _field(stage.record(raw, "wk356_rows"), "rows", dict, "wk356_rows")
    require(
        raw == _catalog_doc(source, rows)
        and score.WITNESSES == NAMES
        and score.COUNT == len(pcm),
        "wk356_catalog",
    )
    columns = {arm: {} for arm in score.CT2}
    costs = {arm: {} for arm in score.CT2}
    for order, arm in a.STEPS:
        raw = read(a.PAGES + order + "-" + arm)
        columns[arm][order], costs[arm][order] = _cell(raw, spec, pcm, order, arm)
    diagnostics = {}
    for name in NAMES:
        raw = read(SHERPA + name)
        payload = _field(
            stage.record(raw, "wk356_sherpa"), "payload", dict, "wk356_sherpa"
        )
        body, columns[name], costs[name] = _witness_doc(source, name, pcm, payload)
        require(body == raw, "wk356_verification")
        diagnostics[name] = costs[name]["diagnostics"]["non_eos_fallbacks"]
    result = score.report(rows, columns, diagnostics)
    return encode(
        dict(
            schema="nexa-wk356-v1",
            **a.STATUS,
            source=source,
            reader_sha256=sha(encode(spec)),
            seals=pins,
            primary=score.PRIMARY,
            historical="turbo",
            costs=costs,
            contrast=result,
        )
    )


def evaluate(root, binary, pins, verify=None):
    import lost_replay as engine

    sealed = _pins(pins)

    def read(k):
        return a._open(root / k, sealed[k])

    def build(source, pcm, _):
        before = engine._source(root, binary)
        require(before[1]["reader"] == a.READER, "wk356_engine")
        raw = _contrast(source, pcm, read, before[1], sealed)
        for key in sealed:
            read(key)
        require(before == engine._source(root, binary), "wk356_engine_changed")
        return raw

    return _publish(root, OUT, verify, build)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="append")
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("catalog", allow_abbrev=False)
    s = sub.add_parser("sherpa", allow_abbrev=False)
    s.add_argument("name", choices=NAMES)
    t = sub.add_parser("score", allow_abbrev=False)
    t.add_argument("binary", type=Path)
    t.add_argument("pins", nargs=9)
    old = os.umask(0o077)
    try:
        args = p.parse_args(argv)
        [prior] = args.verify or [None]
        if args.mode == "catalog":
            pin = catalog(args.root, prior)
        elif args.mode == "sherpa":
            pin = sherpa(args.root, args.name, prior)
        else:
            pin = evaluate(args.root, args.binary, args.pins, prior)
        print(pin)
        return 0
    except (Exception, KeyboardInterrupt):
        print("WK356 contrast failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())
