"""OF10-R. Read one sealed synthetic stretch bank or compare its four readers."""

from pathlib import Path
import re
import sys

import numpy as np

import experiment as exp
import followup_pronunciation as base
import followup_pronunciation_compare as cross
import followup_stretch_reads_score as score
from boundary_audit import read
from experiment import require
from followup_pronunciation import MARGIN, aux, engines, of
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PLAN = "58052c47257e227a5e9e25879826782036fccc178f66d66a30b208a7f3ec6733"
READER = "fdb4618b23c87d0d8d301113f5b833499ebb13c1f180bebaa0618a218da311f8"
LIMIT = 2**20


def source():
    require(
        exp.digest(exp.LAB / "FOLLOWUP_STRETCH.md") == PLAN
        and exp.digest(exp.LAB / "FOLLOWUP_STRETCH_READS.md") == READER
        and MARGIN == 5120,
        "of10r_protocol",
    )
    src = base.source()
    for module in (
        "followup_stretch",
        "followup_stretch_reads",
        "followup_stretch_reads_score",
    ):
        src["files"][module + ".py"] = exp.digest(exp.LAB / (module + ".py"))
    return dict(src, stretch=PLAN, reader=READER)


def _producer(root, folder, pin):
    import followup_stretch

    require(
        Path(followup_stretch.__file__).resolve() == exp.LAB / "followup_stretch.py",
        "of10r_producer",
    )
    return followup_stretch.load_verified(root, folder, pin)


def _plan(root, folder, pin):
    require(
        folder.parent == root
        and folder == exp.outside(folder)
        and re.fullmatch(of.ep.DIGEST, pin),
        "of10r_source",
    )
    rows, report = _producer(root, folder, pin)
    bank = folder / "bank"
    raw = read(bank / "manifest.jsonl", LIMIT)
    require(
        report["schema"] == "nexa-of10-stretch-v1"
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False
        and re.fullmatch("[0-9a-f]{40}", report["source"]["git"])
        and sha(encode(report)) == pin
        and report["manifest"] == sha(raw)
        and len(rows) == len(score.GRID) == 48
        and raw == b"".join(map(encode, rows)),
        "of10r_manifest",
    )
    phrases = exp.corpus.phrases("tune")
    inputs, payloads = [], []
    for i, (r, (key, arm)) in enumerate(zip(rows, score.GRID, strict=True)):
        _, voice, item, _ = key.split("-")
        require(
            r.keys() == base.ROW
            and r["id"] == key + "-" + arm
            and r["source"] == key
            and r["condition"] == arm
            and r["applicable"] is True
            and r["item"] == of.ITEMS[int(item)]
            and r["text"] == phrases[int(item)][0]
            and type(r["voice"]) is int
            and r["voice"] == int(voice)
            and all(type(r[k]) is int for k in ("onset", "end", "samples"))
            and 0 <= r["onset"] < r["end"] <= r["samples"],
            "of10r_row",
        )
        signal = of.ep.pcm(read(bank / (r["id"] + ".wav"), LIMIT), r)
        start, end = max(0, r["onset"] - MARGIN), min(r["samples"], r["end"] + MARGIN)
        pcm = np.frombuffer(signal[start:end].tobytes(), dtype="<f4")
        digest = sha(pcm)
        inputs.append(
            dict(
                id=r["id"],
                interval=i,
                sha256=r["sha256"],
                samples=r["samples"],
                speech_samples=r["end"] - r["onset"],
                start=start,
                end=end,
                pcm=digest,
            )
        )
        payloads.append((pcm, digest))
    origin = dict(report=pin, git=report["source"]["git"], manifest=report["manifest"])
    return rows, inputs, payloads, origin


def _prepare(root, stretch, engine):
    rows, inputs, payloads, origin = _plan(root, *stretch)
    adapter, stamps = engines.identity(root, engine)
    context = dict(
        schema="nexa-of10-reads-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source(),
        stretch=origin,
        inputs=inputs,
        margin_samples=MARGIN,
        engine=engine,
        adapter=adapter,
    )
    return rows, payloads, context, stamps


def _read(root, out, stretch, engine, seal):
    pattern = rf"of10-reads-{engine}-[a-z0-9-]{{1,48}}"
    require(engine in engines.ENGINES, "of10r_engine")
    with of.ks._destination(root, out, seal, pattern):
        if seal is not None:
            columns, body = aux._files(out)
            require(sha(body) == seal, "of10r_seal")
            stats = parse(body)["resources"]
        rows, payloads, ctx, stamps = _prepare(root, stretch, engine)
        bank = stretch[0] / "bank"
        if seal is None:
            columns, stats = engines.generate(
                root, bank, engine, ctx["adapter"], payloads, ctx["inputs"]
            )
        texts, checked = engines.decode_columns(
            bank, engine, ctx["inputs"], columns, stats
        )
        result = dict(
            **ctx,
            files={k: sha(b) for k, b in columns.items()},
            resources=checked,
            analysis={k: score.evaluate(rows, v) for k, v in texts.items()},
        )
        raw = encode(result)
        require(len(raw) <= LIMIT and (seal is None or raw == body), "of10r_replay")
        _, _, after, again = _prepare(root, stretch, engine)
        require(encode(ctx) == encode(after) and stamps == again, "of10r_drift")
        if seal is None:
            out.mkdir(mode=0o700)
            for key, data in columns.items():
                of.ep.publish(out / (key + ".jsonl"), data)
            of.ep.publish(out / "report.json", raw)
        require(aux._files(out) == (columns, raw), "of10r_outputs")
        return result


def combine(reports):
    # OF8's join checks every descriptor, reader and paired slot. Adapt its
    # producer field only in memory. Bind hashes to the unmodified reports.
    checked = cross.combine(
        {k: dict(r, phones=r["stretch"]) for k, r in reports.items()}
    )
    checked["stretch"] = checked.pop("phones")
    return dict(
        checked,
        schema="nexa-of10-comparison-v1",
        reports={k: sha(encode(r)) for k, r in reports.items()},
        primary=score.primary(checked["slots"]),
    )


def _compare(root, out, stretch, paths, seal):
    with of.ks._destination(root, out, seal, r"of10-cross-[a-z0-9-]{1,48}"):
        if seal is not None:
            require(sha(cross._file(out)) == seal, "of10r_cross_pin")
        reports = {}
        for engine, (folder, pin) in paths.items():
            require(
                type(pin) is str and re.fullmatch(of.ep.DIGEST, pin), "of10r_reader_pin"
            )
            reports[engine] = _read(root, Path(folder), stretch, engine, pin)
        result = combine(reports)
        raw = encode(result)
        require(
            len(raw) <= LIMIT and source() == result["source"], "of10r_cross_source"
        )
        for engine, (folder, pin) in paths.items():
            columns, body = aux._files(Path(folder))
            require(
                sha(body) == pin == result["reports"][engine]
                and reports[engine]["files"] == {k: sha(v) for k, v in columns.items()},
                "of10r_cross_drift",
            )
        if seal is None:
            out.mkdir(mode=0o700)
            of.ep.publish(out / "report.json", raw)
        require(cross._file(out) == raw, "of10r_cross_replay")
        return result


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    pair = dict(nargs=2, metavar=("DIRECTORY", "SHA256"))
    parser.add_argument("--stretch", required=True, **pair)
    parser.add_argument("--engine", choices=engines.ENGINES)
    parser.add_argument("--verify", metavar="REPORT_SHA256")
    for name in engines.ENGINES:
        parser.add_argument("--" + name, **pair)
    a = parser.parse_args(argv)
    paths = {k: getattr(a, k) for k in engines.ENGINES if getattr(a, k)}
    stretch = (Path(a.stretch[0]), a.stretch[1])
    try:
        if a.engine:
            require(not paths, "of10r_mode")
            result = _read(a.root, a.out, stretch, a.engine, a.verify)
        else:
            require(paths.keys() == set(engines.ENGINES), "of10r_readers")
            result = _compare(a.root, a.out, stretch, paths, a.verify)
        print(sha(encode(result)))
        return 0
    except exp.Invalid as exc:
        reason = str(exc)
        print(
            "OF10-R rejected",
            reason if re.fullmatch("[a-z0-9_]{1,48}", reason) else "invalid",
            file=sys.stderr,
        )
    except Exception as exc:
        print("OF10-R rejected", type(exc).__name__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
