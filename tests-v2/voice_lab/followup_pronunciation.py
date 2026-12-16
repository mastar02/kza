"""OF8-R. Read the sealed pronunciation bank, without any native turn or action."""

from pathlib import Path
import re
import sys

import numpy as np

import experiment as exp
import followup_audio as of
import followup_aux as aux
import followup_pronunciation_engines as engines
import followup_pronunciation_score as score
from boundary_audit import read
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PLAN = "d120a22788a7c056a7d3245eb6fe13e25372eed76f2016b0784106e3e2a5cdd2"
MARGIN = 320 * 16
RECIPE_FILES = (
    "followup_phones.py",
    "followup_pronunciation.py",
    "followup_pronunciation_engines.py",
    "followup_pronunciation_score.py",
    "followup_pronunciation_compare.py",
    "boundary_reads.py",
    "factor_reads.py",
    "measure.py",
    "corpus.py",
    "bridge_admission_inputs.py",
    *aux.FILES,
)
ROW = set(
    "id source condition item voice text applicable samples onset end sha256".split()
)


def source():
    require(exp.digest(exp.LAB / "FOLLOWUP_PRONUNCIATION.md") == PLAN, "of8r_protocol")
    return dict(
        **exp.source(),
        files={n: exp.digest(exp.LAB / n) for n in RECIPE_FILES},
        protocol=PLAN,
    )


def _phones(root, folder, seal):
    # The bank verifier has no dependency on the synthesizer.
    import followup_phones

    require(
        Path(followup_phones.__file__).resolve() == exp.LAB / "followup_phones.py",
        "of8r_producer",
    )
    return followup_phones.load_verified(root, folder, seal)


def _check(row, key, condition, phrases):
    _, voice, index, _ = key.split("-")
    item = of.ITEMS[int(index)]
    original = phrases[int(index)][0]
    reference = original
    if item != "bare_off":
        if condition == "body":
            reference = original.removeprefix("Nexa, ")
        if condition == "period":
            reference = original.replace("Nexa, ", "Nexa. ", 1)
    require(
        row.keys() == ROW
        and row["id"] == key + "-" + condition
        and row["condition"] == condition
        and row["source"] == key
        and row["item"] == item
        and row["text"] == reference
        and row["applicable"] is (item != "bare_off")
        and type(row["voice"]) is int
        and row["voice"] == int(voice)
        and all(type(row[k]) is int for k in ("samples", "onset", "end"))
        and 0 <= row["onset"] < row["end"] <= row["samples"]
        and re.fullmatch(of.ep.DIGEST, row["sha256"]),
        "of8r_row",
    )


def _plan(root, folder, seal):
    require(
        folder.parent == root
        and folder == exp.outside(folder)
        and re.fullmatch(of.ep.DIGEST, seal),
        "of8r_source",
    )
    rows, report = _phones(root, folder, seal)
    bank = folder / "bank"
    raw = read(bank / "manifest.jsonl", 2**20)
    require(
        report["schema"] == "nexa-of8-phones-v1"
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False
        and re.fullmatch("[0-9a-f]{40}", report["source"]["git"])
        and sha(encode(report)) == seal
        and report["manifest"] == sha(raw)
        and len(rows) == len(score.GRID) == 48
        and raw == b"".join(map(encode, rows)),
        "of8r_manifest",
    )
    descriptors, payloads, controls = [], [], {}
    phrases = exp.corpus.phrases("tune")
    for i, (row, (key, cond)) in enumerate(zip(rows, score.GRID, strict=True)):
        _check(row, key, cond, phrases)
        signal = of.ep.pcm(read(bank / (row["id"] + ".wav"), 2**20), row)
        start = max(0, row["onset"] - MARGIN)
        end = min(row["samples"], row["end"] + MARGIN)
        pcm = np.frombuffer(signal[start:end].tobytes(), dtype="<f4")
        pin = sha(pcm)
        if not row["applicable"]:
            spec = (row["sha256"], start, end, pin)
            require(controls.setdefault(key, spec) == spec, "of8r_control")
        descriptors.append(
            dict(
                id=row["id"],
                interval=i,
                sha256=row["sha256"],
                samples=row["samples"],
                start=start,
                end=end,
                pcm=pin,
            )
        )
        payloads.append((pcm, pin))
    origin = dict(report=seal, git=report["source"]["git"], manifest=report["manifest"])
    return rows, descriptors, payloads, origin


def _inputs(root, folder, pin, engine):
    rows, descriptors, payloads, origin = _plan(root, folder, pin)
    adapter, stamps = engines.identity(root, engine)
    context = dict(
        schema="nexa-of8-reads-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source(),
        phones=origin,
        inputs=descriptors,
        margin_samples=MARGIN,
        engine=engine,
        adapter=adapter,
    )
    return rows, payloads, context, stamps


def _run(root, out, folder, pin, engine, seal):
    require(engine in engines.ENGINES, "of8r_engine")
    with of.ks._destination(root, out, seal, rf"of8-reads-{engine}-[a-z0-9-]{{1,48}}"):
        if seal is not None:
            columns, archived = aux._files(out)
            require(sha(archived) == seal, "of8r_pin")
            resources = parse(archived)["resources"]
        rows, payloads, context, stamps = _inputs(root, folder, pin, engine)
        bank = folder / "bank"
        if seal is None:
            columns, resources = engines.generate(
                root, bank, engine, context["adapter"], payloads, context["inputs"]
            )
        texts, checked = engines.decode_columns(
            bank, engine, context["inputs"], columns, resources
        )
        report = dict(
            **context,
            files={k: sha(b) for k, b in columns.items()},
            resources=checked,
            analysis={name: score.evaluate(rows, pair) for name, pair in texts.items()},
        )
        body = encode(report)
        require(
            len(body) <= 2**20 and (seal is None or body == archived), "of8r_replay"
        )
        _, _, after, again = _inputs(root, folder, pin, engine)
        require(encode(context) == encode(after) and stamps == again, "of8r_drift")
        if seal is None:
            out.mkdir(mode=0o700)
            for order, data in columns.items():
                of.ep.publish(out / (order + ".jsonl"), data)
            of.ep.publish(out / "report.json", body)
        require(aux._files(out) == (columns, body), "of8r_outputs")
        return report


def load_verified(root, out, folder, pin, engine, seal):
    """Rebuild the whole report without invoking a decoder."""
    require(type(seal) is str and re.fullmatch(of.ep.DIGEST, seal), "of8r_seal")
    return _run(root, out, folder, pin, engine, seal)


def parser(description):
    p = exp.Parser(description=description, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--phones", nargs=2, metavar=("DIRECTORY", "SHA256"), required=True)
    p.add_argument("--verify", metavar="REPORT_SHA256")
    return p


def invoke(command):
    try:
        report = command()
        print(sha(encode(report)))
        return 0
    except exp.Invalid as error:
        message = str(error)
        print(
            "OF8-R rejected",
            message if re.fullmatch("[a-z0-9_]{1,48}", message) else "invalid",
            file=sys.stderr,
        )
    except Exception as error:
        print("OF8-R rejected", type(error).__name__, file=sys.stderr)
    return 2


def main(argv=None):
    p = parser(__doc__)
    p.add_argument("--engine", choices=engines.ENGINES, required=True)
    a = p.parse_args(argv)
    folder, pin = a.phones
    run = _run if a.verify is None else load_verified
    return invoke(lambda: run(a.root, a.out, Path(folder), pin, a.engine, a.verify))


if __name__ == "__main__":
    raise SystemExit(main())
