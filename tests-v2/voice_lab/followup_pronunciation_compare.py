"""OF8-R. Display the five fixed views side by side, without voting."""

from pathlib import Path
import stat

import followup_pronunciation as lab
from experiment import require
from hybrid_run import encode, sha


def combine(reports):
    require(reports.keys() == set(lab.engines.ENGINES), "of8r_engines")
    anchor = reports["turbo"]
    views = {}
    for name, report in reports.items():
        names = lab.aux.score.VIEWS if name == "turbo" else (name,)
        require(
            report["engine"] == name
            and report["analysis"].keys() == set(names)
            and all(
                encode(report[k]) == encode(anchor[k])
                for k in ("source", "phones", "inputs", "margin_samples")
            ),
            "of8r_comparison",
        )
        views.update(report["analysis"])
    require(views.keys() == set(lab.engines.READERS), "of8r_views")
    slots = []
    for i, d in enumerate(anchor["inputs"]):
        cells = {k: v["slots"][i] for k, v in views.items()}
        first = cells["turbo"]
        fields = (
            "id",
            "source",
            "condition",
            "voice",
            "item",
            "applicable",
            "expected_name",
        )
        require(
            d["id"] == first["id"]
            and all(all(c[k] == first[k] for k in fields) for c in cells.values()),
            "of8r_unpaired",
        )
        slots.append(
            dict(
                **{k: first[k] for k in fields},
                views={
                    name: {
                        k: c[k]
                        for k in (*lab.score.ORDERS, "order_changed", "words_changed")
                    }
                    for name, c in cells.items()
                },
            )
        )
    require(
        len(slots) == 48 and all(len(v["slots"]) == 48 for v in views.values()),
        "of8r_slots",
    )
    return dict(
        schema="nexa-of8-comparison-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        reports={k: sha(encode(r)) for k, r in reports.items()},
        source=anchor["source"],
        phones=anchor["phones"],
        intervals=sha(encode(anchor["inputs"])),
        slots=slots,
        metrics={
            k: {n: v for n, v in view.items() if n != "slots"}
            for k, view in views.items()
        },
    )


def _file(out):
    lab.of.ks.ks._directory(out)
    path = out / "report.json"
    require(
        list(out.iterdir()) == [path] and stat.S_IMODE(path.lstat().st_mode) == 0o600,
        "of8r_cross_inventory",
    )
    return lab.read(path, 2**20)


def run(root, out, phones, inputs, seal=None):
    with lab.of.ks._destination(root, out, seal, r"of8-cross-[a-z0-9-]{1,48}"):
        if seal is not None:
            require(sha(_file(out)) == seal, "of8r_cross_seal")
        folder, pin = phones
        reports = {
            name: lab.load_verified(root, Path(path), Path(folder), pin, name, digest)
            for name, (path, digest) in inputs.items()
        }
        result = combine(reports)
        raw = encode(result)
        require(
            len(raw) <= 2**20 and result["source"] == lab.source(), "of8r_cross_source"
        )
        # The first column must still be the one measured when the last
        # model finished verification. Only re-read files, never inference.
        for name, (path, digest) in inputs.items():
            columns, body = lab.aux._files(Path(path))
            require(
                sha(body) == digest == result["reports"][name]
                and reports[name]["files"] == {k: sha(b) for k, b in columns.items()},
                "of8r_cross_drift",
            )
        if seal is None:
            out.mkdir(mode=0o700)
            lab.of.ep.publish(out / "report.json", raw)
        require(_file(out) == raw, "of8r_cross_reproduce")
        return result


def main(argv=None):
    parser = lab.parser(__doc__)
    for name in lab.engines.ENGINES:
        parser.add_argument(
            "--" + name, nargs=2, metavar=("DIRECTORY", "SHA256"), required=True
        )
    args = parser.parse_args(argv)
    inputs = {k: getattr(args, k) for k in lab.engines.ENGINES}
    return lab.invoke(
        lambda: run(args.root, args.out, args.phones, inputs, args.verify)
    )


if __name__ == "__main__":
    raise SystemExit(main())
