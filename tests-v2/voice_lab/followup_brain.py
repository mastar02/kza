"""OF6-B: bind only the sealed synthetic capture and the two measured Turbo outputs."""

from pathlib import Path
import re

import experiment as exp
import followup_audio as of
from experiment import require
from hybrid_run import encode, sha


def matrix(cases, events, columns, report):
    require(
        tuple(cases) == of.KEYS
        and report["production_authorized_by_report"] is False
        and report["synthetic_only"] is True,
        "of6b_scope",
    )
    pairs = of._pairs(events, columns)
    lines = []
    for arm in of.TRIALS:
        for key, event in zip(cases, events[arm], strict=True):
            clip = event["clip"]
            require(
                event["id"] == key
                and clip is not None
                and clip["tail"] == "quiet"
                and clip["parent_match"] is True
                and clip["kind"] == 3
                and clip["room"] == "living"
                and clip["epoch"] == 0,
                "of6b_missing_native",
            )
            reads = pairs[arm].get(key, [])
            require(len(reads) == 2, "of6b_incomplete_pair")
            item = of.ITEMS[int(key.split("-")[2])]
            lines.append(
                encode(dict(id=key, arm=arm, item=item, clip=clip, reads=reads))
            )
    require(len(lines) == 72, "of6b_count")
    return b"".join(lines)


def project(root, out, dest, capture, seal):
    require(
        dest.parent == root
        and dest == exp.outside(dest)
        and re.fullmatch(r"of6-brain-[a-z0-9-]{1,48}\.jsonl", dest.name)
        and not dest.exists()
        and not dest.is_symlink(),
        "of6b_output",
    )
    data = matrix(*of.load_verified(root, out, capture, seal))
    of.ep.publish(dest, data)
    require(of.ep.read(dest, 2**20) == data, "of6b_publication")
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--capture", nargs=3, required=True, metavar=("FILE", "COMMIT", "SHA256")
    )
    p.add_argument("--verify", required=True, metavar="REPORT_SHA256")
    args = p.parse_args(argv)
    try:
        print(project(args.root, args.out, args.dest, tuple(args.capture), args.verify))
        return 0
    except Exception:
        print("OF6-B rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
