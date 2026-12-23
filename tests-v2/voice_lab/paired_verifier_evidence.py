"""HP1064. Reopen the original synthetic HP1043 campaign, without inference.

The index and acquisition receipts were sealed before the new score existed.
The two readers of this archive are separate checkouts. Put FT63's lab and
workers first on PYTHONPATH, then the evaluator's lab. Run with -BsuP.
Refuse a new run or replacement results with the same shape. Repeating the
experiment on fresh inputs requires a separate, independently sealed index.
"""

from itertools import product
from pathlib import Path
import re

from experiment import Invalid, require
from hybrid_run import encode, sha
import paired_verifier_bank as bank
import paired_verifier_run as replay
from paired_verifier_source import ORDERS, VIEWS
import profile_stage as stage

FT63 = "e0666a4b9975b29eaa47468674655dffd1667907"
GENERATOR = "407e14c9c35a7e61ff3b6c8e3f6a8cd766eef2bd"
HOUSE = "8f2df03ca41ade70a557b9e7411f81f4f336377adb0ebbec32ee0ba90a7d04ec"
INDEX = "e31352c76875a790ec59c28c5a0cf919416afa22092729d4fbf511f51cfc7de6"
RECEIPTS = {
    "forward": (
        "rc1038fwd2.jsonl",
        "31bbad25685bff45b6ba97900db577e5f5d74b52881cae8f0cdb36584898b064",
    ),
    "reverse": (
        "rc1038rev2.jsonl",
        "9192b90a5867038f75fc4bf22c033b755e56ce47699c669973b0fdf13f437b19",
    ),
}
ARCHIVE = "rc1043house1-house"
FILES = frozenset("-".join(p) + ".jsonl" for p in product(ORDERS, VIEWS, VIEWS))


def _origin(scorer):
    lab = Path(__file__).parent
    root = lab.parents[1]
    git = replay.echo.git
    exp = replay.echo.exp
    modules = (bank, bank.src, replay, replay.cpu)
    historical = (replay.echo, replay.effects, replay.fj, stage)
    require(
        root != exp.ROOT
        and lab == lab.resolve(strict=True) == root / "tests-v2/voice_lab"
        and Path(scorer) == lab / "paired_verifier_score.py"
        and all(Path(m.__file__) == lab / (m.__name__ + ".py") for m in modules)
        and all(Path(m.__file__) == exp.LAB / (m.__name__ + ".py") for m in historical)
        and git(exp.ROOT, "rev-parse", "HEAD") == FT63
        and Path(git(root, "rev-parse", "--show-toplevel")) == root
        and not git(root, "status", "--porcelain", "--untracked-files=all"),
        "hp1064_origin",
    )
    protocol = lab / "PAIRED_VERIFIER.md"
    files = [
        Path(scorer),
        Path(__file__),
        protocol,
        *(Path(m.__file__) for m in modules),
    ]
    git(
        root,
        "ls-files",
        "--error-unmatch",
        "--",
        *(str(p.relative_to(root)) for p in files),
    )
    rev = git(root, "rev-parse", "HEAD")
    require(
        re.fullmatch("[0-9a-f]{40}", rev)
        and all(p.is_file() and not p.is_symlink() for p in files)
        and exp.digest(protocol) == bank.src.PROTOCOL,
        "hp1064_evaluator",
    )
    return rev


def _archive(root):
    stage.private(root, folder=True)
    source = stage.locked(root / "hp1037-a.json", bank.PIN)
    receipts = {
        order: stage.locked(root / name, pin) for order, (name, pin) in RECEIPTS.items()
    }
    folder = root / ARCHIVE
    stage.private(folder, folder=True)
    require(
        {p.name for p in folder.iterdir()} == FILES | {"index.json"}, "hp1064_files"
    )
    raw = stage.locked(folder / "index.json", INDEX)
    index = stage.record(raw, "hp1064_index")
    require(
        type(index) is dict
        and index.get("schema") == "hp1043-v1"
        and index.get("synthetic_only") is True
        and index.get("ft63") == FT63
        and index.get("hp") == GENERATOR
        and index.get("house") == HOUSE
        and index.get("bank") == sha(source)
        and index.get("verifier") == {o: sha(b) for o, b in receipts.items()}
        and all(replay._keys(index.get(k), FILES) for k in ("inputs", "outputs"))
        and raw == encode(index),
        "hp1064_index",
    )
    stored = {k: stage.locked(folder / k, pin) for k, pin in index["outputs"].items()}
    return source, receipts, index["inputs"], stored


def reopen(root: Path, binary: Path, scorer):
    """Recompute every projection from the pinned historical bytes only."""
    try:
        head = _origin(scorer)
        source, receipts, inputs, stored = original = _archive(root)
        rows, answers, files, actual, columns = replay.replay(
            root, binary, HOUSE, source, receipts.copy(), stored=stored.copy()
        )
        require(stored == files and inputs == actual, "hp1064_replay")
        require(
            original == _archive(root) and head == _origin(scorer), "hp1064_changed"
        )
    except OSError:
        raise Invalid("hp1064_archive") from None
    evidence = dict(
        index=INDEX,
        bank=bank.PIN,
        protocol=bank.src.PROTOCOL,
        house=HOUSE,
        ft63=FT63,
        generator=GENERATOR,
        evaluator=head,
        verifier={
            o: dict(receipt=name, sha256=pin) for o, (name, pin) in RECEIPTS.items()
        },
    )
    return source, rows, answers, columns, evidence
