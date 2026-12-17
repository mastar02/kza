"""AC7. Rebuild all inputs from the sealed synthetic acquisition, outside Git."""

import os
from pathlib import Path
import stat
import tempfile

import activity_pcm as pcm
import activity_run as ac5
import experiment as exp
import profile_bind as binding
import profile_reads as turbo
import q17_tape as tape
import trial_bounds as ac6
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

BRAIN = "be63d61d21899dd0cd4fea84625d289a9c56b1d3"
PRODUCER = "713521ad718691b4f8530760796bcf12ceecb8c9"
READ_FILE = "ac7-turbo-rc49ac7r2.json"
READ_PIN = "635ba26b80dbf657777f7a2e363c5a25d5e3ca60aa6bb9ad3794d55173037e78"
SUITES = ("ks2", "lq1", "ma1")
ARMS = ("cur", "h90")
PROFILES = ("neutral", "peak", "hp100")
PASSES = ("forward", "reverse")
NAMES = {
    f"{s}-{p}-{a}.jsonl": pcm.SIZES[s][i]
    for s in SUITES
    for p in PROFILES
    for i, a in enumerate(ARMS)
}
LIMIT = 16 << 20


def private(path: Path, *, folder=False):
    require(path == exp.outside(path), "ac7_outside")
    info = path.lstat()
    require(
        info.st_uid == os.getuid()
        and stat.S_IMODE(info.st_mode) == (0o700 if folder else 0o600)
        and (
            stat.S_ISDIR(info.st_mode)
            if folder
            else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
        ),
        "ac7_private",
    )


def locked(path, pin=None):
    private(path)
    raw = read(path, LIMIT)
    if pin is not None:
        require(sha(raw) == pin, "ac7_seal")
    return raw


def store_new(root, out, files):
    """Publish a closed directory, never individual inputs under a live name."""
    private(root, folder=True)
    require(
        out.parent == root
        and not os.path.lexists(out)
        and out == exp.outside(out)
        and all(Path(n).name == n and n not in ("", ".", "..", ".git") for n in files),
        "ac7_new",
    )
    with tempfile.TemporaryDirectory(dir=root) as raw:
        path = Path(raw)
        for name, body in files.items():
            publish(path / name, body)
            require(locked(path / name) == body, "ac7_publish")
        require(not os.path.lexists(out), "ac7_race")
        path.rename(out)


def seal(root):
    private(root, folder=True)
    private(root / READ_FILE)
    raw = tape.location(root, root / READ_FILE, turbo.TARGET, READ_PIN)
    old = parse(raw)
    source = old["source"]
    require(
        old["synthetic_only"] is True
        and old["production_authorized_by_report"] is False
        and old["independent_validation"] is False
        and source["git"] == PRODUCER
        and source["dirty"] is False
        and source["ac7"] == turbo.PLAN == exp.digest(exp.LAB / "PROFILE_HOME.md")
        and source["ac5_seal"] == ac6.AC5_PIN
        and source["silero"] == ac5.VAD
        and source["turbo"] == turbo.fa.si.TURBO
        and turbo.PROFILES == PROFILES == pcm.PROFILES,
        "ac7_acquisition",
    )
    return raw, source


def columns(suite, profiles):
    require(type(profiles) is dict and set(profiles) == set(PROFILES), "ac7_arms")
    files = {}
    for p in PROFILES:
        require(type(profiles[p]) is dict and set(profiles[p]) == set(ARMS), "ac7_arms")
        for a in ARMS:
            label = f"{suite}-{p}-{a}.jsonl"
            body = profiles[p][a]
            require(
                type(body) is bytes
                and 0 < len(body) <= LIMIT
                and body.endswith(b"\n")
                and body.count(b"\n") == NAMES[label],
                "ac7_size",
            )
            for line in body.splitlines(keepends=True):
                row = parse(line)
                require(
                    row.get("schema") == "nexa-synthetic-v1" and encode(row) == line,
                    "ac7_synthetic",
                )
            files[label] = body
    return files


def build(root):
    raw, source = seal(root)
    origin = tape.source()
    dataset = ac6.evidence(root)
    observations = turbo.restore(raw, source, dataset)
    files = {}
    for s in SUITES:
        history = binding.historical(root, s)
        variants = binding.rebind(dataset[0], s, history, observations)
        require(variants["neutral"] == history[2], "ac7_neutral")
        files.update(columns(s, variants))
    require(
        seal(root) == (raw, source)
        and pcm.inventory(dataset[0]) == dataset[1]
        and tape.source() == origin
        and set(files) == set(NAMES),
        "ac7_close",
    )
    tape.location(root, root / ac6.AC5_FILE, ac5.TARGET, ac6.AC5_PIN)
    index = dict(
        schema="nexa-ac7-columns-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        source=origin,
        protocol=turbo.PLAN,
        brain=BRAIN,
        turbo_git=PRODUCER,
        turbo_sha256=READ_PIN,
        ac5_sha256=ac6.AC5_PIN,
        counts=NAMES,
        files={n: sha(v) for n, v in files.items()},
    )
    return dict(files, **{"index.json": encode(index)})


def inspect(root, pin):
    folder = root / "ac7-columns"
    private(root, folder=True)
    private(folder, folder=True)
    require(
        type(pin) is str
        and tape.PIN.fullmatch(pin)
        and set(p.name for p in folder.iterdir()) == set(NAMES) | {"index.json"},
        "ac7_index",
    )
    manifest = locked(folder / "index.json", pin)
    files = build(root)
    require(manifest == files["index.json"], "ac7_provenance")
    for n in NAMES:
        require(files[n] == locked(folder / n), "ac7_content")
    return files


def prepare(root, verify=None):
    if verify is not None:
        inspect(root, verify)
        return verify
    files = build(root)
    store_new(root, root / "ac7-columns", files)
    return sha(files["index.json"])
