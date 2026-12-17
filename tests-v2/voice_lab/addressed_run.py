"""Run or verify the synthetic BA15 reads, scores and simulated TR1 houses.

One dedicated process per call. The only successful console output is
the SHA-256 of the artifact, never model diagnostics or decoded words.
"""

from pathlib import Path
from contextlib import contextmanager, suppress
import fcntl
import os
import re
import resource
import stat
import sys

HEX = re.compile("[0-9a-f]{64}")
NATIVE = (
    "rc51ba15n1",
    "2ca5d5c3683c0f9c7468182f6eddce1fdd9d3c9bb47f154ed48b46937ee5a31b",
    "cfb0b6c6a5cea5bf39b5abc2100746cd407069b4",
    "9996eab9e47464fe645b16090ebd1cd42912b88a37d5a5cf6747c85686c98842",
)
PRODUCER = (
    "8f0a252437a430d725a7882f5c3beba6054c7605",
    "c8f519e469f173b9cc481f5fda3e9f4166b9210048e983c48082394177e552cd",
)
SCORE = "ba15-summary"
INDEX = "index.json"


@contextmanager
def _device(root):
    from experiment import require
    from profile_stage import private

    private(root, folder=True)
    path = root / "one-offline-gpu0.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        require(os.path.samestat(os.fstat(fd), private(path)), "ba15_lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(os.path.samestat(os.fstat(fd), private(path)), "ba15_lock")
        yield
        require(os.path.samestat(os.fstat(fd), private(path)), "ba15_lock")
    finally:
        os.close(fd)


def _spec(seal):
    return ("rc51ba15r1", seal, *PRODUCER)


def options(tokens):
    from experiment import Parser, require

    parser = Parser(allow_abbrev=False, add_help=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", required=True)
    modes = parser.add_subparsers(dest="task", required=True)
    for name in ("preflight", "read", "score", "house"):
        sub = modes.add_parser(name, allow_abbrev=False, add_help=False)
        if name in ("preflight", "read"):
            sub.add_argument("direction", choices=("forward", "reverse"))
        else:
            sub.add_argument("--forward", required=True)
            sub.add_argument("--reverse", required=True)
        if name != "preflight":
            sub.add_argument("--identity", required=True)
        if name == "house":
            sub.add_argument("version", choices=("50", "49"))
            sub.add_argument("--summary", required=True)
            selector = sub.add_mutually_exclusive_group(required=True)
            selector.add_argument("--brain", type=Path)
            selector.add_argument("--verify")
        elif name != "preflight":
            sub.add_argument("--verify")
    seen = set()
    for raw in tokens:
        if raw.startswith("--"):
            key = raw.partition("=")[0]
            require(key not in seen, "ba15_duplicate")
            seen.add(key)
    args = parser.parse_args(tokens)
    for field in ("replay", "identity", "summary", "forward", "reverse", "verify"):
        value = getattr(args, field, None)
        require(value is None or HEX.fullmatch(value), "ba15_pin")
    if args.task in ("score", "house"):
        require(args.forward != args.reverse, "ba15_directions")
    return args


def _score(args):
    import addressed_matrix as matrix
    import addressed_reads as reader
    import addressed_words as words
    from experiment import require
    from hybrid_run import encode, sha

    pins = dict(forward=args.forward, reverse=args.reverse)
    batch, capture, meta, prior = reader.paired(
        args.root, NATIVE, _spec(args.replay), pins
    )
    require(sha(encode(meta["identity"])) == args.identity, "ba15_header")
    matrix._columns(batch)
    scores = words.summarize(*batch)
    require(matrix._codes(prior), "ba15_prior")
    data = encode(
        dict(
            schema="nexa-synthetic-addressed-summary-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            capture=capture,
            readings=meta,
            words=scores,
            blockers=prior,
        )
    )
    return batch, data, prior


def _bound(root, body, pin):
    from experiment import require
    from profile_stage import private, locked

    folder = root / SCORE
    before = private(folder, folder=True)
    require(
        {p.name for p in folder.iterdir()} == {INDEX}
        and locked(folder / INDEX, pin) == body,
        "ba15_summary",
    )
    after = private(folder, folder=True)
    require(
        os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns,
        "ba15_summary",
    )


def execute(args):
    import addressed_reads as reader
    from experiment import require
    from hybrid_run import sha

    root = args.root
    if args.task in ("preflight", "read"):
        params = root, NATIVE, _spec(args.replay), args.direction
        if args.task == "preflight":
            return reader.run(*params, preflight=True)
        if args.verify is not None:
            return reader.run(*params, verify=args.verify, header=args.identity)
        with _device(root):
            return reader.run(*params, header=args.identity)
    batch, raw, prior = _score(args)
    pin = sha(raw)
    if args.task == "score":
        if args.verify is None:
            reader.stage.store_new(root, root / SCORE, {INDEX: raw})
        else:
            require(pin == args.verify, "ba15_summary")
        _bound(root, raw, pin)
        return pin

    import addressed_matrix as matrix

    require(args.task == "house" and pin == args.summary, "ba15_summary")
    _bound(root, raw, pin)
    source = dict(
        summary_sha256=pin,
        identity_sha256=args.identity,
        forward=args.forward,
        reverse=args.reverse,
    )
    result = matrix.run(
        root,
        args.version,
        batch,
        source,
        prior,
        brain=args.brain,
        verify=args.verify,
    )
    # A house pass may take much longer than reading the captures. Reopen
    # both columns, the models' fingerprints and all seven sealed inputs.
    require(_score(args)[1] == raw, "ba15_changed")
    _bound(root, raw, pin)
    return result


def _console():
    # Called only from the single-threaded entry point, before importing
    # native scientific/recognition libraries. Never restore these fds:
    # buffered workers may still write on process teardown.
    for number, stream in ((1, sys.stdout), (2, sys.stderr)):
        if (
            stream is None
            or stream.fileno() != number
            or not stream.writable()
            or (fcntl.fcntl(number, fcntl.F_GETFL) & os.O_ACCMODE)
            not in (os.O_WRONLY, os.O_RDWR)
        ):
            raise OSError()
    if stat.S_ISDIR(os.fstat(1).st_mode):
        raise OSError()
    keep = os.dup(1)
    try:
        os.set_inheritable(keep, False)
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
    except BaseException:
        os.close(keep)
        raise
    return keep


def _main():
    if __name__ != "__main__":
        return 1
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        fd = _console()
    except (OSError, ValueError):
        return 1
    try:
        result = execute(options(sys.argv[1:]))
        if type(result) is str and HEX.fullmatch(result):
            return int(os.write(fd, (result + "\n").encode("ascii")) != 65)
    except (Exception, SystemExit):
        # Never use an exception, pathname or arbitrary argument as output.
        pass
    finally:
        with suppress(OSError):
            os.close(fd)
    return 1


if __name__ == "__main__":
    sys.exit(_main())
