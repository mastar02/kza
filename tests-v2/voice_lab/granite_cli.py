"""GR5: infer, check, compare. Only synthetic KZA data, never a home client."""

from contextlib import suppress
import os
from pathlib import Path
import resource

import addressed_run as acquisition


def main(fd):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        import experiment as exp
        from granite_run import execute

        parser = exp.Parser(allow_abbrev=False, add_help=False)
        parser.add_argument("root", type=Path)
        parser.add_argument("label")
        parser.add_argument("--verify")
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--seq", action="store_true")
        mode.add_argument("--vx", action="store_true")
        args = parser.parse_args()
        options = dict(seq=args.seq)
        if args.vx:
            options["vx"] = True
        pin = execute(args.root, args.label, args.verify, **options)
        if type(pin) is str and acquisition.HEX.fullmatch(pin):
            return int(os.write(fd, (pin + "\n").encode("ascii")) != 65)
    except (Exception, SystemExit):
        pass
    finally:
        with suppress(OSError):
            os.close(fd)
    return 1


if __name__ == "__main__":
    # Silence native readers before importing them, including on a bad CLI.
    try:
        output = acquisition._console()
    except (OSError, ValueError):
        raise SystemExit(1) from None

    raise SystemExit(main(output))
