"""HX884. Bind one completed synthetic HX869 campaign to its two SHA256 lists.

Only the fixed calendar determines which files to open. The caller supplies a
trusted external pin and a stable tree, and checks the native event semantics.
"""

from hashlib import sha256
from itertools import product
import os
from pathlib import Path
import re
import stat

import experiment as exp
from experiment import Invalid, require

_FIXED = {
    "commit": "07c479f304a996196d260f9ecae1968e5466b07f17f55d27c95eda48c780c453",
    "inputs.sha": "7bb1f51450f18ba4b892d59dad23d81589ff57cbe024725f3294b05fa4c25651",
    "build": "98aee5539a167432a61cd6be0f4683fd18f7058f0dc3f0710bbd69bc487d69ec",
}
_ARMS = ("silent", "geometry", "instant", "budget", "delayed")
_PREFIXES = tuple(
    f"{arm}-{split}-g{count}"
    for arm, split, count in product(_ARMS, ("tune", "guard", "holdout"), (0, 3, 9))
)


def _regular(path):
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size > 0,
        "hx884_file",
    )
    return info.st_size


def _listing(path, pin, files, *, local=False):
    names = {os.fsencode(p.name if local else p): p for p in files}
    # 64 lowercase hex digits, exactly two spaces, the literal path and LF.
    size = sum(67 + len(name) for name in names)
    require(_regular(path) == size, "hx884_listing")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "hx884_digest" if local else "hx884_pin")
    require(raw.endswith(b"\n"), "hx884_listing")
    result = {}
    for line in raw[:-1].split(b"\n"):
        key = names.pop(line[66:], None)
        require(
            key is not None
            and line[64:66] == b"  "
            and re.fullmatch(rb"[0-9a-f]{64}", line[:64]),
            "hx884_listing",
        )
        result[key] = line[:64].decode("ascii")
    require(not names, "hx884_listing")
    return result


def inventory(root: Path, campaign: str, pin: str) -> dict[Path, str]:
    """Return the verified digests of all 186 files, including both listings."""
    return _inventory(root, campaign, pin, _FIXED, _PREFIXES)


def _inventory(root, campaign, pin, fixed, prefixes):
    """Each caller pins its own calendar and executable independently."""
    require(
        type(campaign) is str and re.fullmatch("[a-z][a-z0-9]{1,48}", campaign),
        "hx884_campaign",
    )
    require(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "hx884_pin")
    try:
        require(
            isinstance(root, Path) and root.is_absolute() and root == exp.outside(root),
            "hx884_root",
        )
        folder, done = root / campaign, root / f"{campaign}.done"
        inner = folder / "output.pins"
        files = [folder / name for name in fixed]
        files.extend(
            folder / f"{prefix}{suffix}"
            for prefix in prefixes
            for suffix in (".jsonl", ".jsonl.cache.json", ".time")
        )
        logs = [root / f"{campaign}-{stem}.log" for stem in (*prefixes, "build")]
        adjacent = {
            p
            for p in root.iterdir()
            if p in (folder, done)
            or p.name.startswith(campaign + "-")
            and p.name.endswith(".log")
        }
        require(
            adjacent == {folder, done, *logs}
            and stat.S_ISDIR(folder.lstat().st_mode)
            and set(folder.iterdir()) == {inner, *files},
            "hx884_inventory",
        )
        outer = _listing(done, pin, [*files, inner, *logs])
        outputs = _listing(inner, outer[inner], files, local=True)
        require(all(outer[p] == value for p, value in outputs.items()), "hx884_binding")
        require(all(outer[folder / k] == v for k, v in fixed.items()), "hx884_source")
        for path in (*files, *logs):
            _regular(path)
            require(exp.digest(path) == outer[path], "hx884_digest")
        return {done: pin, **outer}
    except (OSError, ValueError, RuntimeError):
        raise Invalid("hx884_file") from None
