"""HX884. Tiny synthetic sha256sum campaigns, independent of native event content."""

from hashlib import sha256
from pathlib import Path

import pytest

from experiment import Invalid
import temporal_endpoint_files as lab

_CAMPAIGN = "rc869test1"


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _listing(files, *, local=False):
    return b"".join(f"{_sha(p)}  {p.name if local else p}\n".encode() for p in files)


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "synthetic lab"
    folder = root / _CAMPAIGN
    folder.mkdir(parents=True)
    anchors = {}
    for name in ("commit", "inputs.sha", "build"):
        p = folder / name
        p.write_bytes(f"synthetic {name}\n".encode())
        anchors[name] = _sha(p)
    monkeypatch.setattr(lab, "_FIXED", anchors)
    (root / f"{_CAMPAIGN}-build.log").write_bytes(b"built")
    for level in (9, 0, 3):
        for split in ("holdout", "tune", "guard"):
            for arm in ("delayed", "instant", "geometry", "silent", "budget"):
                prefix = f"{arm}-{split}-g{level}"
                for suffix in (".time", ".jsonl.cache.json", ".jsonl"):
                    name = prefix + suffix
                    (folder / name).write_bytes(name.encode())
                (root / f"{_CAMPAIGN}-{prefix}.log").write_bytes(prefix.encode())
    paths = sorted(folder.iterdir(), reverse=True)
    inner = folder / "output.pins"
    inner.write_bytes(_listing(paths, local=True))
    paths += [inner, *sorted(root.glob("*.log"))]
    done = root / f"{_CAMPAIGN}.done"
    # The outer producer may enumerate a different locale than the inner one.
    done.write_bytes(_listing(paths[::2] + paths[1::2]))
    return root, folder, inner, done, paths


def test_inventory_checks_all_bytes_and_tolerates_unrelated_results(tree):
    root, folder, _, done, paths = tree
    (root / f"{_CAMPAIGN}b-build.log").write_bytes(b"unrelated")
    expected = {p: _sha(p) for p in [*paths, done]}
    assert len(expected) == 186 and len(list(folder.iterdir())) == 139
    assert lab.inventory(root, _CAMPAIGN, _sha(done)) == expected


@pytest.mark.parametrize("campaign", ["a", "A1", "a-b", "ab\n", "../ab", "a" * 50, 7])
def test_invalid_campaign(tmp_path, campaign):
    with pytest.raises(Invalid, match="^hx884_campaign$"):
        lab.inventory(tmp_path.resolve(), campaign, "0" * 64)


def test_bad_root_or_pin(tree):
    root, _, _, done, _ = tree
    for pin in (None, _sha(done).upper(), "0" * 64):
        with pytest.raises(Invalid, match="^hx884_pin$"):
            lab.inventory(root, _CAMPAIGN, pin)
    alias = root.parent / "alias"
    alias.symlink_to(root, target_is_directory=True)
    for bad in (alias, str(root), Path(".")):
        with pytest.raises(Invalid):
            lab.inventory(bad, _CAMPAIGN, _sha(done))
    (root / ".git").mkdir()
    with pytest.raises(Invalid, match="^path_inside_git$"):
        lab.inventory(root, _CAMPAIGN, _sha(done))


@pytest.mark.parametrize("target", ["outer", "inner"])
def test_resigning_does_not_allow_noncanonical_or_unbound_paths(tree, target):
    root, _, inner, done, paths = tree
    listing = done if target == "outer" else inner
    raw = listing.read_bytes()
    lines = raw.splitlines(keepends=True)
    # A same-length duplicate cannot be caught by a byte-size check alone.
    twin = next(row for row in lines[1:] if len(row) == len(lines[0]))
    for bad in (
        raw[:-1],
        raw[:-1] + b" ",
        raw + b"\n",
        raw.replace(b"\n", b"\r\n", 1),
        raw.replace(b"  ", b" *", 1),
        raw.replace(lines[0], twin, 1),
        raw.replace(lines[0], b"", 1),
        raw.replace(lines[0], lines[0][:64].upper() + lines[0][64:], 1),
        raw.replace(b"  ", b"  ./", 1),
        raw.replace(b"silent-tune-g0", b"absent-tune-g0", 1),
    ):
        listing.write_bytes(bad)
        if listing == inner:
            done.write_bytes(_listing(paths))
        with pytest.raises(Invalid, match="^hx884_listing$"):
            lab.inventory(root, _CAMPAIGN, _sha(done))


def test_foreign_file_with_the_right_bytes_is_never_opened(tree, monkeypatch):
    root, folder, _, done, _ = tree
    expected = folder / "silent-tune-g0.jsonl"
    foreign = root / ("z" * len(expected.relative_to(root).as_posix()))
    foreign.write_bytes(expected.read_bytes())
    raw = done.read_bytes().replace(bytes(expected), bytes(foreign))
    done.write_bytes(raw)
    pin = _sha(done)
    opened = []
    original = Path.open

    def record(path, *args, **kwargs):
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", record)
    with pytest.raises(Invalid, match="^hx884_listing$"):
        lab.inventory(root, _CAMPAIGN, pin)
    assert opened == [done]


def test_only_resealing_the_outer_file_cannot_replace_an_inner_digest(tree):
    root, folder, _, done, paths = tree
    (folder / "silent-guard-g9.time").write_bytes(b"changed")
    done.write_bytes(_listing(paths))
    with pytest.raises(Invalid, match="^hx884_binding$"):
        lab.inventory(root, _CAMPAIGN, _sha(done))


def test_both_seals_cannot_replace_fixed_provenance_or_allow_empty_files(tree):
    root, folder, inner, done, paths = tree
    for name in ("commit", "inputs.sha", "build", "budget-tune-g0.jsonl"):
        p = folder / name
        original = p.read_bytes()
        empty = name.endswith(".jsonl")
        p.write_bytes(b"" if empty else b"other source")
        inner.write_bytes(
            _listing(
                [q for q in paths if q.parent == folder and q != inner], local=True
            )
        )
        done.write_bytes(_listing(paths))
        with pytest.raises(
            Invalid, match="^hx884_file$" if empty else "^hx884_source$"
        ):
            lab.inventory(root, _CAMPAIGN, _sha(done))
        p.write_bytes(original)


def test_changed_data_or_log_is_not_accepted_even_with_valid_listings(tree):
    root, folder, inner, done, _ = tree
    for p in (
        root / f"{_CAMPAIGN}-build.log",
        root / f"{_CAMPAIGN}-delayed-guard-g0.log",
        folder / "geometry-tune-g9.jsonl",
        folder / "budget-guard-g3.jsonl.cache.json",
        folder / "instant-holdout-g0.time",
        inner,
    ):
        original = p.read_bytes()
        p.write_bytes(b"!" + original[1:])
        with pytest.raises(Invalid, match="^hx884_digest$"):
            lab.inventory(root, _CAMPAIGN, _sha(done))
        p.write_bytes(original)


@pytest.mark.parametrize("which", ["missing", "extra", "extra_log", "folder_alias"])
def test_scope_of_closed_campaign(tree, which):
    root, folder, _, done, _ = tree
    if which == "missing":
        (folder / "geometry-holdout-g9.time").rename(root / "absent")
    elif which == "extra":
        (folder / ".extra").touch()
    elif which == "extra_log":
        (root / f"{_CAMPAIGN}-unexpected.log").touch()
    else:
        folder.symlink_to(folder.rename(root / "moved"), target_is_directory=True)
    with pytest.raises(Invalid, match="^hx884_inventory$"):
        lab.inventory(root, _CAMPAIGN, _sha(done))


@pytest.mark.parametrize("link", ["symbolic", "hard"])
@pytest.mark.parametrize("which", ["done", "inner", "capture", "log"])
def test_identical_bytes_do_not_permit_aliases(tree, link, which):
    root, folder, inner, done, _ = tree
    pin = _sha(done)
    p = {
        "done": done,
        "inner": inner,
        "capture": folder / "delayed-holdout-g9.jsonl",
        "log": root / f"{_CAMPAIGN}-instant-guard-g9.log",
    }[which]
    if link == "symbolic":
        p.symlink_to(p.rename(root / "original"))
    else:
        (root / "extra-link").hardlink_to(p)
    with pytest.raises(Invalid, match="^hx884_file$"):
        lab.inventory(root, _CAMPAIGN, pin)
