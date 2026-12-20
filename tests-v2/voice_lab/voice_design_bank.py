"""VD54-D. Freeze or rederive the complete paired synthetic bank offline."""

from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
from fresh_bank import to_wave
from fresh_wake import HZ as WAV_HZ
from hybrid_run import encode, sha
import profile_stage as stage
import voice_design_mix as mixer
import voice_design_run as native

FOLDER = "vd54-bank"
INDEX = "index.json"
MIX_FAILURES = ("vd54_no_activity", "vd54_no_baseband", "vd54_saturation")


def _pin(value):
    require(type(value) is str and native.PIN.fullmatch(value), "vd54d_pin")
    return value


def _snapshot(folder):
    """Bind the directory itself and its flat inventory, ignoring access times."""

    def stamp(path, directory=False):
        s = stage.private(path, folder=directory)
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    before = stamp(folder, True)
    children = {p.name: stamp(p) for p in folder.iterdir()}
    require(stamp(folder, True) == before, "vd54d_changed")
    return before, children


def _recipe(pins):
    require(
        native.PASSES == ("forward", "reverse")
        and mixer.PROFILES == ("near", "far")
        and (native.HZ, native.STEP, native.LIMIT - 1)
        == (mixer.NATIVE_HZ, mixer.NATIVE_FRAME, mixer.MAX_FRAMES)
        and mixer.HZ == WAV_HZ == 16000,
        "vd54d_geometry",
    )
    return dict(
        schema="nexa-synthetic-vd54-bank-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        matrix=native.MATRIX,
        native_indices=pins,
        profiles=mixer.PROFILES,
        rate=mixer.HZ,
        format="mono-s16le-wav",
        python=sys.version.split()[0],
        numpy=np.__version__,
        source={
            name: exp.digest(exp.LAB / name)
            for name in (
                "voice_design_bank.py",
                "VOICE_DESIGN_BANK.md",
                "voice_design_mix.py",
                "VOICE_DESIGN_MIX.md",
            )
        },
        recipes={k: sha(encode(native.recipe(k))) for k in pins},
    )


def _inputs(root, pins):
    """Both passes must be authenticated before mixing even the first row."""
    result = {}
    for order, pin in pins.items():
        try:
            signals = native.load(root, pin, order)
            raw = stage.locked(native._path(root, order) / INDEX, pin)
            ledger = stage.record(raw, "vd54d_ledger")["rows"]
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
            OverflowError,
        ):
            raise Invalid("vd54d_native") from None
        if order == "reverse":
            ledger.reverse()  # native.load already returns canonical case order.
        require(sha(encode([c for c, _ in signals])) == native.MATRIX, "vd54d_matrix")
        result[order] = []
        for (case, x), record in zip(signals, ledger, strict=True):
            require(
                case["id"] == record["id"]
                and record["status"] in ("ok", "truncated", "silent")
                and (x is not None) == (record["status"] == "ok"),
                "vd54d_binding",
            )
            result[order].append((case, x, record))
    return result


def _decode(pcm):
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) * np.float32(1 / 32768)


def _wave(case, x, record, order, profile):
    marks = dict(
        profile=profile,
        native_status=record["status"],
        status=record["status"],
        stop=record["stop"].copy(),
        raw_samples=record["samples"],
        raw_sha256=record["sha256"],
        samples=None,
        tail_shortened=None,
        pcm_sha256=None,
        wav=None,
        sha256=None,
    )
    if x is None:
        return marks, None
    try:
        samples, info = mixer.mix(dict(seed=case["seed"]), x, profile)
    except ValueError as error:
        require(
            len(error.args) == 1 and error.args[0] in MIX_FAILURES,
            "vd54d_unexpected_mix",
        )
        marks["status"] = error.args[0]
        return marks, None

    require(
        info["raw_sha256"] == record["sha256"]
        and info["raw_samples"] == record["samples"]
        and info["profile"] == profile
        and type(info["tail_shortened"]) is bool
        and samples.dtype == np.float32
        and samples.shape == (info["samples"],)
        and np.isfinite(samples).all()
        and np.max(np.abs(samples)) < 1,
        "vd54d_mix",
    )
    # VD54-C already rounded. Conversion to codes must be exact in both directions.
    pcm = (samples * 32768).astype("<i2").tobytes()
    require(
        sha(pcm) == info["pcm_sha256"] and np.array_equal(samples, _decode(pcm)),
        "vd54d_pcm",
    )
    wav = to_wave(pcm)
    require(wav[44:] == pcm, "vd54d_wav")
    marks.update(info, wav=f"{order}-{case['id']}-{profile}.wav", sha256=sha(wav))
    return marks, wav


def _compare(rows):
    """Compare a pair only where both signals exist. Timings never vote."""
    require(len(rows) == 480, "vd54d_population")
    native_changes = set()
    pairs = Counter(both=0, one=0, neither=0, pcm_diverged=0, status_changed=0)
    for left, right in zip(rows[:240], rows[240:], strict=True):
        a, b = left["marks"], right["marks"]
        require(
            left["id"] == right["id"] and a["profile"] == b["profile"], "vd54d_pair"
        )
        native_changed = any(
            a[k] != b[k] for k in ("raw_sha256", "native_status", "stop")
        )
        if native_changed:
            native_changes.add(left["id"])
        n = sum(r["status"] == "ok" for r in (a, b))
        pcm_changed = a["pcm_sha256"] != b["pcm_sha256"] if n == 2 else None
        status_changed = a["status"] != b["status"]
        pairs[("neither", "one", "both")[n]] += 1
        pairs["pcm_diverged"] += int(pcm_changed is True)
        pairs["status_changed"] += int(status_changed)
        for m in (a, b):
            m.update(
                native_diverged=native_changed,
                pcm_diverged=pcm_changed,
                status_changed=status_changed,
            )
    return dict(
        slots=len(rows),
        native_diverged=len(native_changes),
        pairs=pairs,
        status=Counter(r["marks"]["status"] for r in rows),
        tail_shortened=sum(r["marks"]["tail_shortened"] is True for r in rows),
    )


def _assemble(root, pins, recipe):
    inputs = _inputs(root, pins)
    files, rows = {}, []
    for order in native.PASSES:
        for c, x, record in inputs[order]:
            for profile in mixer.PROFILES:
                marks, wav = _wave(c, x, record, order, profile)
                if wav is not None:
                    files[marks["wav"]] = wav
                rows.append(dict(id=c["id"], order=order, marks=marks))
    counts = _compare(rows)
    files[INDEX] = encode(dict(**recipe, counts=counts, rows=rows))
    return files, rows


def _bank(root, forward, reverse, verify, *, read):
    location = stage.private(root, folder=True)
    pins = dict(forward=_pin(forward), reverse=_pin(reverse))
    out = root / FOLDER
    if verify is None:
        require(not read and not os.path.lexists(out), "vd54d_exists")
    else:
        _pin(verify)
        bank_before = _snapshot(out)
        stage.locked(out / INDEX, verify)

    def sources():
        require(
            os.path.samestat(location, stage.private(root, folder=True)), "vd54d_root"
        )
        return _recipe(pins), [_snapshot(native._path(root, k)) for k in pins]

    before = sources()
    files, rows = _assemble(root, pins, before[0])
    require(before == sources(), "vd54d_changed")
    pin = sha(files[INDEX])
    if verify is None:
        stage.store_new(root, out, files)
        bank_before = _snapshot(out)
    else:
        require(pin == verify, "vd54d_rebuild")
    require(bank_before[1].keys() == files.keys(), "vd54d_inventory")
    require(stage.locked(out / INDEX, pin) == files.pop(INDEX), "vd54d_index")
    result = []
    cases = {c["id"]: c for c in native.assignments("forward")}
    for row in rows:
        marks = row["marks"]
        name = marks["wav"]
        samples = None
        if name is not None:
            wav = stage.locked(out / name, marks["sha256"])
            require(wav == files.pop(name), "vd54d_wave")
            if read:
                samples = _decode(wav[44:])
        if read:
            result.append(
                (
                    cases[row["id"]].copy(),
                    row["order"],
                    marks["profile"],
                    samples,
                    marks,
                )
            )
    require(
        not files and bank_before == _snapshot(out) and before == sources(),
        "vd54d_changed",
    )
    return pin, result


def build(root: Path, forward: str, reverse: str, verify: str | None = None) -> str:
    """Create once. A supplied seal selects read-only verification."""
    return _bank(root, forward, reverse, verify, read=False)[0]


def load(root: Path, forward: str, reverse: str, pin: str) -> list:
    """Verify the entire bank and return both passes, including failed slots."""
    return _bank(root, forward, reverse, _pin(pin), read=True)[1]


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--forward", required=True)
    p.add_argument("--reverse", required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        pin = build(a.root, a.forward, a.reverse, a.verify)
    except (
        Invalid,
        AttributeError,
        KeyError,
        IndexError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
    ):
        print("VD54-D invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
