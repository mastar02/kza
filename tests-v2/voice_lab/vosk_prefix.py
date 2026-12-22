"""VK658. Synthetic first-prefix Vosk probe. No command, transcript or audio output."""

from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha

FRAME = 1280
HZ = 16000
STRICT = (("ne", "exa"), ("n", "exa"))
BROAD = (*STRICT, ("anexa",), ("mexa",))
PREFIXES = {"strict": STRICT, "broad": BROAD}
GRAMMAR = (
    "[unk]",
    "ne exa",
    "n exa",
    "mexa",
    "anexa",
    "nexo",
    "alexa",
    "mesa",
    "neta",
    "en",
    "esa",
    "mensaje",
    "anexo",
    "esta",
    "nena",
    *(
        "prende apaga enciende pone luz luces escritorio cocina living amarilla "
        "hora el la de del cómo qué es no está aire escena por ciento"
    ).split(),
)
WORDS = frozenset(" ".join(GRAMMAR).split())
BANKS = ("ba1", "hf2", "wn4")
PLAN = "a70dc52019a90402964c11d2139073bee21967b65de1eaff1dc59f7ac6d3e515"
MODEL = "vosk-model-small-es-0.42"
ARCHIVE = "09b239888f633ef2f0b4e09736e3d9936acfd810bc65d53fad45261762c6511f"
BINDINGS = {
    "__init__.py": "8f9d782518fd7d3b042212b981f70c67f6ce6694302b9cc574a24ab00bbb60eb",
    "vosk_cffi.py": "6fbb17ce6c450296af4de0eb805ba48c6052e04137f4eebebefea465f21a3cc0",
    "libvosk.so": "85c4654de3acdeb99abab86eeb2a6e603927d37089597c0fcc33d8638dc2ccaf",
}


def _tokens(raw, final):
    key = "text" if final else "partial"
    require(type(raw) is str, "vk658_raw")
    try:
        # Object pairs, not a dict. Repeated JSON keys are ambiguous.
        obj = json.loads(raw, object_pairs_hook=tuple)
    except (ValueError, RecursionError):
        raise Invalid("vk658_json") from None
    require(
        type(obj) is tuple
        and len(obj) == 1
        and obj[0][0] == key
        and type(obj[0][1]) is str,
        "vk658_fields",
    )
    words = tuple(obj[0][1].split())
    require(all(word in WORDS for word in words), "vk658_word")
    return words


def _pack(frame):
    require(np.all((frame >= -1) & (frame <= 32767 / 32768)), "vk658_amplitude")
    s16 = (frame * np.float32(32768)).astype("<i2")
    restored = s16.astype("<f4") / np.float32(32768)
    require(restored.tobytes() == frame.tobytes(), "vk658_loss")
    return s16.tobytes()


class Observer:
    """Reset both decoder and streak per wave. No endpoint forcing or second try."""

    def __init__(self, factory, mode):
        require(
            callable(factory) and type(mode) is str and mode in PREFIXES, "vk658_args"
        )
        self.factory = factory
        self.prefixes = PREFIXES[mode]
        self.build_ns = []
        self.advance_ns = []
        self.cpu_ns = 0

    def __call__(self, pcm):
        require(
            type(pcm) is np.ndarray
            and pcm.dtype == np.dtype("<f4")
            and pcm.ndim == 1
            and pcm.size
            and pcm.size % FRAME == 0
            and pcm.flags.c_contiguous
            and not pcm.flags.writeable,
            "vk658_pcm",
        )
        cpu = process_time_ns()
        start = perf_counter_ns()
        decoder = self.factory()
        self.build_ns.append(perf_counter_ns() - start)
        previous = None
        hit = None
        for tick, frame in enumerate(pcm.reshape(-1, FRAME), start=1):
            start = perf_counter_ns()
            final = decoder.AcceptWaveform(_pack(frame))
            require(type(final) in (int, bool) and final in (0, 1), "vk658_final")
            words = _tokens(
                decoder.Result() if final else decoder.PartialResult(), final
            )
            prefix = next((p for p in self.prefixes if words[: len(p)] == p), None)
            same = prefix is not None and prefix == previous
            previous = prefix
            self.advance_ns.append(perf_counter_ns() - start)
            if same:
                hit = tick
                break
            if final and words:
                break
        del decoder
        # Even on early exit enforce the bank's PCM contract for the entire
        # wave. No samples from this integrity check reach the recognizer.
        if tick * FRAME < pcm.size:
            _pack(pcm[tick * FRAME :])
        self.cpu_ns += process_time_ns() - cpu
        return hit

    def timing(self, count):
        require(
            len(self.build_ns) == count
            and len(self.advance_ns) >= count
            and self.cpu_ns > 0,
            "vk658_coverage",
        )
        return dict(
            create_ns=_quantiles(self.build_ns),
            advance_ns=_quantiles(self.advance_ns),
            cpu_ns=self.cpu_ns,
        )


def _quantiles(samples):
    require(samples and min(samples) > 0, "vk658_clock")
    values = sorted(samples)
    n = len(values)
    return {
        "n": n,
        "max": values[-1],
        **{f"p{p}": values[(p * n - 1) // 100] for p in (50, 95, 99)},
    }


def _assets(root):
    from importlib.metadata import version

    import vosk
    import segmental_transfer as transfer

    source = transfer._scope(root)
    home = Path(vosk.__file__).parent
    require(
        sys.platform == "linux"
        and sys.byteorder == "little"
        and version("vosk") == "0.3.45"
        and all(exp.digest(home / k) == v for k, v in BINDINGS.items())
        and exp.digest(exp.LAB / "VOSK_PREFIX.md") == PLAN,
        "vk658_setup",
    )
    base = root / "assets" / "candidates"
    archive = base / "vosk.zip"
    folder = base / MODEL
    require(
        folder == exp.outside(folder)
        and archive == exp.outside(archive)
        and exp.digest(archive) == ARCHIVE,
        "vk658_archive",
    )
    with ZipFile(archive) as fixed:
        files = {base / f.filename: f for f in fixed.infolist() if not f.is_dir()}
        disk = set(folder.rglob("*"))
        require(
            not any(p.is_symlink() for p in disk)
            and len(files) == 14
            and set(files) == {p for p in disk if not p.is_dir()}
            and all(
                p.is_file() and p.read_bytes() == fixed.read(f)
                for p, f in files.items()
            ),
            "vk658_model",
        )
    source.update(
        observer=exp.digest(Path(__file__)),
        plan=PLAN,
        model=MODEL,
        archive=ARCHIVE,
        bindings=BINDINGS,
        grammar=sha(encode(GRAMMAR)),
        vosk=version("vosk"),
    )
    return source


def _pass(root, mode, reverse):
    import segmental_ba1
    import segmental_grid
    import segmental_transfer as transfer
    import vosk

    start = perf_counter_ns()
    vosk.SetLogLevel(-1)
    model = vosk.Model(str(root / "assets" / "candidates" / MODEL))
    cost = dict(load_ns=perf_counter_ns() - start)
    require(
        all(model.vosk_model_find_word(k) == -1 for k in ("nexa", "Nexa"))
        and all(model.vosk_model_find_word(k) >= 0 for k in WORDS),
        "vk658_dictionary",
    )
    grammar = json.dumps(GRAMMAR, ensure_ascii=False)
    groups = {}
    for name in reversed(BANKS) if reverse else BANKS:
        observe = Observer(lambda: vosk.KaldiRecognizer(model, HZ, grammar), mode)
        if name == "ba1":
            result = segmental_ba1.evaluate(root, observe, reverse)
        else:
            result = segmental_grid.evaluate(root, name, observe, reverse)
        transfer._validate(name, result)
        groups[name] = result
        cost[name] = observe.timing(result["cases"])
    cost["process_peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(groups=groups, cost=cost)


def _compare(a, b):
    require(set(a["groups"]) == set(b["groups"]) == set(BANKS), "vk658_banks")
    same = encode(a["groups"]) == encode(b["groups"])
    slow = any(
        run["cost"][name]["advance_ns"]["p99"] >= 80_000_000
        for run in (a, b)
        for name in BANKS
    )
    discard = {
        arm: not same or slow or any(a["groups"][k]["blockers"][arm] for k in BANKS)
        for arm in ("segmental", "union")
    }
    return dict(identical=same, slow=slow, discard=discard, forward=a, reverse=b)


def run(root):
    source = _assets(root)
    # ABBA. Compare each mode against itself with banks AND waves reversed.
    a = _pass(root, "strict", False)
    b = _pass(root, "broad", False)
    c = _pass(root, "broad", True)
    d = _pass(root, "strict", True)
    require(source == _assets(root), "vk658_changed")
    return dict(
        schema="nexa-synthetic-vosk-prefix-v1",
        source=source,
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        strict=_compare(a, d),
        broad=_compare(b, c),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        sys.stdout.buffer.write(encode(run(args.root)))
        return 0
    except (Exception, KeyboardInterrupt):
        print("vk658_invalid", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
