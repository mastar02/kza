"""VK658. Synthetic first-prefix Vosk probe. No command, transcript or audio output."""

from __future__ import annotations

import json
import os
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
JOINT = "6389bd80481894ddd3c542cb6d7a0a9c9b23fc8cae33d88e44396789a71841d2"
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


class _CrossCheck:
    """Advance P12 independently, then check it against the original stream."""

    def __init__(self, root):
        import p12_frame
        import wake_contrast as wake

        assets = root / "assets"
        try:
            before = wake.fixed_inputs(assets, False)
            paths = before[0]
            self.reader = p12_frame.Reader(root)
            self.start = self.reader.start
            self.stream = wake.Stream(paths)
            self.head = wake.detector(paths[wake.REFERENCE])
            self.gate = wake.GATE_F32
            self.scan = wake.scan
            require(wake.fixed_inputs(assets, False) == before, "vk663_models")
        except Exception:
            raise Invalid("vk663_models") from None

    def verify(self, pcm, first):
        try:
            reference = self.scan(self.stream(pcm), self.head)["first"]
        except Exception:
            raise Invalid("vk663_frame") from None
        require(reference == first, "vk664_parity")


class Observer:
    """No endpoint forcing or retries. Fresh decoder and streak per wave."""

    def __init__(self, factory, mode, joint=None):
        require(
            callable(factory) and type(mode) is str and mode in PREFIXES, "vk658_args"
        )
        self.factory = factory
        self.prefixes = PREFIXES[mode]
        self.joint = joint
        self.build_ns = []
        self.advance_ns = []
        self.combined_ns = []
        self.cpu_ns = 0

    def _advance(self, decoder, frame):
        final = decoder.AcceptWaveform(_pack(frame))
        require(type(final) in (int, bool) and final in (0, 1), "vk658_final")
        words = _tokens(decoder.Result() if final else decoder.PartialResult(), final)
        prefix = next((p for p in self.prefixes if words[: len(p)] == p), None)
        return prefix, bool(final and words)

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
        frames = pcm.reshape(-1, FRAME)
        cpu = process_time_ns()
        start = perf_counter_ns()
        decoder = self.factory()
        init = perf_counter_ns() - start
        self.build_ns.append(init)
        step = None if self.joint is None else self.joint.start()
        previous = hit = first = None
        combined = step is not None
        end = len(frames)
        for tick, frame in enumerate(frames, start=1):
            begin = perf_counter_ns()
            if decoder is not None:
                prefix, closed = self._advance(decoder, frame)
                if prefix is not None and prefix == previous:
                    hit = tick
                previous = prefix
                if hit or closed or tick == len(frames):
                    decoder = None
                    end = tick
                self.advance_ns.append(
                    perf_counter_ns() - begin + (init if tick == 1 else 0)
                )
            if step is None:
                if decoder is None:
                    break
                continue
            value = step(frame)
            if first is None and value >= self.joint.gate:
                first = tick
            if combined:
                combined = hit is None and first is None
                self.combined_ns.append(
                    perf_counter_ns() - (start if tick == 1 else begin)
                )
        self.cpu_ns += process_time_ns() - cpu
        # Check unused samples only after Vosk stops. The bank is all S16.
        if end < len(frames):
            _pack(pcm[end * FRAME :])
        if self.joint is not None:
            self.joint.verify(pcm, first)
        return hit

    def timing(self, count):
        require(
            len(self.build_ns) == count
            and len(self.advance_ns) >= count
            and len(self.combined_ns) >= count
            and self.cpu_ns > 0,
            "vk658_coverage",
        )
        return dict(
            create_ns=_quantiles(self.build_ns),
            advance_ns=_quantiles(self.advance_ns),
            union_ns=_quantiles(self.combined_ns),
            readers_cpu_ns=self.cpu_ns,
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
    require(
        sys.platform == "linux"
        and sys.byteorder == "little"
        and len(os.sched_getaffinity(0)) == 1,
        "vk658_setup",
    )
    from importlib.metadata import version
    from importlib.util import find_spec
    import segmental_transfer as transfer

    source = transfer._scope(root)
    try:
        spec = find_spec("vosk")
        require(
            spec is not None and type(spec.origin) is str and spec.origin, "vk658_setup"
        )
        home = Path(spec.origin).parent
        require(
            exp.digest(exp.LAB / "VOSK_JOINT.md") == JOINT
            and version("vosk") == "0.3.45"
            and all(exp.digest(home / k) == v for k, v in BINDINGS.items())
            and exp.digest(exp.LAB / "VOSK_PREFIX.md") == PLAN,
            "vk658_setup",
        )
    except (ImportError, OSError, ValueError):
        raise Invalid("vk658_setup") from None
    try:
        _model_files(root)
    except OSError:
        raise Invalid("vk658_archive") from None
    source.update(
        observer=exp.digest(Path(__file__)),
        plan=PLAN,
        joint_plan=JOINT,
        p12=exp.digest(exp.LAB / "p12_frame.py"),
        cores=1,
        model=MODEL,
        archive=ARCHIVE,
        bindings=BINDINGS,
        grammar=sha(encode(GRAMMAR)),
        vosk=version("vosk"),
    )
    return source


def _model_files(root):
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
    joint = _CrossCheck(root)
    for name in reversed(BANKS) if reverse else BANKS:
        observe = Observer(
            lambda: vosk.KaldiRecognizer(model, HZ, grammar), mode, joint
        )
        if name == "ba1":
            result = segmental_ba1.evaluate(root, observe, reverse)
        else:
            result = segmental_grid.evaluate(root, name, observe, reverse)
        transfer._validate(name, result)
        groups[name] = result
        cost[name] = observe.timing(result["cases"])
    return dict(groups=groups, cost=cost)


def _compare(a, b):
    require(set(a["groups"]) == set(b["groups"]) == set(BANKS), "vk658_banks")
    same = encode(a["groups"]) == encode(b["groups"])
    slow = {
        key: any(
            run["cost"][name][key]["p99"] >= 80_000_000
            for run in (a, b)
            for name in BANKS
        )
        for key in ("advance_ns", "union_ns")
    }
    discard = {
        arm: not same
        or slow["advance_ns"]
        or (arm == "union" and slow["union_ns"])
        or any(a["groups"][k]["blockers"][arm] for k in BANKS)
        for arm in ("segmental", "union")
    }
    return dict(identical=same, slow=slow, discard=discard, forward=a, reverse=b)


def run(root):
    cpu = process_time_ns()
    wall = perf_counter_ns()
    source = _assets(root)
    # ABBA. Compare each mode against itself with banks AND waves reversed.
    a = _pass(root, "strict", False)
    b = _pass(root, "broad", False)
    c = _pass(root, "broad", True)
    d = _pass(root, "strict", True)
    require(source == _assets(root), "vk658_changed")
    return dict(
        schema="nexa-synthetic-vosk-prefix-v2",
        cpu_ns=process_time_ns() - cpu,
        wall_ns=perf_counter_ns() - wall,
        process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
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
    except KeyboardInterrupt:
        return 130
    except Invalid as error:
        # Never echo Vosk, JSON, paths or the text of a downstream exception.
        allowed = {
            "vk658_setup",
            "vk663_models",
            "vk663_aborted",
            "vk663_frame",
            "vk664_parity",
            "vk658_archive",
            "vk658_model",
            "vk658_dictionary",
            "vk658_changed",
            "vk658_clock",
            "vk658_banks",
            "vk658_coverage",
            "wk266a_observer",
            "wk264_observer",
        }
        label = error.args[0] if error.args and type(error.args[0]) is str else ""
        print(label if label in allowed else "vk658_invalid", file=sys.stderr)
        return 2
    except Exception:
        print("vk658_unavailable", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
