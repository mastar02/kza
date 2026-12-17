"""WN2. Paired payment and retraction controls. Synthetic training inputs only."""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
import re
import signal
import sys

import addressed_bank
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import ma1_reserve
import measure
import modal_reserve
import profile_stage as stage
import speaker_reserve
import whisper_contrast_bank as base

vp = base.vp
Example = base.text.Example
Sentence = base.text.Sentence
PLAN = "b170ff07575a88e79a981412b293995f0b63d1ca4a4b5428780d5ce50255def3"
WLA2 = "68e55aed209e1ac7670a489db11b77db46edc2ca173d741fb37505a741cdd56b"
ORIGIN = "97f3b890f36f2914d522b498a523a971f56edaff"
OUTPUTS = ("wn2-pcm1", "wn2-pcm2")
ROLES = ("payment", "retract_on", "retract_off")
RET = ", no, cancelá"
ROWS = 1080
CHECKS = "eda1e27efb758c1f05310cbe5695bc051823b6f6eb396e8364c358a04e655e61"
EXCLUSIONS = (speaker_reserve, modal_reserve, ma1_reserve, addressed_bank)


def _source():
    require(exp.digest(exp.LAB / "WAKE_SEQUENCE_PAIRS.md") == PLAN, "wn2_plan")
    names = ("wake_sequence_pairs", *(m.__name__ for m in EXCLUSIONS))
    return dict(
        plan_sha256=PLAN,
        wla2=dict(git=ORIGIN, seal=WLA2, source=base._source()),
        runners={n + ".py": exp.digest(exp.LAB / (n + ".py")) for n in names},
    )


def _scripts(original):
    # The direct references are sealed, including punctuation and accents.
    direct = {
        (e.line.group, e.line.role): e.line.text
        for e in original
        if e.voice == 0 and e.profile == "near" and e.line.role in ("on", "off")
    }
    for group, target in enumerate(base.text.DESTINATIONS):
        on, off = direct[group, "on"], direct[group, "off"]
        verb, _, rest = off.removeprefix("Nexa, ").partition(" ")
        require(
            verb in ("apagá", "apagame")
            and rest == target
            and off == f"Nexa, {verb} {target}"
            and on.startswith("Nexa, ")
            and on.endswith(" " + target),
            "wn2_contrast",
        )
        variants = (f"Nexa, {verb[1:]} {target}", on + RET, off + RET)
        for role, text in zip(ROLES, variants, strict=True):
            yield Sentence(group, "reject", role, text)


def _inventory():
    original, _ = base._grid()
    scripts = tuple(_scripts(original))
    others = vp.text.excluded()
    for s in vp.text.inventory()[0]:
        others.add(tuple(measure.words(s.text)))
    others.update(tuple(measure.words(e.line.text)) for e in original)
    # Read the public lexical inventories only, never evaluation waveforms.
    for module in EXCLUSIONS:
        others.update(tuple(measure.words(r["text"])) for r in module.grid())
    normalized = [tuple(measure.words(s.text)) for s in scripts]
    require(
        len(scripts) == len(set(normalized)) == 180 and others.isdisjoint(normalized),
        "wn2_text",
    )
    examples = tuple(
        Example(s, v, profile)
        for v in range(3)
        for s in scripts
        for profile in base.text.PROFILES
    )
    require(
        len(examples) == len({e.key for e in examples}) == ROWS
        and {e.key for e in examples}.isdisjoint(e.key for e in original),
        "wn2_grid",
    )
    checks = dict(
        texts=len(scripts),
        normalized_sha256=sha(encode(normalized)),
        excluded=len(others),
        excluded_sha256=sha(encode(sorted(others))),
        grid_sha256=sha(encode([e.identity() for e in examples])),
    )
    return examples, checks


def grid() -> tuple[tuple[Example, ...], dict]:
    """Fixed input order. This function opens no waveform or model."""
    examples, checks = _inventory()
    require(sha(encode(checks)) == CHECKS, "wn2_inventory")
    return examples, checks


def _hashes(pcm):
    # This second digest detects collisions after a downstream frame pad.
    # No padding is stored or returned as part of the training waveform.
    return {sha(pcm), sha(pcm + bytes(-len(pcm) % (2 * 1280)))}


@dataclass(frozen=True)
class _Inputs:
    examples: tuple[Example, ...]
    checks: dict
    source: dict
    versions: dict
    reserved: frozenset[str]


def _inputs(root):
    stage.private(root, folder=True)
    source = _source()
    examples, checks = grid()
    left, right = (base.verified(root, root / n, WLA2, ORIGIN) for n in base.OUTPUTS)
    require(len(left) == base.text.ROWS and left == right, "wn2_originals")
    del right
    reserved = frozenset(h for _, raw in left for h in _hashes(raw))
    raw = stage.locked(root / base.OUTPUTS[0] / base.REPORT, WLA2)
    versions = stage.record(raw, "wn2_original")["producer"]["versions"]
    return _Inputs(examples, checks, source, versions, reserved)


def _report(inputs, meta, rows):
    vp.check_producer(meta)
    require(meta["versions"] == inputs.versions, "wn2_versions")
    return encode(
        dict(
            schema="nexa-wn2-synthetic-controls-v1",
            production_authorized=False,
            producer=meta,
            source=inputs.source,
            inventory=inputs.checks,
            voices=vp.name_controls.voice_hashes(),
            speakers=base.text.VOICES,
            signal=dict(
                hz=vp.HZ,
                channels=1,
                encoding="S16LE",
                margin_samples=vp.MARGIN,
                min_samples=vp.LOW,
                max_samples=vp.HIGH,
                provider="CPUExecutionProvider",
                intra_threads=1,
                inter_threads=1,
                noise_scale=0,
                noise_w_scale=0,
            ),
            rows=rows,
        )
    )


def _stamps(folders, names):
    files = {}
    for i, folder in enumerate(folders):
        stage.private(folder, folder=True)
        vp.check_tree(folder, names)
        files[i] = folder
        for name in names:
            path = folder / name
            stage.private(path)
            files[i, name] = path
    return exp.stamps(files)


def _read(inputs, folders, pin, producer):
    require(
        (pin is None or (type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin)))
        and (
            producer is None
            or (type(producer) is str and re.fullmatch("[0-9a-f]{40}", producer))
        ),
        "wn2_pins",
    )
    names = {e.key + ".s16le" for e in inputs.examples} | {base.REPORT}
    before = _stamps(folders, names)
    manifest = stage.locked(folders[0] / base.REPORT, pin)
    meta = stage.record(manifest, "wn2_report")["producer"]
    vp.check_producer(meta)
    require(producer is None or meta["git"] == producer, "wn2_producer")
    require(
        all(stage.locked(f / base.REPORT, pin) == manifest for f in folders[1:]),
        "wn2_reports",
    )
    seen = set(inputs.reserved)
    clips, rows, lengths = [], [], {}
    for e in inputs.examples:
        name = e.key + ".s16le"
        pcm = stage.read(folders[0] / name, 2 * vp.HIGH)
        require(
            all(stage.read(f / name, 2 * vp.HIGH) == pcm for f in folders[1:]),
            "wn2_replicas",
        )
        rows.append(vp.record(e, pcm))
        pair = (e.voice, e.line.group, e.line.role)
        require(lengths.setdefault(pair, len(pcm)) == len(pcm), "wn2_duration")
        hashes = _hashes(pcm)
        require(seen.isdisjoint(hashes), "wn2_duplicate")
        seen.update(hashes)
        clips.append((e, pcm))
    require(
        manifest == _report(inputs, meta, rows)
        and before == _stamps(folders, names)
        and inputs.source == _source(),
        "wn2_changed",
    )
    return tuple(clips)


def verified(
    root: Path, pin: str | None = None, producer: str | None = None
) -> tuple[tuple[Example, bytes], ...]:
    """Authenticate both WLA2 and both WN2 banks before returning any S16LE."""
    try:
        inputs = _inputs(root)
        return _read(inputs, tuple(root / n for n in OUTPUTS), pin, producer)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        raise Invalid("wn2_invalid") from None


def run(root: Path, replica: int) -> str:
    require(type(replica) is int and replica in (1, 2), "wn2_replica")
    out = root / OUTPUTS[replica - 1]
    voices = root / "assets" / "voices"
    with stage.pending(root, out) as work, base._offline():
        inputs, meta = _inputs(root), vp.producer()
        vp.check_producer(meta)
        require(meta["versions"] == inputs.versions, "wn2_versions")
        paths, stamps = base._assets(voices)
        with redirect_stdout(None):
            rows = vp.synthesize(work, paths, inputs.examples, {})
        raw = _report(inputs, meta, rows)
        pin = sha(raw)
        stage.publish(work / base.REPORT, raw)
        _read(inputs, (work,), pin, meta["git"])
        require(
            (paths, stamps) == base._assets(voices)
            and meta == vp.producer()
            and inputs == _inputs(root),
            "wn2_drift",
        )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replica", type=int, choices=(1, 2))
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        if args.verify is not None:
            verified(args.root, args.verify)
            print(args.verify)
        else:
            print(run(args.root, args.replica))
    except (Exception, KeyboardInterrupt):
        print("wn2_invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
