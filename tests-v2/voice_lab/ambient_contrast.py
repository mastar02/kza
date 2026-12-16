"""PC4-C. Offline CPU-only contrast on previously sealed synthetic pairs."""

import re
import wave
from pathlib import Path

import ambient_contrast_cache as renewal
import ambient_contrast_inputs as inputs
import ambient_contrast_replay as acoustic
import ambient_contrast_score as score
import bridge_front as front
import experiment as exp
import quiet_floor
from experiment import require
from hybrid_run import encode, sha

SPEC = "ed13f8133dd4a9f55fe1af4328451a7f455e5962b0bb045162e9dab296688ddd"


def provenance():
    require(exp.digest(exp.LAB / "AMBIENT_CONTRAST.md") == SPEC, "protocol")
    require(
        exp.digest(exp.LAB / "AMBIENT_CONTRAST_CACHE.md") == renewal.SPEC, "amendment"
    )
    require(
        exp.digest(exp.LAB / "AMBIENT_CONTRAST_ADAPTERS.md") == renewal.ADAPTER_SPEC
        and inputs.history.CACHE[inputs.PAIRS] == renewal.HISTORICAL,
        "adapter_amendment",
    )
    return dict(
        quiet_floor.source(),
        amendment=renewal.SPEC,
        adapter_amendment=renewal.ADAPTER_SPEC,
        specification=SPEC,
        lab={
            p.name: exp.digest(p)
            for p in (
                *exp.LAB.glob("*.py"),
                exp.LAB / "PROBE_LINKS.md",
                exp.LAB / "REARM_PROOF.md",
            )
            if not p.name.startswith("test_")
        },
    )


def measure(root, data, model):
    # Each replay starts with a fresh feature history. Retain no per-frame
    # arrays, PCM or transcript in the report, including for rejected clips.
    rows = []
    for i, key in enumerate(data.cases):
        require(data.pc3_rows[i]["id"] == key, "link_order")
        raw = inputs.audio(root / "rc27pairs1", data.cases[key])
        pcm = inputs.clips(raw, data.observations[key]["clips"])
        rows.append(score.wave(i, data, pcm, model))
    return rows


def evaluate(root, folder, seal):
    source = provenance()
    data = inputs.load(root, folder, seal)
    assets = root / "assets"
    require(assets == exp.outside(assets), "models")
    oracle, stream, heads, paths, stamps, runtime = quiet_floor.load_models(assets)
    require(
        (
            acoustic.LEAD,
            acoustic.TAIL,
            acoustic.WARM,
            inputs.MAX_CLIP,
            quiet_floor.CHECK,
        )
        == (30, 10, 32, 150, 150)
        and acoustic.GATES
        == {"primary": inputs.pc3.THRESHOLD, "probe": inputs.pc3.PROBE_MIN},
        "replay_contract",
    )
    rows = measure(root, data, lambda pcm: acoustic.replay(pcm, oracle, stream, heads))
    summary = score.summarize(rows)
    inputs.recheck(root, folder, data)
    require(
        stamps == exp.stamps(paths)
        and all(
            p == exp.outside(p) and exp.digest(p) == runtime["sha256"][name]
            for name, p in paths.items()
        )
        and source == provenance(),
        "changed",
    )
    return dict(
        schema="nexa-synthetic-ambient-contrast-v1",
        synthetic_only=True,
        actions_measured=False,
        production_authorized=False,
        transcripts_measured=False,
        recovery_measured=False,
        source=source,
        inputs=data.pins,
        runtime=runtime,
        settings=dict(
            provider="CPUExecutionProvider",
            head_frames={k: head.window for k, head in heads.items()},
            gates_f32=acoustic.GATES,
            bank_veto_f32=score.BANK_MIN,
            period_us=inputs.PERIOD,
            frame_samples=inputs.FRAME,
            lead=acoustic.LEAD,
            tail=acoustic.TAIL,
            wave_warm=acoustic.WARM,
            quiet_margin=inputs.pc3.QUIET,
            bounds="zero_based_samples_half_open",
            head_and_replay_frames="one_based_from_clip",
            anchor_frames="one_based_from_wave",
            interruption_and_cap_observed=False,
        ),
        pc3=data.pc3_summary,
        summary=summary,
        waves=rows,
    )


def run(root, folder, seal, label, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and folder == exp.outside(folder)
        and folder.is_dir()
        and root != folder
        and re.fullmatch("[0-9a-f]{64}", seal)
        and re.fullmatch("pc4c-[a-z0-9]{1,16}", label),
        "destination",
    )
    path = root / (label + ".json")
    if verify is None:
        require(not path.exists() and not path.is_symlink(), "file")
    else:
        require(re.fullmatch("[0-9a-f]{64}", verify), "pin")
        inputs.read(path, verify)
    raw = encode(evaluate(root, folder, seal))
    digest = sha(raw)
    if verify is None:
        front._publish(path, raw)
    require(
        inputs.read(path, digest) == raw and (verify is None or verify == digest),
        "mismatch",
    )
    return digest


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seal")
    parser.add_argument("label")
    parser.add_argument("--verify")
    try:
        args = parser.parse_args(argv)
        print(run(args.root, args.folder, args.seal, args.label, args.verify))
        return 0
    except (
        exp.Invalid,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        EOFError,
        wave.Error,
        ImportError,
        RuntimeError,
    ):
        print("PC4-C rejected")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
