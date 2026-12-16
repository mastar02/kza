"""OF6-C. CPU-only paired synthetic reads. Never constructs an action or vote."""

from __future__ import annotations

import gc
from importlib.metadata import version
import os
from pathlib import Path
import platform
import re
import resource
import stat
import sys
import time

import numpy as np

import aux_tempo as aux
import experiment as exp
import followup_audio as of
import followup_aux_score as score
import shadow_inputs as sv
import sherpa_matrix as sm
from boundary_audit import read
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PROTOCOL = "85e12094e2039f2d0e301d615d6c572f8c6bbb22"
PLAN = "ace89ac1de1b684f5bc11613f5db2464e4faccf3846302008b07c15344c656ca"
UNION = 39  # All deliveries and references in the pinned OF6 archive.
ENGINES = ("nano", "cohere", "canary")
CAPTURE = "of6-native-rc42of6p2.jsonl"
PRODUCER = "eb2c03247752a866c29fcf1b2f8cff83a7533b75"
NATIVE = "ae69d024bb9693a8dbd3ce85b82b55c2024290019ad0bf3c036da8fc755f405e"
READS = "of6-reads-rc43of6r1"
READER = "a5e3fc05cdebc1680f5631cfdfdb130efa789fc2"
REPORT = "980f955c70eac588dd4087f70e7d56d492e99c18a53a048daf6f17f19b0c14ef"
FILES = (
    "followup_aux.py",
    "followup_aux_score.py",
    "FOLLOWUP_AUX.md",
    "FOLLOWUP_AUX_COUNTS.md",
    "followup_audio.py",
    "aux_tempo.py",
    "shadow_inputs.py",
    "speaker_reads.py",
    "endpoint_reads.py",
    "phase_repeat_inputs.py",
    "hybrid_run.py",
    "rebind_reads.py",
    "boundary_audit.py",
)


def _historical_source(old, live):
    # Authenticate the archived producer independently of this commit. All
    # pre-existing voice lab sources must be unchanged except test fixtures.
    require(
        old["git"] == READER
        and encode(old) == encode(dict(live, git=READER))
        and exp.version(["git", "rev-parse", "--verify", READER + "^{commit}"])
        == READER,
        "of6c_reader",
    )
    changed = exp.version(
        [
            "git",
            "diff",
            "--no-renames",
            "--name-only",
            "--diff-filter=MDT",
            READER,
            live["git"],
            "--",
            "tests-v2/voice_lab",
        ]
    )
    require(
        set(changed.splitlines()) <= {"tests-v2/voice_lab/test_followup_audio.py"},
        "of6c_reader_changed",
    )


def _baseline(root):
    out = root / READS
    columns, body = of._files(out)
    require(sha(body) == REPORT, "of6c_pin")
    record = parse(body)
    bank, cases, events, meta = of._inputs(root, (root / CAPTURE, PRODUCER, NATIVE))
    current = of._context(meta)
    _historical_source(record["source"], current["source"])
    require(
        encode(record) == body
        and len(body) <= 2**20
        and record["load"].keys() == {"before", "load_ms", "ready"}
        and of.ks.binder.timing(record["load"]["load_ms"])
        and all(type(s[0]) is int for s in record["samples"]),
        "of6c_archive",
    )
    # Preserve the pinned report as-is. The only field that can differ
    # between authenticated checkouts is their respective Git attribution.
    frozen = dict(
        current, source=record["source"], assessment=of._summary(cases, events, columns)
    )
    _, totals = of.ep.compare(cases, events, bank, inputs=columns)
    require(totals == dict(unique_pairs=UNION, deliveries=84, signals=12), "of6c_count")
    files = {k: sha(raw) for k, raw in columns.items()}
    of.ep.validate(body, frozen, totals, files)
    require(of._files(out) == (columns, body), "of6c_reader_drift")
    return (bank, cases, events, columns), dict(
        reader=READER,
        producer=PRODUCER,
        native=NATIVE,
        report=REPORT,
        manifest=record["manifest"],
        files=files,
        archive=READS,
    )


def _plan(bank, cases, events, columns):
    require(tuple(cases) == of.KEYS and set(events) == set(of.ARMS), "of6c_grid")
    pairs = of._pairs(events, columns)
    identities = {}
    descriptors, payloads, slots = [], [], []
    for index, (key, case) in enumerate(cases.items()):
        signal = of.ep.pcm(read(bank / (key + ".wav"), 2**20), case)
        for arm in of.ARMS:
            event = events[arm][index]
            require(
                len(events[arm]) == 12
                and event["id"] == key
                and event["sha256"] == case["sha256"]
                and len(event["clips"]) == 1
                and len(pairs[arm][key]) == 2,
                "of6c_slots",
            )
            spec = event["clips"][0]
            a, b = spec["start"], spec["end"]
            require(
                type(a) is int and type(b) is int and 0 <= a < b <= len(signal),
                "of6c_interval",
            )
            pin = sha(signal[a:b])
            if arm == "reference":
                require(spec["kind"] == 0, "of6c_reference")
            else:
                native = event["clip"]
                require(
                    spec["kind"] == native["kind"] == 3
                    and pin == native["pcm"]
                    and a == native["start"]
                    and b == native["end"],
                    "of6c_identity",
                )
            identity = (key, case["sha256"], a, b, pin)
            if identity not in identities:
                i = len(descriptors)
                identities[identity] = i
                descriptors.append(
                    dict(
                        interval=i,
                        id=key,
                        wav=case["sha256"],
                        start=a,
                        end=b,
                        samples=b - a,
                        pcm=pin,
                    )
                )
                # Backing bytes are immutable. Pass no labels or alternative
                # transcripts to either recognizer call.
                pcm = np.frombuffer(signal[a:b].tobytes(), dtype="<f4")
                payloads.append((pcm, pin))
            slots.append(
                dict(
                    arm=arm,
                    id=key,
                    item=of.ITEMS[int(key.split("-")[2])],
                    group="validation" if key.startswith("tune-2-") else "explore",
                    interval=identities[identity],
                )
            )
    require(len(identities) == UNION and len(slots) == 84, "of6c_intervals")
    score._coverage(slots, len(descriptors))
    return (cases, slots, descriptors, pairs), payloads


def _engine(root, name):
    require(name in ENGINES, "of6c_engine")
    plan = (exp.LAB / "FOLLOWUP_AUX.md").read_bytes().partition(b"\n## CLI")[0]
    require(sha(plan) == PLAN, "of6c_protocol")
    source = sm.lineage()
    folder = root / sv.ARCHIVE

    def checked(file, pin):
        raw = read(file, of.ep.LIMIT)
        require(sha(raw) == pin, "of6c_sm1_pin")
        return raw

    index = sv._pins(checked(folder / "output.pins", sv.OUTPUT), sv.INDEX)
    require(
        tuple(index) == sv.INDEX
        and checked(folder / "commit", index["commit"]) == (sv.COMMIT + "\n").encode(),
        "of6c_sm1",
    )
    pins = sv._pins(
        checked(folder / name / "output.pins", index[name + "/output.pins"]), sv.OUTPUTS
    )
    prior = parse(checked(folder / name / "report.json", pins["report.json"]))
    sv._identity(prior, name)
    require(prior["source"] == dict(source, commit=sv.COMMIT), "of6c_adapter")
    files = {k: exp.digest(exp.LAB / k) for k in FILES}
    return dict(
        name=name,
        source=dict(git=source["commit"], files=files | source["sources"]),
        sm1=dict(bundle=sv.OUTPUT, commit=sv.COMMIT, report=pins["report.json"]),
        model=prior["model"],
        environment=prior["environment"],
    )


def _inputs(root, name):
    original, baseline = _baseline(root)
    plan, payloads = _plan(*original)
    context = dict(
        schema="nexa-of6-aux-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        preregistration=PROTOCOL,
        baseline=baseline,
        **_engine(root, name),
    )
    turbo = of.ep.br.si.weights(root)
    assets = sm.models.verify(root / "assets/asr37", name)
    require(assets[0] == context["model"], "of6c_model")
    return plan, payloads, context, (turbo, assets[1])


def _runtime(so, name):
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        soundfile=version("soundfile"),
        sherpa=so.__version__,
        runtime=sm.build.identify(name, so),
        threads=2,
        method="greedy_search",
        provider="cpu",
    )


def _decode(root, context, payloads):
    require(
        sys.platform == "linux" and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "of6c_cpu",
    )
    import sherpa_onnx as so

    name = context["name"]
    require(_runtime(so, name) == context["environment"], "of6c_runtime")
    t0 = time.perf_counter_ns()
    recognizer = sm.models.configure(name, root / "assets/asr37", so.OfflineRecognizer)
    load_ms = (time.perf_counter_ns() - t0) / 1e6
    warm = []
    for seconds in (1, 3):
        quiet = np.frombuffer(bytes(64000 * seconds), dtype="<f4")
        obs = sm.observe(recognizer, quiet, sha(quiet))
        warm.append(dict(nonempty=bool(obs.pop("text").strip()), **obs))
    measurements = [sm.observe(recognizer, pcm, pin) for pcm, pin in payloads]
    del recognizer
    gc.collect()
    require(_runtime(so, name) == context["environment"], "of6c_runtime_drift")
    return measurements, dict(
        load_ms=load_ms,
        warm=warm,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _generate(root, context, payloads, descriptors):
    columns, telemetry = {}, {}
    for order in score.ORDERS:
        indices = list(range(len(descriptors)))
        if order == "reverse":
            indices.reverse()
        (measurements, costs), status = sm.diagnostics.monitored(
            _decode,
            root,
            context,
            [payloads[i] for i in indices],
        )
        telemetry[order] = aux._telemetry(dict(**costs, native_diagnostics=status))
        body = []
        for i, obs in zip(indices, measurements, strict=True):
            pcm, pin = payloads[i]
            require(
                sha(pcm) == pin == descriptors[i]["pcm"]
                and not pcm.flags.writeable
                and obs.keys() == {"text", "latency_ms", "cpu_ms"},
                "of6c_decode",
            )
            body.append(encode(dict(**descriptors[i], **obs)))
        columns[order] = b"".join(body)
    return columns, telemetry


def _report(plan, context, columns, telemetry):
    return encode(
        dict(
            **context,
            analysis=score.evaluate(plan, columns),
            files={k: sha(body) for k, body in columns.items()},
            resources={k: aux._telemetry(telemetry[k]) for k in score.ORDERS},
        )
    )


def _files(out):
    mark = of.ks.ks._directory(out)
    names = {k + ".jsonl" for k in score.ORDERS} | {"report.json"}
    require({p.name for p in out.iterdir()} == names, "of6c_inventory")
    for n in names:
        s = (out / n).lstat()
        require(
            stat.S_ISREG(s.st_mode)
            and stat.S_IMODE(s.st_mode) == 0o600
            and s.st_nlink == 1,
            "of6c_output",
        )
    result = (
        {k: read(out / (k + ".jsonl"), 2**20) for k in score.ORDERS},
        read(out / "report.json", 2**20),
    )
    require(of.ks.ks._directory(out) == mark, "of6c_directory")
    return result


def _run(root, out, name, seal):
    require(name in ENGINES, "of6c_engine")
    with of.ks._destination(root, out, seal, rf"of6-aux-{name}-[a-z0-9-]{{1,48}}"):
        if seal is not None:
            columns, body = _files(out)
            require(sha(body) == seal, "of6c_report_pin")
        plan, payloads, context, stamps = _inputs(root, name)
        if seal is None:
            columns, telemetry = _generate(root, context, payloads, plan[2])
            body = _report(plan, context, columns, telemetry)
        report = parse(body)
        require(
            len(body) <= 2**20
            and body == _report(plan, context, columns, report["resources"]),
            "of6c_replay",
        )
        _, _, current, again = _inputs(root, name)
        require(encode(current) == encode(context) and stamps == again, "of6c_drift")
        if seal is None:
            out.mkdir(mode=0o700)
            for k, raw in columns.items():
                of.ep.publish(out / (k + ".jsonl"), raw)
            of.ep.publish(out / "report.json", body)
        require(_files(out) == (columns, body), "of6c_after")
        return columns, report


def load_verified(root: Path, out: Path, name: str, seal: str):
    """Verify without importing Sherpa or constructing a model."""
    require(type(seal) is str and re.fullmatch(of.ep.DIGEST, seal), "of6c_seal")
    return _run(root, out, name, seal)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--engine", choices=ENGINES, required=True)
    p.add_argument("--verify", metavar="REPORT_SHA256")
    a = p.parse_args(argv)
    try:
        run = _run if a.verify is None else load_verified
        _, report = run(a.root, a.out, a.engine, a.verify)
        print(sha(encode(report)))
        return 0
    except sm.diagnostics.BackendError:
        print("OF6-C native decoder failure")
    except exp.Invalid as error:
        print(
            "OF6-C rejected",
            str(error) if re.fullmatch("[a-z0-9_]{1,48}", str(error)) else "invalid",
        )
    except Exception:
        print("OF6-C rejected")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
