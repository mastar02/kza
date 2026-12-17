"""RW13. Bind Linux CPU topology and the immutable RW6 inputs and worker."""

import platform
import re
import sys
from pathlib import Path

import experiment as exp
import review_locality_boot as boot
import review_perf_inputs as rw6
from experiment import require
from verifier_io import encode, sha

PROTOCOL = "52cfdc8b1d064e941c636525c9990a0e83a5969c0d662844a6555045ffc24b72"
SYSFS = Path("/sys/devices/system/cpu")
FROZEN = {
    "review_perf.py": "fc4bdc1ca200ab4ef97a9a2ecfa49dc4f166081ff8c8f7716f4edc4395eaec3b",
    "review_perf_inputs.py": "c88d050522d1e74d8b91c0bfcc53db28039857cef8b1bc0eb3e9c9070feb9f32",
    "review_perf_score.py": "fd90f8607eb9991c91d254e48e1c72644176e4092d425dcce1a6b7110540271b",
    "review.py": "74fa81af96339a9d5b71d01aed36dc28b66fe888882d07c5dafe36ab9845c8b3",
    "whisper_slot.py": "ee713963ff591c8045cc2bcaf015b442a67085c8f2bb4954516eb1520ab2024d",
    "offline.py": "629455a51970a1bc5007c07771526085688883fd15f8afc3ea5ab8c10a8efb8e",
}


def cpulist(text):
    cpus = []
    for field in text.split(","):
        require(re.fullmatch(r"[0-9]{1,2}(?:-[0-9]{1,2})?", field), "rw13_cpulist")
        ends = field.split("-")
        a, b = int(ends[0]), int(ends[-1])
        require(a <= b < 48, "rw13_cpu_range")
        cpus.extend(range(a, b + 1))
    require(cpus == sorted(set(cpus)), "rw13_duplicate_cpu")
    return cpus


def read(path):
    return path.read_text(encoding="ascii").strip()


def topology():
    try:
        return _topology()
    except (OSError, ValueError):
        # Missing CPUs, unreadable sysfs or malformed numeric identifiers.
        raise exp.Invalid("rw13_sysfs") from None


def _topology():
    require(sys.platform == "linux" and platform.machine() == "x86_64", "rw13_host")
    online = cpulist(read(SYSFS / "online"))
    require(
        online == cpulist(read(SYSFS / "present")) == list(boot.FREE),
        "rw13_inventory",
    )
    cores, siblings, l3, packages = [], [], [], []
    for i in online:
        root = SYSFS / f"cpu{i}"
        topo = root / "topology"
        core = i % 24
        package = int(read(topo / "physical_package_id"))
        key = int(read(topo / "core_id"))
        pair = cpulist(read(topo / "thread_siblings_list"))
        require(pair == [core, core + 24] and min(package, key) >= 0, "rw13_smt")
        caches = [
            p for p in (root / "cache").glob("index*") if read(p / "level") == "3"
        ]
        require(
            len(caches) == 1 and read(caches[0] / "type") == "Unified", "rw13_cache"
        )
        shared = cpulist(read(caches[0] / "shared_cpu_list"))
        require(shared == [j for j in online if j % 24 // 6 == core // 6], "rw13_l3")
        cores.append(key)
        packages.append(package)
        if i == core:
            siblings.append(pair)
            if core % 6 == 0:
                l3.append(shared)
    require(
        len(set(packages)) == 1 and cores[:24] == cores[24:] and len(set(cores)) == 24,
        "rw13_package",
    )
    return dict(
        online=online, package=packages[0], cores=cores[:24], siblings=siblings, l3=l3
    )


def provenance():
    require(exp.digest(exp.LAB / "REVIEW_LOCALITY.md") == PROTOCOL, "rw13_protocol")
    for name, digest in FROZEN.items():
        directory = (
            exp.LAB if name.startswith("review_perf") else rw6.WORKER / "nexa_ml"
        )
        require(exp.digest(directory / name) == digest, "rw13_reference")
    names = (
        "review_locality.py",
        "review_locality_boot.py",
        "review_locality_inputs.py",
        "review_locality_score.py",
        "fresh_bank.py",
        "phase_repeat_inputs.py",
    )
    return dict(
        protocol_sha256=PROTOCOL,
        runners={name: exp.digest(exp.LAB / name) for name in names},
        topology=topology(),
        jobs=[boot.job(i) for i in range(len(boot.SCHEDULE))],
        nice=13,
        fixed_env=boot.FIXED,
        unset_prefixes=list(boot.STRIP),
    )


def bind(root):
    environment = provenance()
    reference, signals, verify, historical = rw6.bind(root)
    plan = dict(rw6=reference, rw6_plan_sha256=historical, **environment)
    pin = sha(encode(plan))

    def recheck():
        verify()
        require(encode(provenance()) == encode(environment), "rw13_drift")
        require(sha(encode(plan)) == pin, "rw13_plan_changed")

    return plan, signals, recheck, pin
