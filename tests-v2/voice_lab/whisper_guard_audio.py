"""WLA7-A. Bind the two frozen, synthetic first-pause panels.

The FT77 index authenticates both grammar summaries. Reconstruct the IPA
ballots independently of either grammar, preserving separate traversals.
No labels select clips and no route, wake, permission or room is imputed.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import threading

import alternate_run as ft77
import delivery_causal_inputs as causal
import delivery_ipa as ipa
import delivery_reach_inputs as reach
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import initial_pair
import voice_design_adapter as adapter
import journey_identity as identity
import journey_run as journey
import profile_stage as stage
from transfer_reads import NAMES

IPA = "9c862b9fbf2a7419fcc59e497c2d328890c18b56f4435fdb4f682a14c0a70d17"
BA_READERS = {
    "rnnte": "47ddc0bb5fdb4704582a8e2fb1cd74ed4348708bc560d0bba7f14c66b6128c1b",
    "ctces": "36242d2a41dcc82c2acdac5b55b0f7ec7cc58e2e53d44ae2db8ac876ad26fa70",
    "turbo": "fc39cee85a7af80eebe8af5f764a4d83ca9a8d1139d446c30c785a83d26a4c24",
    "q17": "5c3a2a4585dc67b38781eaf15ce47c27872f43c9f52e5425a7ff25cc9b725cde",
    "nano": "8ea879d0398d4f479578fddd42e8f0163bf96e98013ed0fad3c0864670b2e954",
    "cohere": "cfb9db31ad8d40ade113970939aa9501fbb56390870cd2cf80cea74ecdb40e01",
}
VD_READERS = {
    "rnnte": "5ad1a7ac76dacd64ccee693796498eff905bd9b7348cb288323be64d68c45f6b",
    "ctces": "b63c26ca1d7682c8096443dc22a73036c9bddda4dcdff802ae3a613d7a3f5d8b",
    "turbo": "ec6ec98662f9bba8cfa15e5ccc6c2984834c5076702baec8f5e022da35d2368b",
    "q17": "d6e8fa112f2d060b6101f1515470c027d33420189e1b2072e33a92885ed5e92c",
    "nano": "b1117e478b6a14b829a5691e3fc7c5029eaff008073a936d3c58a1d8e0ec83a3",
    "cohere": "473acedcbb57fe491c7ec9bc6b1a0cb80059609987edfa26116d61b62a416e55",
}
PRODUCER = "367e7871f60bd85d2faa985d9fd69ab67bfe2b6f"
PLAN = "c8b3d048659f73a6f1d921ca2c1f35c0c3b938c0026f4eda6befdb0019620c2e"
HALF = 240
# 0f95939d added capture_synthetic_wire to the Rust Brain test harness.
# 03556ea1 includes the rejected-wake RPC stub and optional system clock.
# FT67 and FT77 hashed that file as a runner but neither replay executes it.
SUPPORT = "crates/nexa-brain/tests/support/mod.rs"
ORIGINAL = "61fa6cc1c6b3676978c60ea9d7b1f92a056a43f46b3b178de592bbf6a5a2846b"
WIRE = "ee32a97fb44b8d233f0522ac598097c2e8f1e30be1731a3e586028ecc2275308"
WIRE_BASIS = "db05ff85d093c2d97ef961a46d9d14b6aa3c69f291665bbcd358d01e9668b309"
TIMED = "0d09269337e0ffc56765808dcca7cb6f3bb9b3e48f606dd9d14f93948181264b"
TIMED_BASIS = "90f0ba82a6f18fcdac952c4ae17727c35ae41d682c51ea346992d0696f4992a8"


# FT67 and FT77 recorded the audio test executable's source too. These
# readers only authenticate saved synthetic inputs. They never run audiod.
AUDIO = "crates/nexa-audiod/tests/voice_lab.rs"
FROZEN = "82d057c1bda001dc3b32ca256b80f4589aa572c34d61ca3953108c9328988a96"
TEMPORAL = "7aa083f74f2ebffa4e496a5ec5ae5103eab15a70bb1e4695c9611f4eaff1c777"
TEMPORAL_BASIS = "50cdfc9d1aa785ea22825cf2222d8286333e7f74beb94641acbbbcdfe4c38e10"


def _binding(current):
    runners = current["runners"]
    pair = runners.get(SUPPORT), runners.get(AUDIO)
    choices = (
        ((ORIGINAL, FROZEN), reach.BASIS),
        ((WIRE, FROZEN), WIRE_BASIS),
        ((TIMED, FROZEN), TIMED_BASIS),
        ((TIMED, TEMPORAL), TEMPORAL_BASIS),
    )
    require(
        identity.revision(current["git"]) and current["dirty"] is False, "wla7a_runner"
    )
    for allowed, basis in choices:
        if pair == allowed:
            return basis
    raise Invalid("wla7a_runner")


def _origin(current, producer):
    _binding(current)
    runners = {**current["runners"], SUPPORT: ORIGINAL, AUDIO: FROZEN}
    return dict(current, git=producer, runners=runners)


def _basis(plan):
    source = plan["source"].copy()
    del source["git"]
    return sha(encode(dict(plan, source=source)))


def _ba1(root, current):
    basis = _binding(current)
    if current["runners"][SUPPORT] == ORIGINAL:
        return causal.load(root, IPA, BA_READERS)
    # FT75-I for known later runner pairs. Preserve both preflights,
    # the sealed FT67 plan and every inventory, vote and final drift check.
    paths, live = ipa._source(root)
    plan = dict(live, source=_origin(current, reach.PRODUCER))
    require(
        live["source"] == current
        and _basis(live) == basis
        and _basis(plan) == reach.BASIS,
        "wla7a_basis",
    )
    cases, base, layout, flags = reach._phonetic(root, IPA, plan)
    other, views, readings = reach.readers.load(root, BA_READERS)
    reach._join(cases, layout, other, views, readings)
    frames = reach.acoustic.load(root)
    clock = reach.timing.align(cases, views, frames)
    tails = reach.veto.align(root, cases, views, frames)
    ipa._inventory(root)
    runs, _, _ = ipa._restore(root / ipa.FOLDER, IPA, plan)
    tape = causal._tape(layout, *runs, flags)
    require((paths, live) == ipa._source(root), "wla7a_drift")
    return cases, base, tape, views, clock, tails, readings


def _plan(folder, pin, current):
    stage.private(folder, folder=True)
    plan = ipa._locked(folder / ipa.INDEX, pin)["plan"]
    require(
        sha(encode(plan)) == PLAN
        and plan["schema"] == "nexa-synthetic-ft77-plan-v1"
        and encode(plan["source"]) == encode(_origin(current, PRODUCER))
        and plan["router"] == ft77.CURRENT
        and plan["previous_router"] == ft77.PREVIOUS
        and plan["reader_order"] == list(NAMES)
        and plan["readers"] == VD_READERS
        and plan["order"] == list(ipa.ORDERS)
        and plan["fit"] == ipa.ipa.FIT
        and plan["models"] == ipa.phonetic.ipa.PINS
        and encode(plan["rule"]) == encode(vars(ipa.ipa.RULE)),
        "wla7a_plan",
    )
    # Only the exact preflight above can supply these local module names.
    require(
        all(
            Path(name).name == name and exp.digest(exp.LAB / name) == digest
            for name, digest in plan["code"].items()
        ),
        "wla7a_code",
    )
    return plan


def _summaries(totals, tape):
    ballots = sha(encode(list(tape.items())))
    require(type(totals) is dict and totals.keys() == {"ft75", "ft77"}, "wla7a_tables")
    for table in totals.values():
        digest = sha(encode(table["groups"]))
        require(
            table["schema"] == "nexa-synthetic-ft77-v1"
            and table["synthetic_only"] is True
            and all(
                table[k] is False
                for k in (
                    "wake_pulses_measured",
                    "production_authorized_by_report",
                    "physical_actions_measured",
                    "independent_validation",
                    "repeats_are_independent",
                )
            )
            and table["profile"] == "pause"
            and table["scheduled_per_synthesis"] == HALF
            and table["ballots"] == ballots
            and table["synthesis_digests"]
            == dict.fromkeys(ft77.table.bank.ORDERS, digest)
            and identity.digest(table["routes"])
            and type(table["route_count"]) is int
            and table["route_count"] == totals["ft77"]["route_count"] > 0,
            "wla7a_votes",
        )


def _readers(views, readings):
    # FT56-C also contains native and padded cuts; retain its whole keyed
    # ledger. Never slice an ASR dictionary by the number of scheduled waves.
    keys = list(readings[NAMES[0]][0])
    require(
        tuple(readings) == NAMES
        and keys
        and all(
            type(pair) is tuple
            and len(pair) == 2
            and all(type(side) is dict and list(side) == keys for side in pair)
            for pair in readings.values()
        )
        and {p["key"] for parts in views["pause"] for p in parts} <= set(keys),
        "wla7a_readers",
    )


def _mirror(column):
    require(
        column.keys() == {"pause"}
        and len(column["pause"]) == 2 * HALF
        and encode(column["pause"][:HALF]) == encode(column["pause"][HALF:]),
        "wla7a_mirror",
    )
    return {"pause": column["pause"][:HALF]}


def _rows(slots, tape):
    require(
        len(slots) == 2 * HALF and list(tape) == [str(i) for i in range(2 * HALF)],
        "wla7a_slots",
    )
    rows = []
    for i, (case, order, profile, wave, marks) in enumerate(slots):
        row = dict(
            case, profile=profile, onset=marks.get("onset"), end=marks.get("end")
        )
        require(
            order == ft77.table.bank.ORDERS[i // HALF]
            and profile == marks["profile"]
            and "room" not in row
            and (wave is None) == (marks["status"] != "ok")
            and (
                (row["onset"] is row["end"] is tape[str(i)] is None)
                if wave is None
                else type(row["onset"]) is type(row["end"]) is int
                and 0 <= row["onset"] < row["end"] <= wave.size
            ),
            "wla7a_slot",
        )
        if i < HALF:
            rows.append(row)
        else:
            j = i - HALF
            first = slots[j][3]
            require(
                encode(rows[j]) == encode(row)
                and tape[str(j)] == tape[str(i)]
                and (first is None) == (wave is None)
                and (wave is None or sha(wave) == sha(first)),
                "wla7a_repeat",
            )
    require(sum(s[3] is None for s in slots[:HALF]) == 4, "wla7a_unavailable")
    return rows


_VD_LOCK = threading.Lock()


@contextmanager
def _vd_source(current):
    """Scope the producer identity to the pinned VD54-E replay on this thread.

    The adapter includes its own source digest in the frozen index. Keep the
    adapter and its on-disk checks unchanged. Each recipe must independently
    observe the approved live runner before reconstructing the producer.
    """
    _binding(current)
    if current["runners"][AUDIO] == FROZEN:
        yield
        return
    owner = threading.get_ident()
    forward, reverse, bank, _ = initial_pair.PINS
    with _VD_LOCK:
        original = adapter._recipe

        def historical(pins, bank_pin):
            value = original(pins, bank_pin)
            if threading.get_ident() != owner:
                return value
            require(
                pins == dict(forward=forward, reverse=reverse)
                and bank_pin == bank
                and value["source"][AUDIO] == TEMPORAL,
                "wla7a_vd_source",
            )
            return dict(value, source={**value["source"], AUDIO: FROZEN})

        adapter._recipe = historical
        try:
            yield
            require(adapter._recipe is historical, "wla7a_drift")
        finally:
            adapter._recipe = original


def _vd54(root, pin, plan):
    # Same alternate_inputs.load, S16 and inventory digests as FT77. No
    # binaries, model sessions or second router run are needed for replay.
    data, samples, inventory = ft77._inventory(root, VD_READERS)
    require(encode(inventory) == encode(plan["inventory"]), "wla7a_inventory")
    del samples
    slots, pcm, layout, views, clock, tails, readings = data
    runs, peak, totals = ipa._restore(root / ft77.FOLDER, pin, plan)
    require(sha(ipa._files(plan, runs, peak, totals)[ipa.INDEX]) == pin, "wla7a_index")
    tape = ft77.evidence.tape(pcm, layout, runs)
    _summaries(totals, tape)
    _readers(views, readings)
    rows = _rows(slots, tape)
    first = {str(i): tape[str(i)] for i in range(HALF)}
    return rows, first, _mirror(views), _mirror(clock), _mirror(tails), readings


def load(root: Path, vd_pin: str) -> dict:
    """Return rows, ordered ballots, views, clocks, tails and all six ASR pairs."""
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and identity.digest(vd_pin)
        and all(map(identity.digest, (IPA, *BA_READERS.values(), *VD_READERS.values())))
        and tuple(BA_READERS) == tuple(VD_READERS) == NAMES
        and len({IPA, vd_pin, *BA_READERS.values(), *VD_READERS.values()})
        == 2 * len(NAMES) + 2,
        "wla7a_selection",
    )
    try:
        with journey._evidence():
            node = stage.private(root, folder=True)
            current = exp.source()
            plan = _plan(root / ft77.FOLDER, vd_pin, current)
            cases, _, tape, views, clock, tails, readings = _ba1(root, current)
            require(len(cases) == 1204 and list(cases) == list(tape), "wla7a_ba1")
            _readers(views, readings)
            ba1 = list(cases.values()), tape, views, clock, tails, readings
            with _vd_source(current):
                vd54 = _vd54(root, vd_pin, plan)
            require(
                current == exp.source()
                and os.path.samestat(node, stage.private(root, folder=True)),
                "wla7a_drift",
            )
            return dict(ba1=ba1, vd54=vd54)
    except subprocess.SubprocessError:
        raise Invalid("wla7a_checkout") from None
