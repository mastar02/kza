"""AC997. Audit AC991 on the sealed synthetic BA1 inventory read by AC993."""

from pathlib import Path

import background_frames as frames
import background_inputs as inputs
import background_panel as panel
from experiment import require
from hybrid_run import encode, sha

_PROTOCOL = "454510c7ead7868821b2fa03e76c8e57ab985c01d34b438bfc665a29dc871edb"
_ARMS = ("original", "normal", "strict", "cooldown")
# Positional invariants of BA1. The two off goals are subsets of requests.
_CENSUS = dict(all=1204, requests=222, controls=982, f02=28, f04=20)
_FRAMES = 156_963


def _order(items, reverse):
    return reversed(items) if reverse else iter(items)


def _pass(bank, reverse):
    """Bind even empty views. Reverse the traversal, never the capture ordinals."""
    reports = {}
    for arm in _order(_ARMS, reverse):
        events = bank.events[arm]
        bound = {}
        for key in _order(bank.cases, reverse):
            clips = events[key]["clips"]
            for i in _order(range(len(clips)), reverse):
                pin = sha(encode(clips[i]))
                observation = frames.measure(
                    bank.waves[key], bank.frames[key], clips[i]
                )
                bound[key, i] = (pin, observation)

        # Only this reader creates the panel input. Bind by source identity
        # and ordinal, not length, score, equality of outcomes or finish order.
        observations = {}
        sealed = []
        for key, event in events.items():
            clips = event["clips"]
            rows = []
            for i, clip in enumerate(clips):
                pair = bound.pop((key, i), None)
                require(pair is not None and pair[0] == sha(encode(clip)), "ac997_clip")
                rows.append(pair)
            observations[key] = tuple(row[1] for row in rows)
            sealed.append((key, rows))
        require(not bound, "ac997_unbound")
        receipt = sha(encode([arm, sealed]))
        before = sha(encode(list(observations.items())))
        report = panel.report(bank.cases, events, observations)
        require(before == sha(encode(list(observations.items()))), "ac997_observations")
        total = report["total"]
        require(
            {k: t["n"] for k, t in total.items()} == _CENSUS
            and total["all"]["publications"]["all"]["n"]
            == sum(map(len, observations.values())),
            "ac997_totals",
        )
        reports[arm] = dict(report=report, observations_sha256=receipt)
    return {a: reports[a] for a in _ARMS}


def _read(root, reverse, binding=None):
    bank = inputs.prepare(root)
    require(
        type(bank) is inputs.Bank
        and tuple(bank.events) == _ARMS
        and all(
            list(view) == list(bank.cases)
            for view in (bank.frames, bank.waves, *bank.events.values())
        )
        and len(bank.cases) == _CENSUS["all"]
        and sum(map(len, bank.frames.values())) == _FRAMES,
        "ac997_inputs",
    )
    seal = bank.binding()
    require(binding is None or binding == seal, "ac997_reopened")
    reports = _pass(bank, reverse)
    require(seal == bank.binding(), "ac997_changed")
    return seal, reports


def evaluate(root: Path) -> dict:
    """Reopen sealed sources between passes and once after the final measurement."""
    protocol = Path(__file__).with_name("VOICE_BACKGROUND.md")
    require(sha(protocol.read_bytes()) == _PROTOCOL, "ac997_protocol")
    seal, reports = _read(root, False)
    _, repeated = _read(root, True, seal)
    require(encode(reports) == encode(repeated), "ac997_direction")
    final = inputs.prepare(root)
    require(
        type(final) is inputs.Bank
        and final.binding() == seal
        and sha(protocol.read_bytes()) == _PROTOCOL,
        "ac997_final",
    )
    return dict(
        protocol_sha256=_PROTOCOL,
        bank_sha256=seal,
        reports_sha256=sha(encode(reports)),
        reverse_equal=True,
        waves=_CENSUS["all"],
        frames=_FRAMES,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        arms=reports,
    )
