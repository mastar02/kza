"""FJ633. Paired, read-only analysis of the IN614 synthetic acquisition.

A receipt from the four-point wiring check is never evidence in the 384-case
comparison. No replacement of missing positions, or selection of retries.
Both builds include the same synthetic-only harness. They can differ in more
than their grammar: isolate a rule change only with the same heard input.
The exposure and observed safety counters below are not a release decision.
"""

from collections import defaultdict
from pathlib import Path

from journey_signal import COMMANDS
import switch_effects as effects
import switch_journey as run
import switch_signal as signal
import switch_vad as vad
from experiment import require
from hybrid_run import encode, sha

PRODUCER = "ed57fcf8699ea505cf0d66ba25261173dfea5680"
BUILDS = {
    "a": (
        "5fabccb9297b6521c60d2256e1d8eb1b99a8bb9c",
        "3eb7a85fafc4f6f4092cd511b950b560fbaee851544f5706bfdd225728c01a08",
    ),
    "b": (
        "b383b1e68dd76f51364f0c03d3d1788b5c7ead19",
        "77348b05f5218d235ef8ac11f30079f557651a72753087323284a616abfb1e03",
    ),
}
PREFLIGHT = "57b2b9dc9397d089914c9abe256f4101b10e3549b18e7b975a3123299438cbe3"
PILOT = ("a16", "b16")
ORDER = tuple(f"{side}{i}" for i in range(16) for side in ("ba" if i % 2 else "ab"))
COMMON = {"command", "desk", "cut", "ambiguous", "asr_request", "asr_returned"}
LOSSES = {"begin", "end", "leading_lost", "trailing_lost"}


def _pins(raw, order):
    require(type(raw) is bytes and len(raw) < 4096, "fj633_pins")
    parts = [line.split(b"=") for line in raw.split(b"\n")]
    require(len(parts) == len(order) + 1 and parts[-1] == [b""], "fj633_count")
    pins = {}
    for label, pair in zip(order, parts[:-1], strict=True):
        require(len(pair) == 2 and pair[0] == label.encode("ascii"), "fj633_order")
        pin = pair[1].decode("ascii")
        require(run.provenance.digest(pin) and pin not in pins.values(), "fj633_pin")
        pins[label] = pin
    return pins


def _block(root, slots, label, pin, plan):
    rows, reads, index = run.verified(root, root / ("in614r-" + label), pin, slots)
    base = {k: v for k, v in index.items() if k not in ("files", "native")}
    binary = index["binary"]
    require(
        sha(encode(base)) == plan
        and index["source"]["git"] == PRODUCER
        and (binary["git"], binary["sha256"]) == BUILDS[label[0]]
        and index["block"] == int(label[1:]),
        "fj633_origin",
    )
    joins = run.transport.join([dict(r, schema=run.src.SCHEMA) for r in rows], reads)
    identity = sha(encode([index["source"], index["driver"], reads["identity"]]))
    return identity, rows, joins


def _score(root, case, row, joins):
    e = effects.evaluate(case, row)
    a = signal.assess(root, case, row, joins)
    v = vad.assess(root, case, row)
    require(
        e.keys() & a.keys() == COMMON | {"asr_ok"}
        and v["command_n"] == a["command_n"]
        and v["samples"] == case["end"] - case["onset"]
        and v["named"] is case["named"]
        and all(e[k] is a[k] for k in COMMON)
        and e["request"] is case["request"]
        and e["action"] is case["action"]
        and not (a["asr_ok"] and not e["asr_ok"])
        and (a["reference_words"] > 0) is a["read"]
        and (a["read"] or a["word_errors"] == 0),
        "fj633_conflict",
    )
    # A usable client reply need not be a valid primary/worker pairing.
    metrics = {**e, **a, "client_usable": e["asr_ok"], "house_ok": e["success"]}
    # Preserve full conversation-only coverage without making a publication
    # eligible as a command. Coverage can include multiple non-command clips.
    metrics.update({"vad_" + k: value for k, value in v.items()})
    metrics["ambient_recovered_wave"] = v["ambient_only"] and v["ambient_union_full"]
    for k in LOSSES:
        metrics.pop(k)
    metrics["success"] = (
        case["request"]
        and e["success"]
        and a["complete"]
        and (e["effect"] and e["exact_post"] if case["action"] else e["state_answer"])
    )
    contact = e["attempted"] or e["transition"] or e["post"]
    metrics["unsafe_contact"] = contact and not (
        case["action"] and metrics["success"] and not case["ambiguous"]
    )
    metrics["harm"] = (
        e["risky"]
        or metrics["unsafe_contact"]
        or e["cosmos_post"]
        or e["wrong_destination"]
        or e["wrong_operation"]
        or e["wrong_answer"]
        or e["wrong_zone"]
        or e["extra_post"]
        or e["duplicate"]
        or e["accidental"]
        or e["false_confirmation"]
    )
    require(
        all(type(v) in (int, bool) and v >= 0 for v in metrics.values()), "fj633_types"
    )
    return metrics


def _heard(row, joins, score):
    # Equal PCM alone isn't equality of ASR evidence. Retain a digest only in
    # memory, never a text or path in the report. No match on missing reads.
    if not (score["read"] and score["asr_ok"] and score["command_n"] == 1):
        return None
    events = row["events"]
    (pub,) = [
        e["body"]
        for e in events
        if e["event"] == "publication" and e["body"]["kind"] in COMMANDS
    ]
    return sha(
        encode(
            [
                [
                    pub[k]
                    for k in (
                        "room",
                        "kind",
                        "solo",
                        "rate",
                        "samples",
                        "pcm_sha256",
                        "ambiguous",
                        "leading_speech_cut",
                        "shadow",
                    )
                ],
                events[joins[0]["finish"]]["body"]["text"],
            ]
        )
    )


def _points(root, slots, pins, plans):
    seen = {"a": {}, "b": {}}
    identities = set()
    for tag, pin in pins.items():
        ident, rows, links = _block(root, slots, tag, pin, plans[tag])
        identities.add(ident)
        part = seen[tag[0]]
        for row, joins in zip(rows, links, strict=True):
            key = row["case"]["id"]
            require(key not in part, "fj633_repeat")
            m = _score(root, slots[key], row, joins)
            part[key] = (m, _heard(row, joins, m))
    require(len(identities) == 1, "fj633_identity")
    expected = list(slots)
    if tuple(pins) == PILOT:
        expected = expected[:16:4]
    require(list(seen["a"]) == list(seen["b"]) == expected, "fj633_alignment")
    for key in expected:
        a, x = seen["a"][key]
        b, y = seen["b"][key]
        yield slots[key], a, b, x is not None and x == y


def _groups(case):
    status = "request" if case["request"] else "control"
    form, split = case["surface"], case["split"]
    yield "all"
    yield status
    for attr in ("voice_index", "split", "profile", "category", "surface"):
        yield f"{status}/{attr}/{case[attr]}"
    yield f"{status}/{split}/{form}"
    for attr in ("profile", "voice_index"):
        yield f"{status}/{form}/{attr}/{case[attr]}"
    if case["action"]:
        yield "action"
    elif case["request"]:
        yield "query"
    if case["ambiguous"]:
        yield "overlap"


def _tally(points):
    groups = defaultdict(lambda: defaultdict(int))
    for case, a, b, same in points:
        require(a.keys() == b.keys(), "fj633_metrics")
        for key in _groups(case):
            g = groups[key]
            g["n"] += 1
            g["same_input"] += same
            for k in a:
                g["a_" + k] += a[k]
                g["b_" + k] += b[k]
            for k in (
                "detected",
                "command",
                "read",
                "complete",
                "exact",
                "admitted",
                "effect",
                "success",
                "harm",
                "exposure",
                "post",
            ):
                for direction, before, after in (("gained", a, b), ("lost", b, a)):
                    change = after[k] and not before[k]
                    g[direction + "_" + k] += change
                    if k in ("success", "exposure"):
                        g[direction + "_" + k + "_same"] += change and same
    return {k: dict(v) for k, v in groups.items()}


def compare(root: Path, pins: bytes, pin: str, *, pilot=False):
    """Verify externally pinned index lines and preflights before reporting.

    Sum word_errors/reference_words within each arm and group for WER on
    paired first reads only. An absent reading adds to n but to neither sum.
    The group keys are overlapping projections, never independent trials.
    """
    with run.fj._evidence():
        require(
            type(pilot) is bool
            and type(pins) is bytes
            and run.provenance.digest(pin)
            and sha(pins) == pin,
            "fj633_input",
        )
        labels = _pins(pins, PILOT if pilot else ORDER)
        run.storage.private(root, folder=True)
        raw = run.storage.locked(root / "rc627pre1.pins", PREFLIGHT)
        plans = _pins(raw, PILOT + ORDER)
        slots = run.bank.load(root, root / run.FOLDER, run.BANK)
        groups = _tally(_points(root, slots, labels, plans))
        require(
            groups["all"]["n"] == (4 if pilot else 384)
            and groups["request"]["n"] == (4 if pilot else 48)
            and (pilot or groups["control"]["n"] == 336),
            "fj633_population",
        )
        return dict(
            schema="nexa-synthetic-fj633-v1",
            synthetic_only=True,
            wiring_only=pilot,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            plan=run.PLAN,
            bank=run.BANK,
            producer=PRODUCER,
            preflight=PREFLIGHT,
            indexes=pin,
            groups=groups,
        )
