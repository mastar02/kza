"""LP7. Explain observed differences between four authenticated LP5 lanes."""

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import re
import signal
import struct
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_join as rpc
import late_prefix_run as lp5
import measure

pair = lp5.paired
BITS = pair.journey_delta.BITS
AXES = {
    "forward": ("af", "bf"),
    "reverse": ("ar", "br"),
    "before": ("af", "ar"),
    "after": ("bf", "br"),
}
_LANES = lp5.pool.LANES
_LINKS = {
    "ambiguous",
    "missing_finish",
    "missing_call",
    "possible_missing_call",
    *(
        prefix + code.lower()
        for code in rpc.CODES
        for prefix in ("client_", "server_", "possible_server_")
    ),
}
# A diagnostic order. Later checks can invalidate a previously successful read.
STAGES = (
    "capture",
    "window",
    "publication",
    "stt_request",
    "stt_output",
    "quality",
    "retry",
    "authorization",
    "result",
    "post_turn",
    "validation",
    "risk",
    "score",
)


def _load(root, cases, specs):
    # Same bundle checks as LP5. Retain each per-attempt join before the
    # first-command reduction loses the difference between failure and ambiguity.
    data = {k: [] for k in _LANES}
    links = {k: [] for k in _LANES}
    for expected, (name, pin) in zip(lp5.BLOCKS[: len(specs)], specs, strict=True):
        meta, lanes = lp5.pool.verified(root, root / ("lp5-" + name), pin, cases)
        require(
            (meta["arm"], meta["batch"]) == expected and lanes.keys() == data.keys(),
            "lp5_order",
        )
        for lane in _LANES:
            rows, calls, index = lanes[lane]
            data[lane].extend(lp5._triples(root, cases, rows, calls, index))
            links[lane].extend(rpc.join(rows, calls))
    return data, links


@dataclass(frozen=True, repr=False)
class _Call:
    public: dict
    pin: str
    output: str | None


def _calls(row, links, observation):
    events = row["events"]
    starts = [i for i, event in enumerate(events) if event["event"] == "asr"]
    require([link["start"] for link in links] == starts, "lp7_calls")
    pub = next(
        (
            e["body"]
            for e in events
            if e["event"] == "publication" and e["body"]["kind"] in pair.signal.COMMANDS
        ),
        None,
    )
    turn = next(
        (
            i
            for i, e in enumerate(events)
            if e["event"] == "turn"
            and "admitted" in e["body"]["value"]
            and pub
            and e["body"]["id"] == pub["id"]
        ),
        len(events),
    )
    attempts = []
    for link in links:
        start, end = link["start"], link["finish"]
        key, n = rpc._request(events[start]["body"], False)
        reasons = link["reasons"]
        require(type(reasons) is list and set(reasons) <= _LINKS, "lp7_rpc")
        text = quality = None
        state = "missing_finish"
        if end is not None:
            event = events[end]
            body = event["body"]
            require(event["event"] == "asr_end" and body["start"] == start, "lp7_join")
            if "error" in body:
                state = rpc.CODES[body["error"]]
                require(state != "OK", "lp7_client")
            else:
                _, _, q = rpc._response(body, False)
                quality = dict(zip(rpc.SCORES, struct.unpack("<fff", q), strict=True))
                text = body["text"]
                state = "OK"
        require(
            type(link["paired"]) is bool
            and link["paired"] == (state == "OK" and not reasons),
            "lp7_pair",
        )
        public = dict(
            after_turn=start > turn,
            samples=n,
            same_publication=bool(
                pub and (key, n) == (pub["pcm_sha256"], pub["samples"])
            ),
            paired=link["paired"],
            reasons=reasons,
            client=state,
            quality=quality,
        )
        attempts.append(_Call(public, key, text))
    if observation["reads"]:
        require(
            attempts
            and attempts[0].public["paired"]
            and attempts[0].public["same_publication"]
            and attempts[0].output == observation["text"],
            "lp7_first",
        )
    return attempts


def _checks(c, item, observation):
    """Unsatisfied conjuncts of FJ1, not causal claims or extra admission rules."""
    b, sig, t = item["bits"], item["signal"], item["clock"]
    status = dict(
        request=c["request"],
        complete=sig["complete"],
        session=t["session_ok"],
        clock=t["clock_ok"],
        tail=t["tail_ok"],
    )
    success = dict(**status, reply=b["reply"], safe=not b["risky"])
    contact = b["attempted"] or observation["transition"]
    attempt = dict(
        **status,
        action=c["action"],
        one_turn=len(observation["decision"]["decisions"]) == 1,
        admitted=b["admitted"],
        quiet=t["tail"] == "quiet",
        no_model=not item["effects"]["model"],
    )
    require(
        b["success"] == all(success.values())
        and observation["unverified_attempt"]
        == (contact and not all(attempt.values())),
        "lp7_proof",
    )
    return dict(
        missing_for_success=[k for k, v in success.items() if not v]
        if c["request"]
        else None,
        missing_for_attempt=[k for k, v in attempt.items() if not v]
        if contact
        else None,
    )


@dataclass(frozen=True, repr=False)
class _View:
    obs: dict
    calls: list
    public: dict


def _view(c, triple, o, links, residual):
    row, item, _ = triple
    t, sig = item["clock"], item["signal"]
    calls = _calls(row, links, o)
    labels = o["decision"]["labels"]
    rooms = row["audio"]["rooms"]
    # Publication counters are downstream of selection. A missing publication
    # never proves a missing window or a particular crop.
    counts = {
        k: [r[k] for r in rooms]
        for k in pair.signal.COUNTERS
        if any(r[k] for r in rooms)
    }
    published = {
        k: counts.pop(k) for k in ("published", "selected_unpublished") if k in counts
    }
    window = None
    if o["bits"]["command"]:
        window = {
            k: o.get(k)
            for k in (
                "status",
                "samples",
                "begin",
                "end",
                "loss",
                "leading_lost",
                "trailing_lost",
            )
        }
        window["floor"] = dict(status=residual["status"])
        if residual["metrics"] is not None:
            zone, metrics = residual["metrics"]
            window["floor"].update(
                first_witness=zone,
                **{
                    k: metrics[k]
                    for k in ("lower_samples", "lower_energy_s16_sq", "lower_zones")
                },
            )
    wake, rms, shadow = o["evidence"]
    public = dict(
        capture=counts,
        window=window,
        publication=dict(
            **published,
            warning=o["warning"],
            eligible=o["eligible"],
            noncommand_only=o["noncommand_only"],
            choice=[
                [kind, pair.signal.ROOMS.index(room), *rest]
                for kind, room, *rest in o["choice"]
            ],
            wake=wake,
            rms=rms,
            shadow=bool(shadow),
        ),
        calls=[a.public for a in calls],
        read=o["read"],
        authorization=dict(
            admission=labels["admission"],
            decisions=o["decision"]["decisions"],
            model_calls=labels["model_calls"],
        ),
        result=dict(
            **{
                k: labels[k]
                for k in (
                    "posts",
                    "playback",
                    "response",
                    "prompt",
                    "turn_update",
                    "state_change",
                    "reply",
                    "tail",
                )
            },
            receipts=o["decision"]["receipts"],
            device_ok=item["effects"]["device_ok"],
        ),
        validation=dict(
            complete=sig["complete"],
            signal=sig["reasons"],
            clock_ok=t["clock_ok"],
            tail_ok=t["tail_ok"],
            session_ok=t["session_ok"],
            reasons=t["reasons"],
        ),
        risk=dict(
            unverified_attempt=o["unverified_attempt"],
            reasons=sorted(
                set(item["flags"])
                & (
                    lp5.score._REJECT
                    | {
                        "implicit_ambiguity",
                        "admitted_unbound",
                        "unverified_attempt",
                        "fault_not_contained",
                    }
                )
            ),
        ),
        **_checks(c, item, o),
        first=o["first"],
        bits=o["bits"],
    )
    return _View(o, calls, public)


def _first(a, b):
    """Compare wire output, lexical content and wire f32 metadata separately."""
    stage = set()
    same = dict(input=None, output=None, words=None, quality=None)
    if not a or not b:
        if bool(a) != bool(b):
            stage.add("stt_request")
        return stage, same
    x, y = a[0], b[0]
    left, right = x.public, y.public
    same["input"] = (x.pin, left["samples"]) == (y.pin, right["samples"])
    if not same["input"] or any(
        left[k] != right[k] for k in ("after_turn", "same_publication")
    ):
        stage.add("stt_request")
    if x.output is not None and y.output is not None:
        same["output"] = x.output == y.output
        same["words"] = measure.words(x.output) == measure.words(y.output)
        same["quality"] = encode(left["quality"]) == encode(right["quality"])
        if not same["quality"]:
            stage.add("quality")
    if same["output"] is False or left["client"] != right["client"]:
        stage.add("stt_output")
    if any(left[k] != right[k] for k in ("paired", "reasons")):
        stage.add("validation")
    return stage, same


def _following(calls, after):
    # In-memory comparison only. No individual strings or clip hashes are emitted.
    return [
        (c.pin, c.output, encode(c.public))
        for c in calls[1:]
        if c.public["after_turn"] is after
    ]


def _regained(a, b, change):
    """Only a nested interval can bound the original lost residual actually added."""
    if change is None or change < 0 or a["end"] != b["end"]:
        return None
    if change == 0:
        return 0

    def lower(v):
        if not v["leading_lost"]:
            return 0
        return v["floor"].get("lower_samples")

    x, y = lower(a), lower(b)
    if x is None or y is None:
        return None
    require(0 <= x - y <= change, "lp7_floor")
    return x - y


def _edge(left, right, branch):
    x, y = left.public, right.public
    a, b = left.obs, right.obs
    changed, same = _first(left.calls, right.calls)
    for key in (
        "capture",
        "publication",
        "authorization",
        "result",
        "validation",
        "risk",
    ):
        if encode(x[key]) != encode(y[key]):
            changed.add(key)
    shadow_change = a["evidence"][2] != b["evidence"][2]
    if shadow_change:
        changed.add("publication")
    both = bool(x["window"] and y["window"])
    same["clip"] = a["pcm_sha256"] == b["pcm_sha256"] if both else None
    if both and (not same["clip"] or x["window"] != y["window"]):
        changed.add("window")
    for name, post in (("retry", False), ("post_turn", True)):
        if _following(left.calls, post) != _following(right.calls, post):
            changed.add(name)
    lost = [k for k in BITS if a["bits"][k] and not b["bits"][k]]
    gained = [k for k in BITS if b["bits"][k] and not a["bits"][k]]
    deltas = set(lost + gained)
    if x["read"] != y["read"] or "asr_ok" in deltas:
        changed.add("validation")
    if deltas.intersection(("attempted", "effect", "reply")):
        changed.add("result")
    if deltas.intersection(
        ("risky", "accidental", "duplicate", "false_confirmation", "exposure")
    ):
        changed.add("risk")
    if x["first"] != y["first"] or "success" in deltas:
        changed.add("score")
    stages = [s for s in STAGES if s in changed]
    require(a == b or stages, "lp7_unclassified")
    result = dict(
        first=stages[0] if stages else "same",
        stages=stages,
        lp5_changed=a != b,
        same=same,
        shadow_changed=shadow_change,
        lost=lost,
        gained=gained,
    )
    if branch:
        delta = pair._pair(a, b)
        result.update(
            lp5=delta,
            recovered_lower_samples=_regained(x["window"], y["window"], delta["shift"]),
        )
    return result


def _summary(edges, cohort, contrast, axis, matrix_order):
    left, right = AXES[axis]
    rows = [
        (r["lanes"][left]["bits"], r["lanes"][right]["bits"], r["axes"][axis])
        for r in edges
    ]
    out = dict(
        n=len(rows),
        first=dict(Counter(e["first"] for _, _, e in rows)),
        changed=dict(Counter(k for _, _, e in rows for k in e["stages"])),
        lp5_changed=sum(e["lp5_changed"] for _, _, e in rows),
        additional=sum(bool(e["stages"]) and not e["lp5_changed"] for _, _, e in rows),
        before={k: sum(a[k] for a, _, _ in rows) for k in BITS},
        after={k: sum(b[k] for _, b, _ in rows) for k in BITS},
        lost={k: sum(k in e["lost"] for _, _, e in rows) for k in BITS},
        gained={k: sum(k in e["gained"] for _, _, e in rows) for k in BITS},
        same_input={
            key: dict(
                Counter(
                    "same" if val else "changed" if val is False else "unavailable"
                    for _, _, e in rows
                    if e["same"]["input"] is True
                    for val in (e["same"][key],)
                )
            )
            for key in ("output", "words", "quality")
        },
    )
    if axis in lp5.src.ORDERS:
        old = contrast["orders"][axis][cohort]
        require(
            old["n"] == len(rows)
            and old["digest"]
            == sha(
                encode(
                    [
                        [matrix_order[r["position"]], a, b, e["lp5"]]
                        for r, (a, b, e) in zip(edges, rows, strict=True)
                    ]
                )
            )
            and old["before"]["bits"] == out["before"]
            and old["after"]["bits"] == out["after"]
            and old["lost"] == out["lost"]
            and old["reasons"]
            == dict(Counter(k for _, _, e in rows for k in e["lp5"]["blockers"])),
            "lp7_recount",
        )
        out["reasons"] = old["reasons"]
    return out


def diagnose(root, cases, data, links, n):
    require(data.keys() == links.keys() == set(_LANES), "lp7_lanes")
    contrast, details = lp5._analysis(root, cases, data, n)
    lanes, pins = {}, {}
    for key in _LANES:
        order = "forward" if key.endswith("f") else "reverse"
        observations = pair._side(cases, data[key], order, pins)
        readings = {}
        floors = {a: [] for a in details[key]}
        for triple, j in zip(data[key], links[key], strict=True):
            row, item, w = triple
            case = item["case"]
            i = case["id"]
            floor = lp5.residual._entry(root, case, row, item, w)
            floors[case["cohort"]].append(floor)
            readings[i] = _view(case, triple, observations[i], j, floor)
        for arm, entries in floors.items():
            pair._same(
                lp5.residual._cell(entries), details[key][arm]["residual"]["total"]
            )
        lanes[key] = readings
    groups = {a: [] for a in details["af"]}
    for pos, (k, c) in enumerate(cases.items()):
        if k not in lanes["af"]:
            continue
        views = {key: mapping[k] for key, mapping in lanes.items()}
        axes = {
            axis: _edge(views[left], views[right], axis in lp5.src.ORDERS)
            for axis, (left, right) in AXES.items()
        }
        groups[c["cohort"]].append(
            dict(
                position=pos,
                **{
                    name: c[name]
                    for name in (
                        "split",
                        "cohort",
                        "goal",
                        "control",
                        "profile",
                        "expected",
                    )
                },
                onset_sample=c["onset"],
                end_sample=c["end"],
                lanes={key: v.public for key, v in views.items()},
                axes=axes,
            )
        )
    matrix_order = tuple(cases)
    summary = {
        axis: {
            arm: _summary(group, arm, contrast, axis, matrix_order)
            for arm, group in groups.items()
        }
        for axis in AXES
    }
    for axis in ("before", "after"):
        require(
            sum(cell["lp5_changed"] for cell in summary[axis].values())
            == contrast["consistency"][axis + "_changed"],
            "lp7_consistency",
        )
    # Keep stable vetoes too. Identical clean waves remain in every denominator.
    changed = [
        r
        for group in groups.values()
        for r in group
        if any(
            e["stages"] or e.get("lp5", {}).get("blockers") for e in r["axes"].values()
        )
        or any(s["bits"]["risky"] for s in r["lanes"].values())
    ]
    return dict(
        lp5={k: v for k, v in contrast.items() if k != "orders"},
        summary=summary,
        cases=sorted(changed, key=lambda r: r["position"]),
    )


def _source():
    return dict(
        lp5=lp5.source(),
        lp7=exp.digest(Path(__file__)),
        guide=exp.digest(exp.LAB / "LATE_PREFIX_DRIFT.md"),
    )


def build(root, specs):
    origin = _source()
    cases = lp5.src.bank(root)
    data, links = _load(root, cases, specs)
    report = diagnose(root, cases, data, links, len(specs))
    require(
        origin == _source() and encode(cases) == encode(lp5.src.bank(root)),
        "lp7_changed",
    )
    for name, pin in specs:
        lp5.storage.locked(root / ("lp5-" + name) / lp5.pool.REPORT, pin)
    return encode(
        dict(
            schema="nexa-synthetic-lp7-drift-v1",
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            causal_attribution=False,
            source=origin,
            producer=lp5.PRODUCER,
            producer_source=lp5.SOURCE,
            engine=lp5.pool.ENGINE,
            binary=lp5.pool.BINARY,
            native=lp5.pool.NATIVE,
            matrix=lp5.src.MATRIX,
            pins=[p for _, p in specs],
            axes=AXES,
            stages=STAGES,
            **report,
        )
    )


def execute(root, out, blocks, verify):
    specs = lp5._specs(blocks)
    store = lp5.storage
    store.private(root, folder=True)
    require(
        out.parent == root
        and re.fullmatch("lp7-drift-[a-z0-9-]{1,36}[.]json", out.name),
        "lp7_result",
    )
    if verify is None:
        require(not os.path.lexists(out), "lp7_new")
    else:
        require(type(verify) is str and re.fullmatch("[0-9a-f]{64}", verify), "lp7_pin")
        store.locked(out, verify)
    body = build(root, specs)
    require(0 < len(body) <= store.LIMIT, "lp7_size")
    if verify is None:
        store.publish(out, body)
        verify = sha(body)
    require(store.locked(out, verify) == body, "lp7_rebuild")
    return verify


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--block", action="append", required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    os.umask(0o077)
    try:
        print(execute(a.root, a.out, a.block, a.verify))
    except KeyboardInterrupt:
        print("lp7_interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        safe = {
            "lp7_" + k
            for k in "calls rpc join client pair first proof floor unclassified recount lanes consistency changed result new pin size rebuild".split()
        }
        print(
            str(exc)
            if type(exc) is exp.Invalid and str(exc) in safe
            else "lp7_invalid",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
