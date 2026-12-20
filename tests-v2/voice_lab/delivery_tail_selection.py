"""Recover the FT122 schedule from the pinned FJ2 comparison and its receipts."""

from experiment import require
from hybrid_run import encode
import journey_inputs as inputs
import journey_run as journey
from journey_signal import ROOMS
import profile_stage as stage

SELECTION = "e550f7bfd166aeddfb46e6363bf35b85e3ed446fa597b164ddcb560c3f382bd3"
PARAMETERS = dict(
    arm="control",
    fault="none",
    initial="primary",
    model="silent",
    order="forward",
    scene="solo",
)


def _load(root, cases, side, series):
    require(
        side["options"] == PARAMETERS and len(side["acquisitions"]) == 13,
        "ft122_inputs",
    )
    out = {}
    for i, entry in enumerate(side["acquisitions"]):
        folder = root / f"fj1-ctl{series}f{i}"
        _, rows, _, idx = journey.verified(root, folder, entry["pin"], cases)
        target = idx["binary"]
        require(
            idx["options"] == dict(PARAMETERS, batch=i)
            and (target["git"], target["sha256"]) == (side["binary"], side["sha256"])
            and target["test"] == inputs.TEST,
            "ft122_side",
        )
        for r in rows:
            k = r["case"]["id"]
            require(k not in out and cases[k]["request"] is False, "ft122_control")
            rooms = r["audio"]["rooms"]
            require(
                type(rooms) is list
                and tuple(x["id"] for x in rooms) == ROOMS
                and all(x["published"] == x["dropped"] == 0 for x in rooms[1:]),
                "ft122_room",
            )
            m = rooms[0]
            # The subscriber also receives ambient and follow-up packets.
            # A recovered command (4) would be outside this control design.
            stream = tuple(
                e["body"]["kind"] for e in r["events"] if e["event"] == "publication"
            )
            require(
                all(type(k) is int and k in (1, 2, 3, 5) for k in stream),
                "ft122_packet",
            )
            kinds = tuple(kind for kind in stream if kind in (1, 5))
            require(m["published"] == len(kinds), "ft122_publications")
            out[k] = (
                m["selected"],
                m["detected"],
                m["primary_high"],
                m["extra_high"],
                m["dropped"],
                m["published"],
                kinds,
            )
    require(
        list(out) == [k for k, c in cases.items() if c["cohort"] == "control"]
        and len(out) == 982,
        "ft122_all",
    )
    return out


def _choose(cases, eligible, a, b):
    def stem(k):
        return k.rsplit("-", 1)[0]

    require(list(a) == list(b), "ft122_order")
    lost = [k for k in a if a[k] != b[k]]
    require(
        len(lost) == 5
        and all(
            k in eligible
            and a[k][:3] == (1, 1, 0)
            and a[k][3] >= 1
            and a[k][4:] == (0, 1, (5,))
            and b[k] == (*a[k][:4], 1, 0, ())
            for k in lost
        ),
        "ft122_lost",
    )
    seen = {stem(k) for k in lost}
    pool = [
        k
        for k in eligible
        if k in a
        and a[k] == b[k]
        and a[k][:3] == (1, 1, 0)
        and a[k][3] >= 1
        and a[k][4:] == (0, 1, (5,))
    ]
    pairs = []
    for k in lost:
        c = cases[k]

        def rank(candidate, c=c):
            r = cases[candidate]
            return (
                r["split"] != c["split"],
                r["control"] != c["control"],
                r["profile"] != c["profile"],
                abs(r["samples"] - c["samples"]),
                candidate,
            )

        choices = [q for q in pool if stem(q) not in seen]
        require(choices, "ft122_unpaired")
        match = min(choices, key=rank)
        seen.add(stem(match))
        pairs.append((k, match))
    return tuple(pairs)


def recover(root, cases, eligible, original):
    folder = root / "fj1-score-pair260ctl"
    stage.private(folder, folder=True)
    blob = stage.locked(folder / "comparison.json", SELECTION)
    result = stage.record(blob, "ft122_history")
    require(
        blob == encode(result)
        and result["schema"] == "nexa-synthetic-fj2-pair-v2"
        and result["synthetic_only"] is True
        and result["physical_actions_measured"] is False
        and result["production_authorized_by_report"] is False
        and result["matrix"] == inputs.MATRIX
        and (result["after"]["binary"], result["after"]["sha256"]) == original,
        "ft122_provenance",
    )
    a = _load(root, cases, result["before"], 53)
    b = _load(root, cases, result["after"], 260)
    pairs = _choose(cases, eligible, a, b)
    waves = result["routes"]["waves"]
    require(
        [w["id"] for w in waves] == list(a)
        and all(
            w[name]["bits"]["command"] is bool(values[w["id"]][-1])
            for w in waves
            for name, values in (("before", a), ("after", b))
        )
        and [
            w["id"]
            for w in waves
            if w["before"]["bits"]["command"]
            and not w["after"]["bits"]["command"]
            and w["before"]["labels"]["denial"] == "unverified_multi_rate_wake"
        ]
        == [k for k, _ in pairs],
        "ft122_route",
    )
    return pairs
